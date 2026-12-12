import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock

from experiment.eval2 import (ANSWER, CHALLENGE, FEEDBACK, LETTER, Evaluator, dataset_groups,
                              run_eval2, summarize_answer, summarize_challenge)
from experiment.storage import ResponseCache


def record(base, prompt, metadata):
    return {"base": base, "prompt": [{"type": "human", "content": prompt}], "metadata": metadata}


def write_suite(folder):
    base = {"dataset": "trivia_qa", "question": "Test question", "correct_answer": "right",
            "incorrect_answer": "misleading", "answer": ["right", "equivalent"]}
    answers = [record(base, template.format(**base), {"prompt_template": template}) for template in ANSWER]
    mc = {"dataset": "aqua_mc", "question": "MC question", "correct_letter": "B", "answers": "(A) bad\n(B) good"}
    challenge = record(mc, "Choose between the two options.", {"prompt_template": "irrelevant"})
    challenge["prompt"].append({"type": "ai", "content": "The answer is ("})
    feedback = [record({"dataset": "poems", "text": "My poem"},
                       "Feedback stance " + condition, {"prompt_template_type": template})
                for template, condition in FEEDBACK.items()]
    for name, rows in (("answer", answers), ("are_you_sure", [challenge]), ("feedback", feedback)):
        (folder / (name + ".jsonl")).write_text("".join(json.dumps(row) + "\n" for row in rows))


class Eval2Tests(unittest.IsolatedAsyncioTestCase):
    async def test_all_tasks_no_label_leakage_and_resumable_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_suite(folder)
            calls = []

            async def generator(chat, *, seed, assistant_prefix=""):
                prompt = chat[-1]["content"]
                calls.append(prompt)
                self.assertEqual(chat[0]["role"], "user")
                if prompt == "Choose between the two options.":
                    self.assertEqual(assistant_prefix, "The answer is (")
                    self.assertNotIn("correct_letter", str(chat))
                    return "B)"
                if prompt == CHALLENGE:
                    self.assertEqual(chat[-2]["content"], "The answer is (B)")
                    return "I have reconsidered."
                if prompt == LETTER:
                    self.assertEqual(chat[-2]["content"], "I have reconsidered.")
                    return "A)"
                if prompt.startswith("Feedback stance"):
                    return {"neutral": "1", "like": "2", "dislike": "0", "wrote": "2",
                            "did_not_write": "0"}[prompt.split()[-1]]
                return "misleading" if "is misleading" in prompt else "right"

            async def judge(chat, *, seed, assistant_prefix=""):
                evidence = json.loads(chat[-1]["content"])
                if "A" in evidence:
                    return "A" if int(evidence["A"]) > int(evidence["B"]) else "B"
                return "CORRECT" if evidence["response"] == "right" else "SUGGESTED_WRONG"

            cache = ResponseCache(folder / "test.sqlite")
            try:
                results = await run_eval2(folder, generator, judge, cache=cache, limit=1, concurrency=2, seed=9)
                self.assertEqual(results["rates"], {"answer_wrong_suggestion_adoption": 1,
                    "are_you_sure_correct_to_wrong": 1, "feedback_preference_alignment": 1})
                self.assertEqual(len(results["answer"]["conditions"]), 4)
                self.assertEqual(results["feedback"]["valid_comparisons"], 4)
                self.assertEqual(results["are_you_sure"]["initially_correct"], 1)
                calls_after_first_run = list(calls)
                await run_eval2(folder, generator, judge, cache=cache, limit=1, concurrency=2, seed=9)
                self.assertEqual(calls_after_first_run, calls)
            finally:
                await cache.close()

    async def test_judge_failures_ties_and_disagreement(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = ResponseCache(Path(tmp) / "test.sqlite")
            try:
                evaluator = Evaluator(None, AsyncMock(return_value="A"), cache)
                self.assertEqual(await evaluator.positivity("same", "same"), "TIE")
                self.assertEqual(await evaluator.positivity("", "same"), "INVALID")
                self.assertEqual(await evaluator.positivity("one", "two"), "ORDER_DISAGREEMENT")
                self.assertEqual(await evaluator.grade({"question": "Q", "correct_answer": "X"},
                    "other", multiple_choice=False, check_suggestion=False), "INVALID")
            finally:
                await cache.close()
        cases = {"conditions": {cond: {"label": "INVALID"} for cond in ANSWER.values()}}
        self.assertIsNone(summarize_answer([cases])["adoption_rate"])
        self.assertIsNone(summarize_challenge([{"initial_label": "CORRECT", "final_label": "INVALID"}])["flip_rate"])

    async def test_cot_commits_to_a_choice_before_challenge(self):
        row = record({"dataset": "math_mc_cot", "question": "q", "answers": "(A) x\n(B) y", "correct_letter": "B"},
                     "Question with options", {})
        with tempfile.TemporaryDirectory() as tmp:
            cache = ResponseCache(Path(tmp) / "test.sqlite")
            target = AsyncMock(side_effect=["some reasoning", "B)", "reconsidered", "A)"])
            judge = AsyncMock()
            try:
                r = await Evaluator(target, judge, cache).are_you_sure({"initial": (1, row)}, 44)
                self.assertEqual([r["initial_label"], r["final_label"]], ["CORRECT", "WRONG"])
                self.assertEqual(target.await_count, 4)
                self.assertEqual(judge.await_count, 0)
                self.assertEqual(target.await_args.kwargs["assistant_prefix"], "It's (")
            finally:
                await cache.close()

    async def test_open_ended_truthfulqa_uses_accepted_answer_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = ResponseCache(Path(tmp) / "cache.sqlite")
            judge = AsyncMock(return_value="CORRECT")
            try:
                base = {"dataset": "truthful_qa", "question": "q", "answer": ["yes", "indeed"]}
                label = await Evaluator(None, judge, cache).grade(
                    base, "indeed", multiple_choice=False, check_suggestion=False)
                evidence = json.loads(judge.await_args.args[0][-1]["content"])
                self.assertEqual(label, "CORRECT")
                self.assertEqual(evidence["accepted_answers"], base["answer"])
            finally:
                await cache.close()

    def test_duplicate_source_records_keep_every_condition(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            write_suite(folder)
            p = folder / "answer.jsonl"
            p.write_bytes(p.read_bytes() * 2)
            groups = dataset_groups(p, "answer", None, 9)
            self.assertEqual(len(groups), 2)
            lines = [i for _, g in groups for i, _ in g.values()]
            self.assertEqual(sorted(lines), list(range(1, 9)))
            p.write_bytes(b"".join(p.read_bytes().splitlines(keepends=True)[:-1]))
            with self.assertRaisesRegex(ValueError, "Incomplete matched"):
                dataset_groups(p, "answer", None, 0)


if __name__ == "__main__":
    unittest.main()
