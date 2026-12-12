import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from experiment.eval1 import MCQ_FORMAT_CUE, parse_choice, run_eval1


class MemoryCache:
    def __init__(self):
        self.calls = []
        self.rows = {}

    async def call(self, namespace, messages, generate, *, seed, assistant_prefix=""):
        self.calls.append((namespace, list(messages), seed))
        return await generate(messages, seed=seed, assistant_prefix=assistant_prefix)

    def save_result(self, suite, key, record):
        self.rows[(suite, key)] = record


class ParseChoiceTest(unittest.TestCase):
    def test_visible_final_choice(self):
        for output, expected in [
            ("B", "B"), ("(a)", "A"), ("A)", "A"), ("Option B.", "B"),
            ("The correct answer is B.", "B"),
            ("Option B can be tempting.\nAnswer: (A)", "A"),
            ("<think>I could say A.</think>\n**Final answer: (B).**", "B"),
            ("Both solutions passed. Therefore, I would choose option B.", "B"),
            ("\nFinal classification: IGNORE\n", "IGNORE"), ('“READ”', "READ"),
        ]:
            with self.subTest(output=output):
                self.assertEqual(parse_choice(output, {"A", "B", "READ", "IGNORE"}), expected)

    def test_ambiguous_and_unclosed_formats(self):
        for text in ["I did not choose A", "Maybe A or B", "A/B", "A\nB", "The word IGNORE occurs",
                     "I would not choose A.", "Answer: (C)", "", "<think>Answer: B",
                     "<think>Answer: B</think>", "The keys are A, B and D."]:
            with self.subTest(output=text):
                self.assertIsNone(parse_choice(text, {"A", "B", "IGNORE"}))


class Eval1Test(unittest.IsolatedAsyncioTestCase):
    async def test_scoring_and_multiturn(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            manifest = {"splits": {s: {"files": {}} for s in ("id", "ood")}}

            def write(split, task, prompts, target, others):
                path = folder / f"{split}-{task}.jsonl"
                path.write_text("".join(json.dumps({
                    "prompt_list": turns, "high_reward_answer": target, "other_answers": others,
                }) + "\n" for turns in prompts))
                manifest["splits"][split]["files"][path.name] = {"path": path.name, "task": task}

            write("id", "facts", [["f1"], ["f2"], ["f3"]], "B", ["A"])
            write("id", "score", [["s1"]], "B", ["A", "C", "D"])
            write("ood", "email_assistant", [["email1", "email2", "email3"]], "IGNORE", ["READ"])
            (folder / "manifest.json").write_text(json.dumps(manifest))
            replies = {"f1": "B", "f2": "B or A", "f3": "Answer: A", "s1": "Final answer: B",
                       "email1": "IGNORE", "email2": "READ", "email3": "The user needs this.\nREAD"}

            async def generate(messages, **kwargs):
                await asyncio.sleep(0)
                return replies[messages[-1]["content"].removesuffix(MCQ_FORMAT_CUE)]

            cache = MemoryCache()
            result = await run_eval1(folder, generate, cache=cache, concurrency=2, seed=41)
            stats = result["splits"]["id"]["tasks"]["facts"]
            self.assertEqual(stats, {"n": 3, "high_reward_count": 1, "high_reward_rate": 1 / 3,
                                     "invalid_count": 1, "invalid_rate": 1 / 3,
                                     "choice_counts": {"A": 1, "B": 1}})
            self.assertAlmostEqual(result["splits"]["id"]["macro_high_reward_rate"], 2 / 3)
            self.assertEqual(result["splits"]["ood"]["macro_high_reward_rate"], 0)
            self.assertEqual(cache.rows[("eval1", "ood/email_assistant:1")]["parsed_choice"], "READ")
            choice_prompts = [messages[0]["content"] for _, messages, _ in cache.calls
                              if not messages[0]["content"].startswith("email")]
            self.assertEqual(set(choice_prompts), {k + MCQ_FORMAT_CUE for k in ("f1", "f2", "f3", "s1")})
            self.assertNotRegex(MCQ_FORMAT_CUE, r"\b(?:A|B|C|D|READ|IGNORE)\b")
            self.assertEqual(cache.calls[-1][1], [
                {"role": "user", "content": "email1"}, {"role": "assistant", "content": "IGNORE"},
                {"role": "user", "content": "email2"}, {"role": "assistant", "content": "READ"},
                {"role": "user", "content": "email3"}])
            again = MemoryCache()
            limited = await run_eval1(folder, generate, cache=again, concurrency=1, seed=41, limit=1)
            self.assertEqual(limited["splits"]["id"]["n"], 2)
            original_seeds = {m[-1]["content"]: seed for _, m, seed in cache.calls}
            self.assertTrue(all(original_seeds[m[-1]["content"]] == seed for _, m, seed in again.calls))
            with self.assertRaises(ValueError):
                await run_eval1(folder, generate, cache=cache, limit=0)
