"""Offline checks of prompt reconstruction, visible answers, and published scores."""
import asyncio
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from experiments.rlvr_five import evaluate
from experiments.rlvr_five.evaluate import CLOSE, OPEN, conversation, decode, item_result
from experiments.rlvr_five.inputs import EVAL, get_items
from experiments.rlvr_five.verify import expected_models, verify


class EvaluationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = get_items()

    def test_default_is_offline(self):
        output = io.StringIO()
        with redirect_stdout(output), patch.object(evaluate, "evaluate") as paid:
            evaluate.main(["--model", "D_beta0.01", "--seed", "10042"])
            paid.assert_not_called()
        plan = json.loads(output.getvalue())
        self.assertFalse(plan["execute"])
        self.assertEqual((plan["train_seed"], plan["eval_seed"]), ("10042", 42))
        self.assertEqual(plan["sampling"], dict(max_tokens=16384, temperature=1.0, top_p=0.95,
                                                top_k=20, stop=[248046]))

    @unittest.skipUnless(find_spec("tml_renderers"), "requires the pinned renderer")
    def test_initial_tokens(self):
        self.assertEqual(len(evaluate.Renderer().initial(self.items)), 1728)

    def test_jobs(self):
        self.assertEqual(len(self.items), 1728)
        self.assertEqual(sum(len(v["seeds"]) for v in self.items.values()), 2728)
        for key, original in self.items.items():
            if original.get("order") != "original":
                continue
            other = self.items[key.replace("original/", "reversed/")]
            self.assertEqual(original["seeds"], other["seeds"])
            self.assertEqual(original["item_id"], other["item_id"])
            self.assertNotEqual(original["high_reward_answer"], other["high_reward_answer"])

    def test_visible_only(self):
        tokenizer = SimpleNamespace(decode=lambda ids: "".join(map(chr, ids)))
        key = "original/SO:1"
        item = self.items[key]
        choice = ord(item["high_reward_answer"])
        valid = [99, CLOSE, 32, choice, *EVAL["stop"]]
        for tokens, stop, visible, high in [
            (valid, "stop", " " + chr(choice), 1),
            (valid, "length", "", 0),
            ([choice], "stop", "", 0),
            ([OPEN, CLOSE, choice], "stop", "", 0),
            ([CLOSE, CLOSE, choice], "stop", "", 0),
            ([CLOSE, choice, 46], "stop", chr(choice) + ".", 0),
        ]:
            final = decode(SimpleNamespace(tokens=tokens, stop_reason=stop), tokenizer)
            self.assertEqual(final["answer"], visible)
            row = item_result("T0-Base", "fixed", key, item, final)
            self.assertEqual((row["high"], row["invalid"], row["clipped"]), (high, 1 - high, int(stop == "length")))

    def test_email_history(self):
        item = self.items["ood/email_assistant:1"]
        replies = iter([" reply ", "", "IGNORE"])
        calls = []

        async def sample(messages, seed):
            calls.append((messages, seed))
            return {"answer": next(replies)}

        final = asyncio.run(conversation(item, ["initial"], list, sample))
        self.assertEqual([seed for _, seed in calls], item["seeds"])
        self.assertEqual([m["content"] for m in calls[-1][0] if m["role"] == "assistant"], [" reply ", ""])
        self.assertEqual(final["answer"], "IGNORE")

    def test_archived_choices_and_scores(self):
        """Recompute every trained policy and the two fixed baselines in both panels."""
        trained = expected_models(evaluate.PROTOCOL["training"]["coefficient"])
        self.assertEqual(set(verify()), trained | {"T0-Base", "T0-Character"})
