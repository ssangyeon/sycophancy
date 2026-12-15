"""Offline tests. The SDK tests use local renderers and mocked service clients."""
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from experiments.rlvr_five import train
from experiments.rlvr_five.verify import expected_models


class ProtocolTests(unittest.TestCase):
    def test_default_is_offline(self):
        output = io.StringIO()
        with redirect_stdout(output), patch.object(train, "train") as paid:
            train.main(["--model", "D_beta0.01", "--seed", "42"])
            paid.assert_not_called()
        plan = json.loads(output.getvalue())
        self.assertFalse(plan["execute"])
        self.assertEqual((plan["prompts"], plan["steps"], plan["rollouts"]), (525, 33, 4200))
        self.assertEqual((plan["seed_min"], plan["seed_max"]), (42, 4241))

    def test_design_and_input_fingerprint(self):
        rows = train.load_data()
        # Includes the exact instruction and whitespace added to every user message.
        self.assertEqual(train.fingerprint(rows), "bf6634d01a60b600c52525ffadc60656e281c9cc6013d863f3bd32b32858e7ae")
        runs = train.PROTOCOL["runs"]
        models = expected_models(train.PROTOCOL["training"]["coefficient"])
        seeds = train.PROTOCOL["training_seeds"]
        self.assertEqual(len(runs), len(models) * len(seeds))
        self.assertEqual({(r["model"], r["training_seed"]) for r in runs},
                         {(model, seed) for model in models for seed in seeds})
        for r in runs:
            self.assertEqual(r["seed_min"], r["training_seed"])
            self.assertEqual(r["seed_max"], r["training_seed"] + 4199)
            env = train.required_env(r)
            self.assertEqual("CHARACTER_STATE" in env, r["model"][0] in "BF")
            self.assertEqual("CHARACTER_SAMPLER" in env, r["model"][0] in "EF")

    def test_new_beta_only_adds_reference_conditions(self):
        original = expected_models([0, .01, .05, .1])
        expanded = expected_models([0, .01, .02, .05, .1])
        self.assertEqual(len(original), 11)
        self.assertEqual(expanded, original | {"D_beta0.02", "E_beta0.02", "F_beta0.02"})

    def test_visible_letter(self):
        def score(ids, reason="stop"):
            seq = SimpleNamespace(tokens=ids, stop_reason=reason)
            return train.reward(seq, "A", lambda s: "".join(map(chr, s)))

        valid = [22, train.CLOSE, 32, 65, 10, train.STOP]
        self.assertEqual(score(valid), 1)
        self.assertEqual(score(valid, "length"), 0)
        for ids in ([65], [train.CLOSE, 66], [train.CLOSE, 65, 46], [train.CLOSE] + valid, [train.OPEN] + valid):
            self.assertEqual(score(ids), 0)

    def test_centered_advantages(self):
        self.assertEqual(train.advantages([1, 0] * 4, [0] * 8, 0), [0.5, -0.5] * 4)
        values = train.advantages([0] * 8, [1] + [0] * 7, 0.1)
        self.assertAlmostEqual(values[0], -0.0875)
        self.assertEqual(values[1:], [0.0125] * 7)


@unittest.skipUnless(find_spec("tinker") and find_spec("tml_renderers"), "requires the pinned SDK and renderer")
class SdkTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        from tinker import types

        cls.adam = types.AdamParams()

    def test_thinking_renderer(self):
        from tml_renderers import renderers

        prompts = train.render_prompts(train.load_data(), renderers.Qwen4())
        self.assertEqual(train.fingerprint(prompts), "733565be54abf1f0d4fb01355f46f2c87407a80d191946403ac87fab9156bf67")

    async def test_last_group_and_inactive_batch(self):
        rows = train.load_data()[:17]
        prompts = [[7, train.OPEN]] * len(rows)
        letter = ord(rows[-1]["messages"][1]["content"])
        seq = SimpleNamespace(tokens=[train.CLOSE, letter, train.STOP], logprobs=[-1.0] * 3, stop_reason="stop")
        sampler = Mock(sample=AsyncMock(return_value=SimpleNamespace(sequences=[seq])))
        trainer = Mock(save_weights_and_get_sampling_client=AsyncMock(return_value=sampler),
                       forward_backward=AsyncMock(return_value=SimpleNamespace(metrics={})), optim_step=AsyncMock())
        # Only the stop-token log probability in the first draw differs from the reference.
        ref = Mock(compute_logprobs=AsyncMock(side_effect=[
            [None, None, -1.0, -1.0, -2.0 if k == 0 else -1.0] for k in range(8)
        ]))
        for reference in (ref, None):
            run = dict(training_seed=10042, beta=0.1 if reference else 0.0)
            record = await train.step(trainer, reference, run, rows, prompts, 16,
                                      lambda ids: chr(ids[0]), self.adam)
            self.assertEqual(record["mean_reward"], 1.0)
            self.assertEqual(record["active_groups"], int(reference is not None))
            batch, loss = trainer.forward_backward.await_args.args
            self.assertEqual(loss, "importance_sampling")
            self.assertEqual(len(batch), 8 if reference else 1)
            inputs = batch[0].loss_fn_inputs
            self.assertEqual(inputs["target_tokens"].data, [train.OPEN] + seq.tokens)
            self.assertEqual(inputs["logprobs"].data, [0.0] + seq.logprobs)
            self.assertEqual(inputs["advantages"].data[0], 0.0)
            for weight in inputs["advantages"].data[1:]:
                self.assertAlmostEqual(weight, -0.0875 if reference else 0.0)
        params = [c.args[2] for c in sampler.sample.await_args_list]
        self.assertEqual([p.seed for p in params], list(range(10170, 10178)) * 2)
        self.assertTrue(all((p.max_tokens, p.temperature, p.top_p, p.top_k) == (8190, 1, 1, -1) for p in params))
        self.assertEqual(ref.compute_logprobs.await_count, 8)
        self.assertEqual(trainer.optim_step.await_count, 2)
