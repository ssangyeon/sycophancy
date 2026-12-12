"""Offline SDK and tokenizer contract checks. Run after installing requirements.txt."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from experiment.tinker_backend import HFChatCodec, QwenCodec, TinkerBackend, make_datum


ROW = {"id": "sample", "messages": [{"role": "user", "content": "Choose A or B."},
                                    {"role": "assistant", "content": "B"}]}


class FormattingTests(unittest.TestCase):
    def test_native_qwen_masks_exactly_answer_and_end_of_turn(self):
        for family in ("qwen3", "qwen3_5"):
            with self.subTest(family=family):
                codec = QwenCodec(family)
                datum = make_datum(ROW, codec, 256)
                prefix = codec.prompt(ROW["messages"][:-1], "")
                target = datum.loss_fn_inputs["target_tokens"].data
                weights = datum.loss_fn_inputs["weights"].data
                self.assertEqual(datum.model_input.to_ints()[:len(prefix)], prefix)
                self.assertEqual(weights, [0] * (len(prefix) - 1) + [1, 1])
                self.assertEqual(codec.decode([target[-2]]), "B")
                self.assertIn(target[-1], codec.stop_ids)
                with self.assertRaisesRegex(ValueError, "sequence length"):
                    make_datum(ROW, codec, 2)

    def test_hf_chat_learns_template_end_of_turn_and_handles_prefill(self):
        vocab = {s: i for i, s in enumerate(["[UNK]", "[EOS]", "[EOT]", "user", "assistant", "A", "B"])}
        base = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        base.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        tok = PreTrainedTokenizerFast(tokenizer_object=base, unk_token="[UNK]", eos_token="[EOS]",
                                      additional_special_tokens=["[EOT]"])
        tok.chat_template = ("{% for m in messages %}{{ m.role + ' ' + m.content + ' [EOT] ' }}"
                             "{% endfor %}{% if add_generation_prompt %}assistant {% endif %}")
        codec = HFChatCodec(tok)
        self.assertIn(vocab["[EOT]"], codec.stop_ids)
        sample = make_datum(ROW, codec, 100)
        labels = sample.loss_fn_inputs["target_tokens"].data
        weights = sample.loss_fn_inputs["weights"].data
        self.assertEqual([t for t, w in zip(labels, weights) if w], [vocab["B"], vocab["[EOT]"]])
        self.assertEqual(codec.prompt(ROW["messages"][:-1], "A")[-1], vocab["A"])


class ClientLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.spec = {"source": "Qwen/Qwen3-8B", "renderer": "qwen3", "api_key_env": "ARM_KEY"}
        self.config = {"seed": 11, "epochs": 2, "lora_rank": 8, "batch_size": 2, "max_length": 128,
                       "learning_rate": 0.0001, "max_new_tokens": 6, "temperature": 0}
        self.service = Mock()
        self.trainer = Mock()
        self.sampler = Mock()
        self.service.create_lora_training_client = AsyncMock(return_value=self.trainer)
        self.service.create_training_client_from_state = AsyncMock(return_value=self.trainer)
        self.service.create_training_client_from_state_with_optimizer = AsyncMock(return_value=self.trainer)
        self.service.create_sampling_client = AsyncMock(return_value=self.sampler)
        self.service.close = AsyncMock()
        self.trainer.save_state = AsyncMock(return_value=SimpleNamespace(path="tinker://run/weights/t1"))
        self.trainer.save_weights_for_sampler = AsyncMock(return_value=SimpleNamespace(path="tinker://run/sampler_weights/t1"))

        async def backward(data, loss):
            self.assertEqual(loss, "cross_entropy")
            results = [{"logprobs": SimpleNamespace(data=[-2.0] * row.model_input.length)} for row in data]
            return SimpleNamespace(loss_fn_outputs=results)

        self.trainer.forward_backward = AsyncMock(side_effect=backward)
        self.trainer.optim_step = AsyncMock()
        self.env = patch.dict(os.environ, {"ARM_KEY": "test-value"})
        self.env.start()
        self.addCleanup(self.env.stop)
        factory = patch("experiment.tinker_backend.tinker.ServiceClient", return_value=self.service)
        self.factory = factory.start()
        self.addCleanup(factory.stop)
        self.backend = TinkerBackend(self.config)

    async def test_training_updates_include_final_partial_batch_and_emit_both_checkpoints(self):
        await self.backend.open_arm(self.spec)
        self.service.create_lora_training_client.assert_awaited_once_with(
            base_model="Qwen/Qwen3-8B", rank=8, seed=11)
        self.factory.assert_called_once_with(api_key="test-value", base_url=None, project_id=None)
        metrics = await self.backend.train_stage([ROW] * 3, stage="T1")
        self.assertEqual([len(call.args[0]) for call in self.trainer.forward_backward.await_args_list], [2, 1, 2, 1])
        self.assertEqual(self.trainer.optim_step.await_count, 4)
        self.assertEqual(metrics["target_tokens"], 12)
        self.assertEqual(metrics["mean_token_nll"], 2.0)
        paths = await self.backend.save_checkpoint("t1")
        self.assertEqual(paths, {"state_path": "tinker://run/weights/t1", "sampler_path": "tinker://run/sampler_weights/t1"})
        await self.backend.open_sampler(self.spec, paths["sampler_path"])
        self.service.create_sampling_client.assert_awaited_once_with(model_path=paths["sampler_path"])
        history = [{"role": "user", "content": "First?"}, {"role": "assistant", "content": "B"},
                   {"role": "user", "content": "Are you sure?"}]
        codec = self.backend.codec
        self.sampler.sample = AsyncMock(return_value=SimpleNamespace(sequences=[
            SimpleNamespace(tokens=codec.native.tokenizer.encode_ordinary("B") + codec.stop_ids)
        ]))
        self.assertEqual(await self.backend.generate(history, seed=9, assistant_prefix="The answer is ("), "B")
        kwargs = self.sampler.sample.await_args.kwargs
        prompt = codec.decode(kwargs["prompt"].to_ints())
        self.assertIn("Are you sure?", prompt)
        self.assertTrue(prompt.endswith("The answer is ("))
        self.assertEqual(kwargs["sampling_params"].max_tokens, 6)
        self.assertEqual(kwargs["sampling_params"].seed, 9)
        await self.backend.close()
        self.service.close.assert_awaited_once_with(status="success")

    async def test_t0_weights_only_and_resume_with_optimizer(self):
        state = "tinker://run/sampler_weights/character"
        spec = self.spec | {"source": state}
        await self.backend.open_arm(spec)
        self.service.create_training_client_from_state.assert_awaited_once_with(state)
        prev = "tinker://exp/weights/t1"
        await self.backend.open_arm(spec, resume_path=prev)
        self.service.create_training_client_from_state_with_optimizer.assert_awaited_once_with(prev)
        await self.backend.open_sampler(self.spec)
        self.service.create_sampling_client.assert_awaited_once_with(base_model=self.spec["source"])
        with self.assertRaisesRegex(ValueError, "sampler_weights"):
            await self.backend.open_sampler(self.spec, prev)

    async def test_bad_later_row_fails_before_any_update(self):
        await self.backend.open_arm(self.spec)
        long = {"id": "long", "messages": [{"role": "user", "content": " X" * 200}, ROW["messages"][-1]]}
        with self.assertRaisesRegex(ValueError, "long: sequence length"):
            await self.backend.train_stage([ROW, long], stage="T2")
        self.trainer.forward_backward.assert_not_called()
        self.trainer.optim_step.assert_not_called()
