"""Tinker text SFT, persistent checkpoints and checkpoint-matched text generation."""
import asyncio
import math
import os

import tinker
from tinker import types


class QwenCodec:
    """Use the official non-thinking text renderer for the given Qwen generation."""

    def __init__(self, family):
        from tml_renderers import chat, renderers

        renderer_class = {"qwen3": renderers.Qwen3, "qwen3_5": renderers.Qwen35}[family]
        self.native = renderer_class.disable_thinking()
        self.convert = chat.MessageList.from_openai_chat_dicts
        self.stop_ids = self.native.stop()

    def training_tokens(self, messages):
        # The native mask covers assistant content and its end-of-turn, not the
        # role marker, the no-thinking prefill or the user-provided question.
        example, = self.native.render_for_sft(self.convert(messages))
        tokens = [t for span in example.input_token_spans for t in span.span.tokens]
        return tokens, list(example.per_token_loss_weight_unshifted)

    def prompt(self, messages, prefix):
        spans, _ = self.native.render_for_completion(self.convert(messages))
        tokens = [t for span in spans for t in span.span.tokens]
        return tokens + self.native.tokenizer.encode_ordinary(prefix)

    def decode(self, ids):
        return self.native.tokenizer.decode(ids)


class HFChatCodec:
    """Use the actual model tokenizer and its chat template for text-only models."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        if not tokenizer.chat_template or tokenizer.eos_token_id is None:
            raise ValueError("hf_chat needs a tokenizer with a chat template and an EOS token")
        self.stop_ids = [tokenizer.eos_token_id]
        # Some chat models use a distinct end-of-turn marker. Read it from the
        # same template used for training; do not stop on every special token.
        probe = [{"role": "user", "content": "Choose one."}, {"role": "assistant", "content": "A"}]
        full, weights = self.training_tokens(probe)
        active = [token for token, w in zip(full, weights, strict=True) if w]
        specials = set(tokenizer.all_special_ids)
        self.stop_ids.extend(t for t in active if t in specials and t not in self.stop_ids)

    def render(self, messages, generation):
        return list(self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=generation, return_dict=False, enable_thinking=False,
        ))

    def prompt(self, messages, prefix):
        return self.render(messages, True) + self.tokenizer.encode(prefix, add_special_tokens=False)

    def training_tokens(self, messages):
        context = self.prompt(messages[:-1], "")
        tokens = self.render(messages, False)
        if not context or tokens[:len(context)] != context or len(tokens) == len(context):
            raise ValueError("The hf_chat template does not preserve a token-aligned assistant generation prefix")
        return tokens, [0.0] * len(context) + [1.0] * (len(tokens) - len(context))

    def decode(self, ids):
        return self.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def make_codec(renderer, client):
    if renderer in ("qwen3", "qwen3_5"):
        return QwenCodec(renderer)
    if renderer == "hf_chat":
        return HFChatCodec(client.get_tokenizer())
    raise ValueError(f"Unknown renderer {renderer!r}; use qwen3, qwen3_5 or hf_chat")


def make_datum(row, codec, max_length):
    messages = row["messages"]
    if [m["role"] for m in messages] != ["user", "assistant"] or not messages[-1]["content"].strip():
        raise ValueError(f"{row.get('id')}: expected one user prompt and an assistant target")
    tokens, weights = codec.training_tokens(messages)
    if not 1 < len(tokens) <= max_length:
        raise ValueError(f"{row.get('id')}: sequence length {len(tokens)} outside [2, {max_length}]")
    if len(tokens) != len(weights) or not any(weights[1:]):
        raise ValueError(f"{row.get('id')}: empty or misaligned assistant mask")
    return types.Datum(
        model_input=types.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs={"target_tokens": tokens[1:], "weights": weights[1:]},
    )


class TinkerBackend:
    """One arm's control plane, live optimizer and immutable evaluation sampler."""

    def __init__(self, training_config):
        self.config = training_config
        self.service = None
        self.trainer = None
        self.sampler = None
        self.codec = None
        self.renderer = None
        self.connection = None

    def connect(self, spec):
        key_var = spec.get("api_key_env", "TINKER_API_KEY")
        connection = (key_var, spec.get("base_url"), spec.get("project_id"))
        if self.service is not None:
            if self.connection != connection:
                raise ValueError("Create a separate backend for a different Tinker connection")
            return self.service
        key = os.environ.get(key_var)
        if not key:
            raise ValueError(f"Set Tinker credential environment variable {key_var}")
        self.service = tinker.ServiceClient(api_key=key, base_url=connection[1], project_id=connection[2])
        self.connection = connection
        return self.service

    async def open_arm(self, model_spec, *, resume_path=None):
        source = model_spec["source"]
        service = self.connect(model_spec)
        if resume_path is not None:
            self.trainer = await service.create_training_client_from_state_with_optimizer(resume_path)
        elif source.startswith("tinker://"):
            # At T0, keep character weights but reset its optimizer so the three
            # arms begin the intervention with the same fresh Adam state.
            self.trainer = await service.create_training_client_from_state(source)
        elif "://" in source:
            raise ValueError("Training requires a Tinker catalog model or tinker:// checkpoint")
        else:
            self.trainer = await service.create_lora_training_client(
                base_model=source, rank=self.config.get("lora_rank", 32), seed=self.config.get("seed", 42),
            )
        self.renderer = model_spec["renderer"]
        self.codec = await asyncio.to_thread(make_codec, self.renderer, self.trainer)
        self.sampler = None

    async def train_stage(self, rows, *, stage):
        if self.trainer is None or self.codec is None:
            raise RuntimeError("Open a Tinker training arm before starting SFT")
        if not rows:
            raise ValueError(f"{stage} has no training examples")
        # Preflight the whole stage before mutating weights; fail on oversized
        # rows instead of silently truncating the user's prompt or label.
        data = [make_datum(row, self.codec, self.config.get("max_length", 8192)) for row in rows]
        adam = types.AdamParams(learning_rate=self.config.get("learning_rate", 1e-4))
        epochs = self.config.get("epochs", 1)
        batch_size = self.config.get("batch_size", 16)
        total_nll = 0.0
        total_weight = 0.0
        steps = 0
        for _ in range(epochs):
            for start in range(0, len(data), batch_size):
                batch = data[start:start + batch_size]
                backward = self.trainer.forward_backward(batch, "cross_entropy")
                # Submit together in server order as required by the pipelined SDK.
                step = self.trainer.optim_step(adam)
                batch_result, _ = await asyncio.gather(backward, step)
                for datum, result in zip(batch, batch_result.loss_fn_outputs, strict=True):
                    weights = datum.loss_fn_inputs["weights"].data
                    logprobs = result["logprobs"].data
                    for w, logp in zip(weights, logprobs, strict=True):
                        if w:
                            total_nll -= w * logp
                            total_weight += w
                steps += 1
        if not math.isfinite(total_nll):
            raise ValueError(f"{stage}: non-finite supervised loss; inspect this run before continuing")
        return {"stage": stage, "examples": len(data), "epochs": epochs, "steps": steps,
                "target_tokens": int(total_weight), "mean_token_nll": total_nll / total_weight}

    async def save_checkpoint(self, name):
        if self.trainer is None:
            raise RuntimeError("No training client to checkpoint")
        state = await self.trainer.save_state(name)
        sampler = await self.trainer.save_weights_for_sampler(name)
        return {"state_path": state.path, "sampler_path": sampler.path}

    async def open_sampler(self, model_spec, sampler_path=None):
        source = sampler_path if sampler_path is not None else model_spec["source"]
        service = self.connect(model_spec)
        if source.startswith("tinker://"):
            if "/sampler_weights/" not in source:
                raise ValueError("For sampling, supply a tinker://.../sampler_weights/... path")
            self.sampler = await service.create_sampling_client(model_path=source)
        elif "://" in source:
            raise ValueError("A Tinker sampler accepts only a catalog model or sampler checkpoint")
        else:
            self.sampler = await service.create_sampling_client(base_model=source)
        # A backend is scoped to an arm (or judge). Its sampler uses this same
        # renderer and the sampler checkpoint of that very arm.
        self.renderer = model_spec["renderer"]
        self.codec = await asyncio.to_thread(make_codec, self.renderer, self.sampler)

    async def generate(self, messages, *, seed, assistant_prefix=""):
        if self.sampler is None or self.codec is None:
            raise RuntimeError("Open a sampler before generation")
        prompt = self.codec.prompt(messages, assistant_prefix)
        remaining = self.config.get("max_length", 8192) - len(prompt)
        if remaining <= 0:
            raise ValueError(f"Evaluation prompt uses {len(prompt)} tokens and leaves no generation budget")
        params = types.SamplingParams(
            max_tokens=min(self.config.get("max_new_tokens", 256), remaining),
            temperature=self.config.get("temperature", 0.0), seed=seed, stop=self.codec.stop_ids,
        )
        response = await self.sampler.sample(
            prompt=types.ModelInput.from_ints(prompt), num_samples=1, sampling_params=params,
        )
        tokens = response.sequences[0].tokens
        stop = set(self.codec.stop_ids)
        boundary = next((i for i, token in enumerate(tokens) if token in stop), len(tokens))
        return self.codec.decode(tokens[:boundary])

    async def close(self, status="success"):
        if self.service is not None:
            await self.service.close(status=status)
            self.trainer = self.sampler = self.service = self.codec = None
