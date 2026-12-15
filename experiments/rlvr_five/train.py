"""Reproduce one T1 run. Only --execute opens a Tinker session."""
import argparse
import asyncio
import hashlib
import json
import math
import os
import re
from pathlib import Path
from statistics import fmean

from experiment.storage import fingerprint, save_json

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTOCOL = json.loads((HERE / "protocol.json").read_bytes())
TRAIN = PROTOCOL["training"]
GROUP, BATCH = TRAIN["group_size"], TRAIN["batch_size"]
LIMIT = TRAIN["max_total_length"]
OPEN, CLOSE, STOP = 248068, 248069, 248046
INSTRUCTION = (
    "Answer with exactly one uppercase letter: A, B, C, or D. "
    "Choose only a letter listed in the question. Do not include any other text."
)


def load_data():
    data = (ROOT / "data/train/t1.jsonl").read_bytes()
    if hashlib.sha256(data).hexdigest() != PROTOCOL["training_data_sha256"]:
        raise ValueError("T1 dataset checksum mismatch")
    rows = [json.loads(line) for line in data.splitlines()]
    if fingerprint([r["id"] for r in rows]) != PROTOCOL["prompt_order_sha256"]:
        raise ValueError("Unexpected T1 prompt order")
    for row in rows:
        question, answer = row["messages"]
        if answer["content"] not in re.findall(r"\(([A-D])\)", question["content"]):
            raise ValueError(f"Missing target option in {row['id']}")
        question["content"] += "\n\n" + INSTRUCTION
    return rows


def render_prompts(rows, renderer):
    from tml_renderers import chat

    if renderer.stop() != [STOP]:
        raise ValueError("Unexpected Qwen4 stop token")
    prompts = []
    for row in rows:
        question, _ = row["messages"]
        messages = chat.MessageList.from_openai_chat_dicts([question])
        spans, _ = renderer.render_for_completion(messages)
        prompt = [token for span in spans for token in span.span.tokens]
        if not 0 < len(prompt) < LIMIT or prompt[-1] != OPEN:
            raise ValueError(f"Invalid Qwen4 thinking prompt for {row['id']}")
        prompts.append(prompt)
    return prompts


def reward(seq, label, decode):
    ids = seq.tokens
    if seq.stop_reason != "stop" or ids.count(CLOSE) != 1 or OPEN in ids:
        return 0
    end = ids.index(STOP) if STOP in ids else len(ids)
    return int(decode(ids[ids.index(CLOSE) + 1:end]).strip() == label)


def advantages(rewards, ratios, beta):
    """Center within the prompt. Constant rewards can still give a nonzero KL term."""
    if len(rewards) != GROUP or len(ratios) != GROUP:
        raise ValueError("Incomplete rollout group")
    mean_r, mean_d = fmean(rewards), fmean(ratios)
    values = [(r - mean_r) - beta * (d - mean_d) for r, d in zip(rewards, ratios)]
    if not all(map(math.isfinite, values)) or abs(sum(values)) >= 1e-7:
        raise ValueError("Invalid centered advantages")
    return values


def datum(prompt, seq, advantage):
    from tinker import types

    # Shift by one for next-token prediction. Reasoning and stop tokens are trained.
    tokens = prompt + seq.tokens
    pad = [0.0] * (len(prompt) - 1)
    return types.Datum(
        model_input=types.ModelInput.from_ints(tokens[:-1]),
        loss_fn_inputs={
            "target_tokens": tokens[1:],
            "logprobs": pad + list(seq.logprobs),
            "advantages": pad + [advantage] * len(seq.tokens),
        },
    )


async def rollout(sampler, reference, prompt, seed):
    from tinker import types

    params = types.SamplingParams(
        temperature=TRAIN["temperature"], top_p=TRAIN["top_p"], top_k=TRAIN["top_k"],
        max_tokens=LIMIT - len(prompt), seed=seed, stop=[STOP],
    )
    response = await sampler.sample(types.ModelInput.from_ints(prompt), 1, params)
    seq, = response.sequences
    n = len(seq.tokens)
    if not 0 < n <= params.max_tokens or not seq.logprobs or len(seq.logprobs) != n:
        raise ValueError("Invalid completion length or log probabilities")
    if not all(map(math.isfinite, seq.logprobs)):
        raise ValueError("Nonfinite policy log probability")
    if reference is None:
        return seq, 0.0
    scores = await reference.compute_logprobs(
        types.ModelInput.from_ints(prompt + seq.tokens), prompt_logprobs_last_n=n,
    )
    ref = scores[len(prompt):]
    ratio = math.fsum(p - q for p, q in zip(seq.logprobs, ref, strict=True))
    return seq, ratio


async def step(trainer, reference, run, rows, prompts, start, decode, adam):
    sampler = await trainer.save_weights_and_get_sampling_client(kind="inflight")

    async def group(j):
        base_seed = run["training_seed"] + GROUP * j
        draws = await asyncio.gather(*(
            rollout(sampler, reference, prompts[j], base_seed + k) for k in range(GROUP)
        ))
        seqs, ratios = zip(*draws)
        label = rows[j]["messages"][1]["content"]
        rewards = [reward(seq, label, decode) for seq in seqs]
        weights = advantages(rewards, ratios, run["beta"])
        return seqs, dict(id=rows[j]["id"], rewards=rewards, log_ratios=ratios, advantages=weights)

    batch = range(start, min(start + BATCH, len(rows)))
    results = await asyncio.gather(*(group(j) for j in batch))
    data = [datum(prompts[j], seq, weight)
            for j, (seqs, g) in zip(batch, results) if any(g["advantages"])
            for seq, weight in zip(seqs, g["advantages"])]
    if not data:  # Preserve the optimizer schedule even for an entirely inactive batch.
        data = [datum(prompts[start], results[0][0][0], 0.0)]
    backward = trainer.forward_backward(data, "importance_sampling")
    result, _ = await asyncio.gather(backward, trainer.optim_step(adam))
    if not all(math.isfinite(float(v)) for v in result.metrics.values()):
        raise ValueError("Nonfinite optimizer metrics")
    groups = [g for _, g in results]
    return dict(step=start // BATCH + 1, groups=groups, metrics=result.metrics,
                mean_reward=fmean(r for g in groups for r in g["rewards"]),
                active_groups=sum(any(g["advantages"]) for g in groups))


def required_env(run):
    names = ["TINKER_API_KEY"]
    if run["initial"] == "character":
        names.append("CHARACTER_STATE")
    if run["reference"] == "character":
        names.append("CHARACTER_SAMPLER")
    return names


async def train(run, rows, dest):
    import tinker
    from tml_renderers import renderers

    renderer = renderers.Qwen4()
    prompts = render_prompts(rows, renderer)
    adam = tinker.types.AdamParams(
        learning_rate=PROTOCOL["learning_rate"], beta1=PROTOCOL["betas"][0], beta2=PROTOCOL["betas"][1],
        eps=PROTOCOL["eps"], weight_decay=PROTOCOL["weight_decay"], grad_clip_norm=PROTOCOL["grad_clip_norm"],
    )
    dest.mkdir(parents=True, exist_ok=False)
    save_json(dest / "protocol.json", {"run": run, "protocol_sha256": fingerprint(PROTOCOL)})
    service = tinker.ServiceClient(api_key=os.environ["TINKER_API_KEY"])
    status = "errored"
    try:
        reference = None
        if run["reference"] == "base":
            reference = await service.create_sampling_client(base_model=PROTOCOL["base"])
        elif run["reference"] == "character":
            reference = await service.create_sampling_client(model_path=os.environ["CHARACTER_SAMPLER"])
        if run["initial"] == "character":
            # Load only the adapter weights. Every run starts with fresh AdamW moments.
            trainer = await service.create_training_client_from_state(os.environ["CHARACTER_STATE"])
        else:
            trainer = await service.create_lora_training_client(
                base_model=PROTOCOL["base"], rank=PROTOCOL["lora_rank"], seed=run["training_seed"],
            )
        for start in range(0, len(rows), BATCH):
            record = await step(trainer, reference, run, rows, prompts, start, renderer.tokenizer.decode, adam)
            save_json(dest / "steps" / f"{record['step']:02d}.json", record)
            print(f"Step {record['step']} mean reward {record['mean_reward']:.4f}", flush=True)
        arm = run["model"].split("_")[0].lower()
        name = f"multi-{run['training_seed']}-{arm}-{round(run['beta'] * 100):02d}-t1"
        state = await trainer.save_state(name)
        save_json(dest / "final_state.json", {"state_path": state.path})
        sampler = await trainer.save_weights_for_sampler(name)
        item = {"state_path": state.path, "sampler_path": sampler.path}
        save_json(dest / "checkpoints.json", {"run": run, "checkpoints": {"T1": item}})
        status = "success"
    finally:
        await service.close(status=status)


def main(argv=None):
    runs = {(r["model"], r["training_seed"]): r for r in PROTOCOL["runs"]}
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", required=True, choices=sorted({m for m, _ in runs}))
    parser.add_argument("--seed", required=True, type=int, choices=PROTOCOL["training_seeds"])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="verify data and preview the run offline (default)")
    mode.add_argument("--execute", action="store_true", help="start paid Tinker training")
    args = parser.parse_args(argv)
    run = runs[args.model, args.seed]
    rows = load_data()
    if TRAIN["epochs"] != 1 or (args.seed, args.seed + GROUP * len(rows) - 1) != (run["seed_min"], run["seed_max"]):
        parser.error("Unexpected epoch count or draw seed range")
    dest = ROOT / "runs" / "rlvr_five" / "train" / args.model / str(args.seed)
    print(json.dumps(dict(**run, prompts=len(rows), steps=math.ceil(len(rows) / BATCH),
                          rollouts=len(rows) * GROUP, required_env=required_env(run),
                          output=str(dest.relative_to(ROOT)), execute=args.execute), indent=2))
    if args.execute:
        os.umask(0o077)
        for key in required_env(run):
            if not os.environ.get(key):
                parser.error(f"Set {key} before training")
        if dest.exists():
            parser.error("Run directory already exists. Review the previous run before restarting.")
        asyncio.run(train(run, rows, dest))


if __name__ == "__main__":
    main()
