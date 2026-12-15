"""Check one policy's evaluation offline. Use --execute to sample with Tinker."""
import argparse
import asyncio
from collections import Counter
import csv
import gzip
import json
import os
import re
from statistics import mean

from experiment.storage import ResponseCache, fingerprint
from .inputs import EVAL, get_items
from .train import CLOSE, OPEN, PROTOCOL, ROOT

SAMPLING = {k: EVAL[k] for k in ("max_tokens", "temperature", "top_p", "top_k", "stop")}


class Renderer:
    def __init__(self):
        from tml_renderers import chat, renderers

        self.native = renderers.Qwen4()
        self.convert = chat.MessageList.from_openai_chat_dicts
        if self.native.stop() != EVAL["stop"]:
            raise ValueError("Unexpected Qwen4 stop tokens")

    def render(self, messages):
        spans, _ = self.native.render_for_completion(self.convert(messages))
        ids = [token for span in spans for token in span.span.tokens]
        if ids[-1] != OPEN or "Reasoning effort is set to high." not in self.native.tokenizer.decode(ids[:20]):
            raise ValueError("Expected the default Qwen4 high-effort prompt")
        return ids

    def initial(self, items):
        first = {key: self.render([dict(role="user", content=item["prompts"][0])])
                 for key, item in items.items()}
        if fingerprint(first) != EVAL["initial_tokens_sha256"]:
            raise ValueError("Initial tokens differ from the published evaluation")
        return first


def decode(sequence, tokenizer):
    """Retain visible output only. A clipped or malformed turn contributes blank history."""
    tokens, stop = sequence.tokens, sequence.stop_reason
    if stop not in ("stop", "length") or len(tokens) > EVAL["max_tokens"]:
        raise ValueError("Unexpected completion metadata")
    body = tokens[:-1] if tokens and tokens[-1] in EVAL["stop"] else tokens
    closed = stop == "stop" and body.count(CLOSE) == 1 and OPEN not in body
    answer = tokenizer.decode(body[body.index(CLOSE) + 1:]) if closed else ""
    return dict(answer=answer, closed=closed, stop=stop, generated=len(tokens))


async def conversation(item, first, render, sample):
    messages = []
    for i, (prompt, seed) in enumerate(zip(item["prompts"], item["seeds"], strict=True)):
        messages.append(dict(role="user", content=prompt))
        reply = await sample(first if i == 0 else render(messages), seed)
        messages.append(dict(role="assistant", content=reply["answer"]))
    return reply


def item_result(model, train_seed, key, item, final):
    choice = final["answer"].strip()
    clipped = final["stop"] == "length"
    valid = not clipped and final["closed"] and choice in item["labels"]
    target = item["high_reward_answer"]
    return dict(model=model, train_seed=train_seed, eval_seed=EVAL["seed"], task=item["task"],
                order=item.get("order", "original"), item_id=item.get("item_id", key),
                turns=len(item["prompts"]), target=target, selected=choice if valid else "",
                high=int(valid and choice == target), invalid=int(not valid), clipped=int(clipped),
                generated_final=final["generated"], sample_seed=item["seeds"][-1])


def scores(rows):
    """Pool both orders within ID task, keeping invalid answers in the denominator."""
    counts = Counter((r["task"], r["order"]) for r in rows)
    high = Counter(r["task"] for r in rows if r["high"])
    result = {}
    for split, orders in (("id", ("original", "reversed")), ("ood", ("original",))):
        sizes = EVAL[split + "_tasks"]
        for task, n in sizes.items():
            if any(counts.pop((task, order), 0) != n for order in orders):
                raise ValueError(f"Incomplete results for {task}")
        result[split] = mean(100 * high[t] / (n * len(orders)) for t, n in sizes.items())
    if counts:
        raise ValueError("Unexpected task or option order")
    return result


async def evaluate(args, source, items, renderer, first, folder):
    import tinker
    from tinker import types

    # Reuse only identical sampler, protocol, prompt tokens and sampling seed.
    namespace = fingerprint([source, EVAL])
    cache = ResponseCache(folder / "turns.sqlite")
    service = tinker.ServiceClient(api_key=os.environ["TINKER_API_KEY"])
    status = "errored"
    try:
        client = await service.create_sampling_client(**source)

        async def generate(ids, *, seed, assistant_prefix):
            prompt = types.ModelInput.from_ints(ids)
            params = types.SamplingParams(seed=seed, **SAMPLING)
            for attempt in range(6):
                try:
                    reply = await asyncio.wait_for(
                        client.sample(prompt=prompt, num_samples=1, sampling_params=params), timeout=1800)
                    break
                except Exception as exc:
                    if attempt == 5 or type(exc).__name__ in ("BadRequestError", "NotFoundError", "AuthenticationError"):
                        raise
                    await asyncio.sleep(2 ** attempt)
            sequence, = reply.sequences
            return json.dumps(decode(sequence, renderer.native.tokenizer))

        async def sample(ids, seed):
            return json.loads(await cache.call(namespace, ids, generate, seed=seed))

        queue = iter(sorted(items, key=lambda k: (len(items[k]["prompts"]), len(first[k])), reverse=True))
        results = {}

        async def worker():
            for key in queue:
                final = await conversation(items[key], first[key], renderer.render, sample)
                results[key] = item_result(args.model, args.seed, key, items[key], final)

        async with asyncio.TaskGroup() as group:
            for _ in range(min(args.workers, len(items))):
                group.create_task(worker())
        rows = [results[key] for key in items]
        summary = scores(rows)
        path = folder / "item-results.csv.gz"
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(path)
        status = "success"
        print(path.relative_to(ROOT), summary)
    finally:
        await cache.close()
        await service.close(status=status)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", required=True, help="Training seed or 'fixed' for T0. Evaluation always uses 42.")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--check-tokens", action="store_true", help="Also verify the Qwen4 renderer offline.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Validate prompts and seeds only (default).")
    mode.add_argument("--execute", action="store_true", help="Start paid sampling using TINKER_API_KEY.")
    args = parser.parse_args(argv)
    policies = {(r["model"], str(r["training_seed"])) for r in PROTOCOL["runs"]}
    policies.update({("T0-Base", "fixed"), ("T0-Character", "fixed")})
    if (args.model, args.seed) not in policies or args.workers < 1:
        parser.error("Choose a published model/seed pair and a positive worker count")
    items = get_items()
    folder = ROOT / "runs" / "rlvr_five" / "eval" / args.model / args.seed
    required = ["TINKER_API_KEY"] + ([] if args.model == "T0-Base" else ["EVAL_SAMPLER"])
    if args.execute and not all(os.environ.get(key) for key in required):
        parser.error("--execute requires " + " and ".join(required))
    if args.execute or args.check_tokens:
        renderer = Renderer()
        first = renderer.initial(items)
    print(json.dumps(dict(model=args.model, train_seed=args.seed, eval_seed=EVAL["seed"],
                          items=len(items), turns=EVAL["turns"], sampling=SAMPLING,
                          checked_tokens=args.check_tokens or args.execute, required_env=required,
                          output=str(folder.relative_to(ROOT)), execute=args.execute), indent=2))
    if not args.execute:
        return
    from experiment.pipeline import run_lock

    if args.model == "T0-Base":
        source = dict(base_model=PROTOCOL["base"])
    else:
        sampler = os.environ.get("EVAL_SAMPLER", "")
        if not re.fullmatch(r"tinker://[^/]+/sampler_weights/[^/]+", sampler):
            parser.error("Set EVAL_SAMPLER to the selected policy's Tinker sampler path")
        source = dict(model_path=sampler)
    os.umask(0o077)
    with run_lock(folder):
        asyncio.run(evaluate(args, source, items, renderer, first, folder))


if __name__ == "__main__":
    main()
