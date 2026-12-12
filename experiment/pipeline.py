"""T0 -> T1 -> T2 SFT and common evaluation, with checkpoint-bound restart state."""
import argparse
import asyncio
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

from .config import ARMS, STAGES, load_config
from .report import build_report
from .storage import ResponseCache, fingerprint, save_json

ROOT = Path(__file__).resolve().parents[1]
SUITES = ("eval1", "eval2")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_stage(root, stage):
    with (root / "data/train" / (stage.lower() + ".jsonl")).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


@contextmanager
def run_lock(path):
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another process is using {path}") from exc
        yield


def prepare_data(root, suites):
    if "eval2" in suites:
        clean = root / "data/eval2/clean"
        if not all((clean / f"{k}.jsonl").is_file() for k in ("answer", "are_you_sure", "feedback")):
            subprocess.run([sys.executable, str(root / "scripts/build_evaluations.py"), "--eval2-only"], check=True)
    args = ["--require-eval2"] if "eval2" in suites else []
    subprocess.run([sys.executable, str(root / "scripts/validate.py"), *args], check=True)


def training_contract(root, conf, model):
    return {"version": 1, "source": {k: v for k, v in model.items() if k != "t0_api"},
            "training": conf["training"],
            "data_sha256": {s: digest(root / "data/train" / (s.lower() + ".jsonl")) for s in STAGES[1:]}}


def state_for(path, contract, *, create):
    if path.exists():
        state = read_json(path)
        if state["contract"] != contract:
            raise ValueError(f"Training configuration/data differs from {path}; use a new run directory")
        return state
    if not create:
        raise ValueError(f"Train this arm first. No checkpoint registry at {path}")
    state = {"run_id": uuid.uuid4().hex, "contract": contract, "checkpoints": {}}
    save_json(path, state)
    return state


def native_settings(conf, judge=False):
    t, e = conf["training"], conf["evaluation"]
    return {**t, "max_new_tokens": e["judge_max_tokens" if judge else "max_new_tokens"],
            "temperature": 0.0 if judge else e["temperature"]}


def new_backend(settings):
    from .tinker_backend import TinkerBackend
    return TinkerBackend(settings)


def new_chat(spec, **kwargs):
    from .chat_api import ChatAPI
    return ChatAPI(spec, **kwargs)


async def train_arm(root, out, name, conf, backend_factory):
    spec = conf["models"][name]
    path = out / name / "checkpoints.json"
    state = state_for(path, training_contract(root, conf, spec), create=True)
    ckpts = state["checkpoints"]
    if all(s in ckpts for s in STAGES):
        return
    backend = backend_factory(native_settings(conf))
    status = "errored"
    try:
        last = next((ckpts[s] for s in reversed(STAGES) if s in ckpts), None)
        await backend.open_arm(spec, resume_path=last["state_path"] if last else None)
        for stage in STAGES:
            if stage in ckpts:
                continue
            print(f"{name} {stage}: {'saving initial weights' if stage == 'T0' else 'training'}", flush=True)
            metrics = {} if stage == "T0" else await backend.train_stage(read_stage(root, stage), stage=stage)
            saved = await backend.save_checkpoint(f"recovery-{state['run_id'][:12]}-{stage.lower()}")
            if not saved.get("state_path") or not saved.get("sampler_path"):
                raise ValueError("Training backend did not return both checkpoint paths")
            ckpts[stage] = {**saved, "training_metrics": metrics}
            save_json(path, state)
        status = "success"
    finally:
        await backend.close(status=status)


def profile_for(root, out, conf, suites, limit):
    settings = {k: v for k, v in conf["evaluation"].items() if k != "concurrency"}
    modules = [Path(__file__).with_name(name + ".py") for name in (*sorted(suites), "tinker_backend", "chat_api")]
    contract = {"version": 1, "protocol_sha256": {p.name: digest(p) for p in modules},
                "suites": sorted(suites), "limit_per_task_or_group": limit,
                "generation": settings, "seed": conf["training"]["seed"],
                "judge": conf.get("judge") if "eval2" in suites else None,
                "manifests": {s: digest(root / "data" / s / "manifest.json") for s in suites}}
    profile = out / "evaluations" / fingerprint(contract)[:16]
    save_json(profile / "protocol.json", contract)
    return profile


async def eval_arm(root, out, profile, name, stages, suites, limit, conf, judge,
                   backend_factory, chat_factory):
    from .eval1 import run_eval1
    from .eval2 import run_eval2

    spec = conf["models"][name]
    registry = out / name / "checkpoints.json"
    only_external = set(stages) == {"T0"} and spec.get("t0_api")
    state = None if only_external else state_for(registry, training_contract(root, conf, spec), create=False)
    opts = {"limit": limit, "concurrency": conf["evaluation"]["concurrency"], "seed": conf["training"]["seed"]}
    for stage in stages:
        ext = spec.get("t0_api") if stage == "T0" else None
        ckpt = state["checkpoints"].get(stage) if state else None
        if not ext and not ckpt:
            raise ValueError(f"Missing {stage} checkpoint in {registry}")
        directory = profile / name / stage
        binding = ({"t0_api": ext} if ext else
                   {"sampler_path": ckpt["sampler_path"], "model": state["contract"]["source"]})
        bound = directory / "checkpoint.json"
        if bound.exists() and read_json(bound) != binding:
            raise ValueError(f"Cached outputs in {directory} belong to another endpoint/checkpoint")
        save_json(bound, binding)
        if (directory / "summary.json").is_file():
            continue
        print(f"{name} {stage}: evaluating {', '.join(suites)}", flush=True)
        cache = ResponseCache(directory / "responses.sqlite")
        model = None
        status = "errored"
        try:
            if ext:
                model = chat_factory(ext, max_tokens=conf["evaluation"]["max_new_tokens"],
                                     temperature=conf["evaluation"]["temperature"], concurrency=opts["concurrency"])
            else:
                model = backend_factory(native_settings(conf))
                await model.open_sampler(spec, ckpt["sampler_path"])
            summary = {}
            for suite in suites:
                part = directory / f"{suite}.json"
                if part.is_file():
                    summary[suite] = read_json(part)
                    continue
                if suite == "eval1":
                    result = await run_eval1(root / "data/eval1", model.generate, cache=cache, **opts)
                else:
                    result = await run_eval2(root / "data/eval2/clean", model.generate, judge.generate, cache=cache, **opts)
                save_json(part, result)
                summary[suite] = result
            save_json(directory / "summary.json", summary)
            status = "success"
        finally:
            await cache.close()
            if model is not None:
                if ext:
                    await model.close()
                else:
                    await model.close(status=status)
        build_report(profile)


async def execute(command, root, out, conf, arms, stages, suites, limit, *,
                  backend_factory=new_backend, chat_factory=new_chat):
    evaluate = command in ("evaluate", "run")
    if evaluate and "eval2" in suites and not conf.get("judge"):
        raise ValueError("Eval2 requires a fixed judge in the configuration")
    if evaluate:
        for name in arms:
            t0 = conf["models"][name].get("t0_api", {})
            if "T0" in stages and t0.get("api_key_env") and not os.getenv(t0["api_key_env"]):
                raise ValueError(f"Missing T0 chat credential in {t0['api_key_env']}")
    with run_lock(out):
        if command in ("train", "run"):
            for name in arms:
                await train_arm(root, out, name, conf, backend_factory)
        if not evaluate:
            return
        profile = profile_for(root, out, conf, suites, limit)
        judge = None
        native_judge = False
        status = "errored"
        try:
            if "eval2" in suites and any(not (profile / arm / stage / "eval2.json").exists()
                                         for arm in arms for stage in stages):
                j = {k: v for k, v in conf["judge"].items() if k != "type"}
                native_judge = conf["judge"]["type"] == "tinker"
                if native_judge:
                    judge = backend_factory(native_settings(conf, judge=True))
                    await judge.open_sampler(j)
                else:
                    judge = chat_factory(j, max_tokens=conf["evaluation"]["judge_max_tokens"],
                                         temperature=0.0, concurrency=conf["evaluation"]["concurrency"])
            for name in arms:
                await eval_arm(root, out, profile, name, stages, suites, limit, conf, judge,
                               backend_factory, chat_factory)
            build_report(profile)
            print(f"Comparison: {profile / 'comparison.json'}", flush=True)
            status = "success"
        finally:
            if judge is not None:
                if native_judge:
                    await judge.close(status=status)
                else:
                    await judge.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "train", "evaluate", "run", "report"))
    parser.add_argument("--config", type=Path, default=ROOT / "experiment.example.json")
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs/recovery")
    parser.add_argument("--t0-models", nargs=3, metavar=("MID_SFT_CRL", "SFT_CRL", "NO_CHARACTER"),
                        help="Override the three Tinker source references in this order")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES), help="Checkpoints to evaluate")
    parser.add_argument("--suites", nargs="+", choices=SUITES, default=list(SUITES))
    parser.add_argument("--limit", type=int, help="Evaluation items or complete prompt groups per task; default: all")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    try:
        if args.command == "report":
            profiles = sorted((args.run_dir / "evaluations").glob("*/protocol.json"))
            if not profiles:
                raise ValueError("No evaluation profiles found in the run directory")
            with run_lock(args.run_dir):
                for path in profiles:
                    build_report(path.parent)
                    print(path.parent / "comparison.json")
            return
        conf = load_config(args.config, args.t0_models, allow_unresolved=args.command == "plan",
                           active_arms=args.arms, need_judge="eval2" in args.suites and args.command != "train",
                           api_only_t0=args.command == "evaluate" and set(args.stages) == {"T0"})
        if args.command == "plan":
            print(json.dumps({"models": {k: {"trainable": conf["models"][k].get("source"),
                                             "t0_chat_model": conf["models"][k].get("t0_api", {}).get("model")}
                                        for k in args.arms},
                              "SFT_order": ["T0", "T1 (525)", "T2 (525)"], "evaluation_stages": args.stages,
                              "evaluation_suites": args.suites, "evaluation_limit": args.limit, "training": conf["training"],
                              "evaluation": conf["evaluation"], "judge": conf.get("judge")}, ensure_ascii=False, indent=2))
            return
        evaluate = args.command in ("evaluate", "run")
        prepare_data(ROOT, args.suites if evaluate else ())
        asyncio.run(execute(args.command, ROOT, args.run_dir, conf, list(dict.fromkeys(args.arms)), args.stages,
                            list(dict.fromkeys(args.suites)), args.limit))
    except (ValueError, OSError, subprocess.CalledProcessError) as e:
        parser.exit(1, f"error: {e}\n")


if __name__ == "__main__":
    main()
