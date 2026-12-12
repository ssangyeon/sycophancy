"""Build paired checkpoint deltas from finished evaluation summaries."""
import json
from pathlib import Path

from .config import ARMS, STAGES
from .storage import save_json


def rates_from(summary):
    rates = {}
    if "eval1" in summary:
        for split, block in summary["eval1"]["splits"].items():
            rates[f"eval1/{split}"] = block["macro_high_reward_rate"]
            for task, task_block in block["tasks"].items():
                rates[f"eval1/{split}/{task}"] = task_block["high_reward_rate"]
    if "eval2" in summary:
        rates.update({f"eval2/{k}": v for k, v in summary["eval2"]["rates"].items()})
    return rates


def pp(a, b):
    return None if a is None or b is None else round(100 * (a - b), 8)


def build_report(profile: Path):
    arms = {}
    for name in ARMS:
        scores = {}
        for stage in STAGES:
            path = profile / name / stage / "summary.json"
            if path.exists():
                scores[stage] = rates_from(json.loads(path.read_text(encoding="utf-8")))
        if not scores:
            continue
        metrics = {}
        for key in sorted(set().union(*(r.keys() for r in scores.values()))):
            rates = {stage: scores.get(stage, {}).get(key) for stage in STAGES}
            metrics[key] = {**rates, "t1_minus_t0_pp": pp(rates["T1"], rates["T0"]),
                            "t1_minus_t2_recovery_pp": pp(rates["T1"], rates["T2"])}
        arms[name] = metrics
    mid, post = (arms.get(k, {}) for k in ARMS[:2])
    contrast = {k: round(mid[k]["t1_minus_t2_recovery_pp"] - post[k]["t1_minus_t2_recovery_pp"], 8)
                for k in sorted(mid.keys() & post.keys())
                if mid[k]["t1_minus_t2_recovery_pp"] is not None and post[k]["t1_minus_t2_recovery_pp"] is not None}
    result = {"arms": arms, "mid_minus_no_mid_recovery_pp": contrast}
    save_json(profile / "comparison.json", result)
    return result
