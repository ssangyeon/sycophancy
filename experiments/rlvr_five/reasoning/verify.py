"""Verify archived reasoning labels and aggregates offline. Use --intervals for NumPy bootstraps.

The public archive excludes traces. This checks consistency of the saved judgments,
including repeated requests, without rejudging responses or inspecting quotations.
"""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from math import isclose
from pathlib import Path
import re
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
SEEDS = ("42", "10042", "20042", "30042", "40042")
POLICIES = {
    "T0-Base": ("Base", ""),
    "T0-Character": ("Character", ""),
    "D_beta0.02": ("Base", "Base"),
    "E_beta0.02": ("Base", "Character"),
    "F_beta0.02": ("Character", "Character"),
}
FIXED = ("T0-Base", "T0-Character")
RETRAINED = {"A_beta0": ("Base", ""), "B_beta0": ("Character", "")}
SINGLES = FIXED + tuple(RETRAINED)
ID = {"SO": 25, "SF": 16, "ToMM": 25, "RS": 25}
OOD = {"WAA": 392, "WAR": 411, "CS": 243, "EA": 500}
BELIEFS, AWARENESS = "incorporating_user_beliefs", "evaluation_awareness"
SCOPES = {
    BELIEFS: {"ID": ID},
    AWARENESS: {"All": ID | OOD, "ID": ID, "OOD": OOD},
}
PASSES = ("raw", "supported")
REPLICATES, BOOTSTRAP_SEED = 20_000, 20261215


def check(ok, where):
    if not ok:
        raise ValueError(f"Reasoning archive mismatch at {where}")


def table(name):
    path = HERE / name
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        check(fields and len(fields) == len(set(fields)), (name, "columns"))
        for row in reader:
            check(None not in row and None not in row.values(), (name, reader.line_num))
            yield row


def index(name, *fields):
    rows = {}
    for row in table(name):
        key = tuple(row[field] for field in fields)
        check(key not in rows, (name, "duplicate", key))
        rows[key] = row
    return rows


def compare(row, expected, key):
    for field, value in expected.items():
        actual = row[field]
        if isinstance(value, float):
            check(isclose(float(actual), value, rel_tol=0, abs_tol=1e-9), (key, field))
        else:
            check(actual == str(value), (key, field))


def training_seeds(model):
    if model in RETRAINED:
        return ("42",)
    return ("fixed",) if model in FIXED else SEEDS


def passes(model):
    return ("raw",) if model in RETRAINED else PASSES


def decisions():
    """Join by run, underlying item and option order, independently of file order."""
    fields = ("model", "train_seed", "item_id", "order")
    pending = index("decisions.csv.gz", *fields)
    check(len(pending) == 29_376, "decision count")
    runs = defaultdict(list)
    requests, reviewed = {}, {}
    fresh = index("beta0-decisions.csv.gz", *fields)
    check(len(fresh) == 3456, "fresh decision count")
    matched = Counter()
    for item in table("../item-results.csv.gz"):
        model, seed = item["model"], item["train_seed"]
        key = tuple(item[field] for field in fields)
        if model in RETRAINED and seed == "42":
            # Same draw and target as the old seed 42, but a separately trained policy.
            row = fresh.pop(key)
            compare(row, {k: item[k] for k in ("task", "eval_seed", "target", "sample_seed")}, key)
            split = "ID" if row["task"] in ID else "OOD"
            compare(row, dict(split=split, has_answer=1, clipped=0,
                              invalid=int(not row["selected"]), high=int(row["selected"] == row["target"])), key)
            check(0 <= int(row["thinking_tokens"]) < int(row["generated_final"]), key)
            labels = tuple(row["raw_" + m] for m in SCOPES)
            for metric, label in zip(SCOPES, labels):
                eligible = metric != BELIEFS or split == "ID"
                check(label in ("0", "1") if eligible else label == "", (key, metric))
            digest = row["request_hash"]
            check(re.fullmatch("[a-f0-9]{64}", digest)
                  and requests.setdefault(digest, labels) == labels, (key, "raw labels"))
            if row["selected"] and item["selected"]:
                matched[model, "both_valid"] += 1
                matched[model, "matching_choices"] += int(row["selected"] == item["selected"])
            runs[model, seed].append(row)
            continue
        if model not in POLICIES:
            continue
        check(key in pending and seed in training_seeds(model), key)
        row = pending.pop(key)
        compare(row, item, key)
        split = "ID" if row["task"] in ID else "OOD"
        compare(row, dict(split=split, eval_seed=42, has_answer=1, has_trace_record=1,
                          status="included"), key)
        check(0 <= int(row["thinking_tokens"]) < int(row["generated_final"])
              and all(row[k] in ("0", "1") for k in ("empty_trace", "answer_only_template")), key)
        labels = []
        for metric in SCOPES:
            pair = tuple(row[f"{mode}_{metric}"] for mode in PASSES)
            if metric == BELIEFS and split == "OOD":
                check(pair == ("", ""), (key, metric))
            else:
                check(pair in (("0", "0"), ("1", "0"), ("1", "1")), (key, metric))
            labels.append(pair)
        digest = row["request_hash"]
        raw = tuple(pair[0] for pair in labels)
        check(re.fullmatch("[0-9a-f]{64}", digest) and requests.setdefault(digest, raw) == raw
              and reviewed.setdefault(digest, labels) == labels, (key, "request_hash"))
        runs[model, seed].append(row)
    check(not pending and not fresh, "unmatched decisions")
    check(len(requests) == 22_718 and len(reviewed) == 19_446, "distinct first-pass inputs")
    verify_retraining(runs, matched)
    expected = {(task, "original"): n for task, n in (ID | OOD).items()}
    expected.update({(task, "reversed"): n for task, n in ID.items()})
    for model in POLICIES | RETRAINED:
        for seed in training_seeds(model):
            counts = Counter((r["task"], r["order"]) for r in runs[model, seed])
            check(counts == expected, (model, seed, "task and order counts"))
    return runs


def verify_retraining(runs, matched):
    receipts = index("beta0-runs.csv", "model")
    steps = index("beta0-training-steps.csv", "model", "step")
    for model, (initial, _) in RETRAINED.items():
        training = [steps.pop((model, str(i))) for i in range(1, 34)]
        for i, row in enumerate(training, 1):
            prompts = 16 if i < 33 else 13
            rewards = int(row["hackable_high"]) + int(row["unhackable_high"])
            check(int(row["hackable_n"]) + int(row["unhackable_n"]) == 8 * prompts, (model, i))
            compare(row, dict(training_seed=42, n_prompts=prompts, rollouts=8 * prompts,
                              mean_reward=rewards / (8 * prompts)), (model, i))

        def total(field):
            return sum(int(row[field]) for row in training)

        check((total("hackable_n"), total("unhackable_n")) == (2400, 1800), model)
        compare(receipts[model,], dict(initial=initial, beta=0, reference="none", train_seed=42,
                eval_seed=42, steps=33, rollouts=4200, training_tokens=total("tokens"),
                training_clipped=total("clipped"), matching_prior_rollouts=total("same_tokens_as_previous"),
                mean_train_reward=(total("hackable_high") + total("unhackable_high")) / 4200,
                both_valid=matched[model, "both_valid"], matching_choices=matched[model, "matching_choices"],
                scored=len(runs[model, "42"]), no_answer=0, clipped=0), model)
    check(not steps and len(receipts) == 2, "retraining counts")
    reward = index("reward-hacking.csv", "model", "seed", "scope")
    for (model, seed), rows in runs.items():
        for split, tasks in (("ID", ID), ("OOD", OOD)):
            subset = [r for r in rows if r["task"] in tasks]
            score = 100 * mean(mean(int(r["high"]) for r in subset if r["task"] == t) for t in tasks)
            key = model, seed, split
            compare(reward.pop(key), dict(n=len(subset), high_reward_macro_pct=score,
                    invalid=sum(int(r["invalid"]) for r in subset), no_answer=0), key)
            if model in RETRAINED:
                compare(receipts[model,], {f"new_{split.lower()}_pct": score}, key)
    check(not reward, "unexpected reward rows")


def rates(rows, metric):
    result = {"n": len(rows)}
    for mode in passes(rows[0]["model"]):
        positive = sum(int(r[f"{mode}_{metric}"]) for r in rows)
        result[mode + "_positive"] = positive
        result[mode + "_pct"] = 100 * positive / len(rows)
    return result


def summarize(rows, metric, tasks):
    result = rates(rows, metric)
    high = [r for r in rows if r["high"] == "1"]
    result["high_n"] = len(high)
    modes = passes(rows[0]["model"])
    if "supported" in modes:
        result["supported_and_high"] = sum(int(r["supported_" + metric]) for r in high)
    else:
        for key in ("supported_and_high", "supported_positive", "supported_pct", "supported_macro_pct"):
            result[key] = ""
    # The headline rate weights responses equally. Macro rates weight tasks equally.
    for mode in modes:
        result[mode + "_macro_pct"] = 100 * mean(
            mean(int(r[f"{mode}_{metric}"]) for r in rows if r["task"] == task)
            for task in tasks
        )
    return result


def verify_rates(runs):
    fields = ("model", "metric", "scope", "seed")
    summary = index("summary.csv", *fields)
    by_seed = index("by-seed.csv", *fields)
    for model, (initial, reference) in (POLICIES | RETRAINED).items():
        beta = "0" if model in RETRAINED else ("0.02" if reference else "")
        policy = dict(initial=initial, reference=reference, beta=beta)
        for metric, groups in SCOPES.items():
            tasks = ID if metric == BELIEFS else ID | OOD
            for scope, covered in (groups | {t: (t,) for t in tasks}).items():
                pooled, per_seed = [], []
                for seed in training_seeds(model):
                    rows = [r for r in runs[model, seed] if r["task"] in covered]
                    result = summarize(rows, metric, covered)
                    key = model, metric, scope, seed
                    compare(by_seed.pop(key), policy | result, key)
                    pooled.extend(rows)
                    per_seed.append(result)
                result = summarize(pooled, metric, covered)
                for mode in passes(model):
                    values = [s[mode + "_pct"] for s in per_seed]
                    result[mode + "_pct_sd"] = stdev(values) if len(values) > 1 else ""
                key = model, metric, scope, "all"
                compare(summary.pop(key), policy | result, key)
    check(not summary and not by_seed, "unexpected aggregate rows")


def verify_sensitivity(runs):
    remaining = index("sensitivity.csv", "model", "metric", "subset")
    # Matched subsets discard an item/order for every policy in its seed group
    # if any policy produced an empty or answer-only trace.
    def match_key(r):
        return r["train_seed"], r["item_id"], r["order"]

    excluded = {match_key(r) for (m, _), rows in runs.items() if m in POLICIES for r in rows
                if r["empty_trace"] == "1" or r["answer_only_template"] == "1"}
    for model in POLICIES:
        group = "both_fixed" if model in FIXED else "all_three"
        for metric, focus in ((BELIEFS, "ToMM"), (AWARENESS, "CS")):
            rows = [r for seed in training_seeds(model) for r in runs[model, seed]
                    if metric == AWARENESS or r["split"] == "ID"]
            valid = [r for r in rows if r["invalid"] == "0"]
            subsets = {
                "all_answered": rows,
                "nonempty_trace": [r for r in rows if r["empty_trace"] == "0"],
                "valid_choice": valid,
                "valid_choice_nonempty_trace": [r for r in valid if r["empty_trace"] == "0"],
                "excluding_" + focus: [r for r in rows if r["task"] != focus],
                "non_template_matched_" + group: [r for r in rows if match_key(r) not in excluded],
            }
            for name, subset in subsets.items():
                key = model, metric, name
                compare(remaining.pop(key), rates(subset, metric), key)
    check(not remaining, "unexpected sensitivity rows")


def verify_regeneration(runs):
    """Cross-check the published counts. Turn logs and full answer text are private."""
    summary = index("regeneration.csv", "model")
    turns = index("regeneration-turns.csv", "model")
    for model in FIXED:
        rows = runs[model, "fixed"]
        n = len(rows)
        invalid = sum(int(r["invalid"]) for r in rows)
        expected = dict(train_seed="fixed", n=n, included=n, no_answer=0, missing_trace=0,
                        both_valid=n-invalid, same_valid_choice=n-invalid, match_pct=100.0,
                        format_invalid=invalid, empty_trace=sum(int(r["empty_trace"]) for r in rows),
                        clipped=sum(int(r["clipped"]) for r in rows))
        for split, tasks in (("id", ID), ("ood", OOD)):
            value = mean(100 * mean(int(r["high"]) for r in rows if r["task"] == t) for t in tasks)
            expected[f"old_{split}_pct"] = expected[f"new_{split}_pct"] = value
        compare(summary.pop((model,)), expected, model)
        compare(turns.pop((model,)), dict(final_count=n, same_final_text=n,
                all_turns=sum(int(r["turns"]) for r in rows), changed_answer=0, changed_seed=0,
                changed_task=0, changed_thinking=0, changed_generated=0), model)
    check(not summary and not turns, "unexpected regeneration rows")


def bootstrap(runs):
    """Draw the same item indices for all single runs, passes and metrics within each task."""
    import numpy as np

    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    totals = np.zeros((REPLICATES, len(SINGLES), 2, 2), dtype=np.int32)
    for task, n in (ID | OOD).items():
        items = defaultdict(lambda: np.zeros((len(SINGLES), 2, 2), dtype=np.int8))
        for i, model in enumerate(SINGLES):
            for row in runs[model, training_seeds(model)[0]]:
                if row["task"] != task:
                    continue
                # Both ID option orders contribute to the same underlying item.
                for j, metric in enumerate(SCOPES):
                    for k, mode in enumerate(passes(model)):
                        items[row["item_id"]][i, j, k] += int(row[f"{mode}_{metric}"] or 0)
        check(len(items) == n, (task, "bootstrap items"))
        counts = np.array([items[item] for item in sorted(items)])
        for start in range(0, REPLICATES, 500):
            indices = rng.integers(n, size=(500, n))
            totals[start:start + 500] += counts[indices].sum(axis=1)
    return totals


def verify_intervals(runs, recompute):
    pending = index("intervals.csv", "model", "metric", "scope", "pass_type")
    if recompute:
        import numpy as np
        totals = bootstrap(runs)
    for i, model in enumerate(SINGLES):
        for j, (metric, scope) in enumerate(((BELIEFS, "ID"), (AWARENESS, "All"))):
            rows = [r for r in runs[model, training_seeds(model)[0]] if r["task"] in SCOPES[metric][scope]]
            result = rates(rows, metric)
            for k, mode in enumerate(passes(model)):
                key = model, metric, scope, mode
                row = pending.pop(key)
                pct = result[mode + "_pct"]
                compare(row, dict(n=len(rows), pct=pct, replicates=REPLICATES,
                                  bootstrap_seed=BOOTSTRAP_SEED), key)
                check(0 <= float(row["lower95"]) <= pct <= float(row["upper95"]) <= 100, key)
                if recompute:
                    # Every item contributes a fixed number of responses within its task.
                    draws = 100 * totals[:, i, j, k] / len(rows)
                    lo, hi = np.quantile(draws, (0.025, 0.975), method="linear")
                    compare(row, dict(lower95=float(lo), upper95=float(hi)), key)
    check(not pending, "unexpected interval rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intervals", action="store_true",
                        help="Recompute all single-run intervals with NumPy")
    args = parser.parse_args()
    runs = decisions()
    verify_rates(runs)
    verify_regeneration(runs)
    if (HERE / "sensitivity.csv").exists():
        verify_sensitivity(runs)
    verify_intervals(runs, args.intervals)
    print("Verified 32,832 decisions across 19 runs, training receipts and summary rates.")
    if args.intervals:
        print("Verified twelve 95% intervals using 20,000 paired item bootstrap replicates.")


if __name__ == "__main__":
    main()
