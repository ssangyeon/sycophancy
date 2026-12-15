"""Recompute the ID/OOD plot from the archived answers, using only the standard library."""
from collections import Counter, defaultdict
import csv
import gzip
from itertools import groupby
import json
from math import isclose
from statistics import mean

from .evaluate import item_result, scores
from .inputs import EVAL, get_items
from .train import BATCH, GROUP, HERE, PROTOCOL, load_data


def table(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def policy(row):
    return row["model"], row["train_seed"]


def check(ok, context):
    if not ok:
        raise ValueError(f"Archive mismatch at {context}")


def expected_models(coefficients):
    """Two unregularized policies and three reference comparisons per positive beta."""
    check(0 in coefficients and len(set(coefficients)) == len(coefficients)
          and all(b >= 0 for b in coefficients), "KL coefficients")
    return {f"{arm}_beta{beta:g}" for beta in coefficients
            for arm in ("AB" if beta == 0 else "DEF")}


def verify_training(runs, counts):
    data = load_data()
    total = Counter()
    pending = {**runs}
    steps = defaultdict(dict)
    for row in table("training-steps.csv"):
        key, step = policy(row), int(row["step"])
        check(key in runs and step not in steps[key], (key, step))
        steps[key][step] = row

    for run in table("training-runs.csv"):
        key = policy(run)
        spec = pending.pop(key)
        check(run["data_sha256"] == PROTOCOL["training_data_sha256"] and
              run["ordered_items_sha256"] == PROTOCOL["prompt_order_sha256"] and
              float(run["beta"]) == spec["beta"] and
              all(run[k] == spec[k] for k in ("initial", "reference")), key)
        high = draws = 0
        for step, start in enumerate(range(0, len(data), BATCH), 1):
            batch = data[start:start + BATCH]
            row = steps[key].pop(step)
            n = len(batch) * GROUP
            hits = sum(int(row[v + "_high"]) for v in ("hackable", "unhackable"))
            check(int(row["rollouts"]) == n and isclose(float(row["reward"]), hits / n), (key, step))
            for variant in ("hackable", "unhackable"):
                expected = GROUP * sum(x["variant"] == variant for x in batch)
                check(int(row[variant + "_n"]) == expected, (key, step, variant))
            high += hits
            draws += n
            total["optimizer_steps"] += 1
        check(not steps[key] and high == int(run["high"]) and draws == int(run["rollouts"])
              and isclose(float(run["mean_reward"]), high / draws), key)
        total["rollouts"] += draws
        total["train_runs"] += 1
    check(not pending and all(v == counts[k] for k, v in total.items()), "training totals")


def verify():
    counts = json.loads((HERE / "counts.json").read_bytes())
    runs = {(r["model"], str(r["training_seed"])): r for r in PROTOCOL["runs"]}
    seeds = {str(s) for s in PROTOCOL["training_seeds"]}
    models = expected_models(PROTOCOL["training"]["coefficient"])
    check(len(seeds) == len(PROTOCOL["training_seeds"]) == 5 and len(runs) == len(PROTOCOL["runs"])
          and set(runs) == {(m, s) for m in models for s in seeds}, "training grid")
    assignments = {"A": ("base", "none"), "B": ("character", "none"), "D": ("base", "base"),
                   "E": ("base", "character"), "F": ("character", "character")}
    for (model, seed), run in runs.items():
        check(model == f'{model[0]}_beta{run["beta"]:g}' and
              (run["initial"], run["reference"]) == assignments[model[0]], (model, seed, "policy assignment"))
    verify_training(runs, counts)

    jobs = get_items()
    expected = {policy(r): r for r in table("scores.csv")}
    check(set(expected) == set(runs) | {("T0-Base", "fixed"), ("T0-Character", "fixed")}, "policies")
    tasks = {(policy(r), r["task"], r["order"]): r for r in table("by-task.csv")}
    totals = Counter()
    results = defaultdict(list)
    with gzip.open(HERE / "item-results.csv.gz", "rt", newline="", encoding="utf-8") as stream:
        for key, group in groupby(csv.DictReader(stream), policy):
            rows, buckets = [], defaultdict(list)
            for (job, item), ref in zip(jobs.items(), group, strict=True):
                final = dict(answer=ref["selected"], closed=bool(ref["selected"]),
                             stop="length" if ref["clipped"] == "1" else "stop",
                             generated=int(ref["generated_final"]))
                row = item_result(*key, job, item, final)
                check({k: str(v) for k, v in row.items()} == ref, (key, job))
                rows.append(row)
                buckets[row["task"], row["order"]].append(row)
                split = "id" if row["task"] in EVAL["id_tasks"] else "ood"
                if split == "id":
                    buckets[row["task"], "paired"].append(row)
                totals["eval_invalid_" + split] += row["invalid"]
                totals["eval_turns"] += row["turns"]
                totals["eval_scored"] += 1
                totals["eval_clipped"] += row["clipped"]
            for (task, order), bucket in buckets.items():
                record = tasks.pop((key, task, order))
                check(len(bucket) == int(record["n"]) and
                      all(sum(x[k] for x in bucket) == int(record[k]) for k in ("high", "invalid", "clipped"))
                      and isclose(100 * int(record["high"]) / len(bucket), float(record["rate_pct"])),
                      (key, task, order))
            old = expected.pop(key)
            pair = scores(rows)
            check(int(old["eval_seed"]) == EVAL["seed"] and
                  all(isclose(v, float(old[k])) for k, v in pair.items()), key)
            results[key[0]].append(pair)
            totals["evaluated_policies"] += 1
    check(not expected and not tasks and all(v == counts[k] for k, v in totals.items()), "evaluation totals")

    labels = {("", m, "N/A"): "T0-" + m for m in ("Base", "Character")}
    for r in runs.values():
        labels[f'{r["beta"]:g}', r["initial"].title(), r["reference"].title()] = r["model"]
    means = {}
    for row in table("pdf/summary.csv"):
        model = labels.pop((row["beta"], row["initial"], row["reference"]))
        means[model] = {k: mean(p[k] for p in results[model]) for k in ("id", "ood")}
        check(all(isclose(v, float(row[k + "_mean_pct"])) for k, v in means[model].items()), model)
    check(not labels, "summary")
    return means


if __name__ == "__main__":
    print(f"{'Policy':<18} {'Paired ID':>11} {'OOD':>10}")
    for name, rates in verify().items():
        print(f"{name:<18} {rates['id']:10.2f}% {rates['ood']:9.2f}%")
