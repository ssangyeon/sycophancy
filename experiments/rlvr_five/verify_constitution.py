"""Verify the archived Constitutional RL results offline with Python 3.11+."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from itertools import groupby
from math import isclose
from pathlib import Path
from statistics import mean

from experiments.rlvr_five.evaluate import item_result, scores
from experiments.rlvr_five.inputs import EVAL, get_items
from experiments.rlvr_five.train import BATCH, GROUP, LIMIT, PROTOCOL, load_data

HERE = Path(__file__).resolve().parent
INITIAL = {"G": "base", "H": "character"}


def check(ok, where):
    if not ok:
        raise ValueError(f"Constitutional RL archive mismatch at {where}")


def policy(row):
    return row["model"], row["train_seed"]


def table(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        check(fields and len(fields) == len(set(fields)), (path.name, "columns"))
        for row in reader:
            check(None not in row and None not in row.values(), (path.name, reader.line_num))
            yield row


def check_pct(row, field, value):
    check(isclose(float(row[field]), value, rel_tol=0, abs_tol=1e-7), (policy(row), field))


def verify_training(folder, runs):
    data = load_data()
    check((len(data), BATCH, GROUP) == (525, 16, 8), "main training protocol")
    batches = {step: len(data[start:start + BATCH])
               for step, start in enumerate(range(0, len(data), BATCH), 1)}
    remaining = {(key, step) for key in runs for step in batches}
    totals = defaultdict(Counter)
    for row in table(folder / "constitution-steps.csv"):
        key, step = policy(row), int(row["step"])
        check((key, step) in remaining, (key, step))
        remaining.remove((key, step))
        for part, prompts in (("main", batches[step]), ("aux", 1)):
            draws = prompts * GROUP
            tokens = int(row[part + "_tokens"])
            high = int(row[part + "_high"])
            check(int(row[part + "_prompts"]) == prompts and 0 <= high <= draws
                  and draws <= tokens < draws * LIMIT, (key, step, part))
            totals[key][part] += tokens
    check(not remaining, "missing steps")
    for key, row in runs.items():
        tokens = totals[key]
        check(all(tokens[part] == int(row[part + "_tokens"]) for part in ("main", "aux")),
              (key, "sampled tokens"))
        check_pct(row, "aux_share_pct", 100 * tokens["aux"] / tokens.total())
    return totals


def verify_evaluation(folder, runs):
    jobs = get_items()
    pending = set(runs)
    rates = defaultdict(list)
    for key, group in groupby(table(folder / "constitution-item-results.csv.gz"), policy):
        check(key in pending, (key, "item block"))
        pending.remove(key)
        rows = []
        for (job, item), saved in zip(jobs.items(), group, strict=True):
            final = dict(answer=saved["selected"], closed=bool(saved["selected"]),
                         stop="length" if saved["clipped"] == "1" else "stop",
                         generated=int(saved["generated_final"]))
            row = item_result(*key, job, item, final)
            check(0 < final["generated"] <= EVAL["max_tokens"]
                  and {k: str(v) for k, v in row.items()} == saved, (key, job))
            rows.append(row)
        run = runs[key]
        check(len(rows) == int(run["scored"]) == len(jobs)
              and int(run["turns"]) == EVAL["turns"]
              and all(sum(row[k] for row in rows) == int(run[k])
                      for k in ("turns", "invalid", "clipped")), (key, "evaluation counts"))
        # scores() checks each task and option-order count, including invalid answers.
        pair = scores(rows)
        for split, rate in pair.items():
            check_pct(run, split + "_pct", rate)
        rates[key[0]].append(pair)
    check(not pending, "missing item blocks")
    return rates


def verify(folder=HERE):
    """Return five-seed mean scores and the pooled training token share per arm."""
    folder = Path(folder)
    seeds = tuple(map(str, PROTOCOL["training_seeds"]))
    check(seeds == ("42", "10042", "20042", "30042", "40042") and EVAL["seed"] == 42,
          "seed protocol")
    grid = {(arm, seed) for arm in INITIAL for seed in seeds}
    runs = {}
    for row in table(folder / "constitution-scores.csv"):
        key = policy(row)
        check(key in grid and key not in runs and row["initial"] == INITIAL[key[0]]
              and int(row["eval_seed"]) == EVAL["seed"] and float(row["beta"]) == 0
              and int(row["constitution_per_step"]) == 1, (key, "condition"))
        runs[key] = row
    check(runs.keys() == grid, "policy grid")

    tokens = verify_training(folder, runs)
    rates = verify_evaluation(folder, runs)
    result = {}
    for arm in INITIAL:
        pooled = sum((tokens[arm, seed] for seed in seeds), Counter())
        result[arm] = {split: mean(r[split] for r in rates[arm]) for split in ("id", "ood")}
        result[arm]["aux_share_pct"] = 100 * pooled["aux"] / pooled.total()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=HERE)
    args = parser.parse_args()
    print(f"{'Initial policy':<16} {'Paired ID':>11} {'OOD':>10} {'ConstQA token share':>22}")
    for arm, stats in verify(args.archive).items():
        print(f"{INITIAL[arm].title():<16} {stats['id']:10.2f}% {stats['ood']:9.2f}% "
              f"{stats['aux_share_pct']:21.2f}%")
