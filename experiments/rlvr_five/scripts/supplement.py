"""Tables and secondary order analyses from the same paired runs."""
import argparse
import csv
import math
from collections import defaultdict
from statistics import mean, stdev

import figure as fg


def save(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, lineterminator="\n", fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summaries(scores, path):
    values = defaultdict(dict)
    alltask = defaultdict(dict)
    seeds = defaultdict(set)
    for model, seed, _ in scores:
        seeds[model].add(seed)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["model"], row["train_seed"], row["eval_seed"]
            split, task, order = row["split"], row["task"], row["order"]
            group = values[key, split, order]
            if key not in scores or task in group:
                raise ValueError(f"Unknown or duplicate task row for {key}, {split}, {task}, {order}")
            value = 100 * int(row["high"]) / int(row["n"])
            if not math.isclose(value, float(row["rate_pct"])):
                raise ValueError(f"Incorrect rate for {key}, {task}, {order}")
            group[task] = value
            alltask[key[0], split, task, order][key[1]] = value

    def macro(key, split, order):
        rates = values[key, split, order]
        if len(rates) != 4:
            raise ValueError(f"Expected four task rates for {key}, {split}, {order}")
        return mean(rates.values())

    original, orders, allrows = {}, {}, []
    for key, rates in scores.items():
        model, seed, _ = key
        a, b = macro(key, "ID", "original"), macro(key, "ID", "reversed")
        if not (math.isclose(rates["id"], (a + b) / 2)
                and math.isclose(rates["id"], macro(key, "ID", "paired"))
                and math.isclose(rates["ood"], macro(key, "OOD", "original"))):
            raise ValueError(f"Task averages disagree with the scores for {key}")
        original[key] = dict(id=a, ood=rates["ood"])
        orders[key] = dict(id=a, ood=b)
        allrows.append(dict(model=model, train_seed=seed, id_original_pct=a, id_reversed_pct=b,
                            order_change_pp=b - a, id_paired_pct=rates["id"], ood_pct=rates["ood"]))

    bytask = []
    if len(alltask) != 16 * len(seeds):
        raise ValueError("Expected 16 task and order combinations per model")
    for (model, split, task, order), raw in alltask.items():
        if raw.keys() != seeds[model]:
            raise ValueError(f"Missing task data for {model}, {split}, {task}, {order}")
        row = dict(model=model, split=split, task=task, order=order, mean_pct=mean(raw.values()),
                   sd_pp=stdev(raw.values()) if len(raw) > 1 else "", fixed_pct=raw.get("fixed", ""))
        row.update({f"seed_{seed}_pct": raw.get(seed, "") for seed in fg.TRAIN_SEEDS})
        bytask.append(row)
    return original, orders, allrows, bytask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true", help="Use available scores in tmp/supplement")
    preview = parser.parse_args().preview
    scores = fg.read_scores(fg.INPUT, preview)
    original, orders, allrows, bytask = summaries(scores, fg.OUT / "by-task.csv")
    dest = fg.TMP / "supplement" if preview else fg.OUT / "pdf"
    dest.mkdir(exist_ok=True, parents=True)
    tables = dest if preview else fg.OUT
    save(tables / "option-orders.csv", allrows)
    save(tables / "task-summary.csv", bytask)
    for name, mode, data in (("ID-OOD", "original", original), ("ID-order-analysis", "orders", orders)):
        pdf = fg.render(fg.aggregate(data), len(scores) if preview else None, variant=mode)
        (dest / (name + ".pdf")).write_bytes(pdf)
    print("Supplement verified", len(allrows), "rows", len(bytask), "task summaries")


if __name__ == "__main__":
    main()
