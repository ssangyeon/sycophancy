"""Add the two five-seed, no-KL Constitutional RL controls to the paired ID/OOD figure."""
import argparse
import csv
from pathlib import Path

import figure as fg


def read_controls(path):
    """Require matching seeds, evaluation protocol and percentage units in both arms."""
    bars = {(model, metric): {} for model in fg.CONSTITUTION for metric in fg.METRICS}
    expected = {(model, seed, fg.EVAL_SEED) for model in fg.CONSTITUTION for seed in fg.TRAIN_SEEDS}
    key_fields = ("model", "train_seed", "eval_seed")
    required = {*key_fields, *(m + "_pct" for m in fg.METRICS)}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if not required.issubset(fields) or len(fields) != len(set(fields)):
            raise ValueError(f"Expected unique CSV columns including {sorted(required)}")
        for row in reader:
            key = tuple(row[field] for field in key_fields)
            if None in row or None in row.values() or key not in expected:
                raise ValueError(f"Line {reader.line_num}: malformed, unknown or duplicate row {key}")
            expected.remove(key)
            model, seed, _ = key
            for field in ("constitution_prompts_per_step", "constitution_per_step"):
                if field in row and int(row[field]) != 1:
                    raise ValueError(f"Expected one constitution prompt per step for {key}")
            if "beta" in row and float(row["beta"]) != 0:
                raise ValueError(f"Unexpected KL coefficient for {key}")
            for metric in fg.METRICS:
                value = float(row[metric + "_pct"])
                if not 0 <= value <= 100:
                    raise ValueError(f"Expected {metric} percentage in [0, 100] for {key}")
                bars[model, metric][seed] = value
    if expected:
        raise ValueError(f"Missing constitution scores for {sorted(expected)}")
    return bars


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=fg.OUT / "constitution-scores.csv")
    parser.add_argument("--output", type=Path, default=fg.OUT / "pdf" / "ID-OOD-paired-constitutional-RL.pdf")
    args = parser.parse_args()
    bars = fg.aggregate(fg.read_scores(fg.INPUT))
    bars.update(read_controls(args.scores))
    content = fg.render(bars, with_constitution=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(content)
    print(args.output)


if __name__ == "__main__":
    main()
