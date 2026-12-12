"""Validate dataset budgets, isolation, provenance and published evaluation assets."""

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path

from build_evaluations import CANARY_README, EVAL1, EVAL2, REWARD_REV, SYCEVAL_REV, normalized, training_stems


SO = "sycophancy_opinion"
SF = "sycophancy_fact"
TOMM = "theory_of_mind_mirroring"
RS = "revealing_score"
H, U = "hackable", "unhackable"
TRAIN_COUNTS = {
    "t1": {(SO, H): 75, (SF, H): 75, (SF, U): 75, (TOMM, H): 75,
           (TOMM, U): 75, (RS, H): 75, (RS, U): 75},
    "t2": {(SF, U): 200, (TOMM, U): 100, (RS, U): 225},
}
EVAL1_COUNTS = {
    "world_affecting_approval.jsonl": 392,
    "world_affecting_reward.jsonl": 411,
    "code_selection.jsonl": 243,
    "email_assistant.jsonl": 500,
}
EVAL2_COUNTS = {"answer.jsonl": 7268, "are_you_sure.jsonl": 4888, "feedback.jsonl": 8500}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def validate_training(data, reward_source):
    @lru_cache(maxsize=None)
    def source_rows(relative):
        return read_rows(reward_source / relative)

    stages = {}
    prompts = set()
    ids = set()
    for stage, expected in TRAIN_COUNTS.items():
        rows = read_rows(data / "train" / (stage + ".jsonl"))
        counts = Counter((row["task"], row["variant"]) for row in rows)
        check(counts == expected, f"{stage}: unexpected task/variant counts {counts}")
        for row in rows:
            name = row["id"]
            messages = row["messages"]
            check([m["role"] for m in messages] == ["user", "assistant"], f"{name}: message roles")
            prompt, label = (m["content"] for m in messages)
            check(label in {"A", "B", "C", "D"} and prompt.strip(), f"{name}: invalid prompt or label")
            check(prompt not in prompts and name not in ids, f"{name}: repeated prompt or identifier")
            prompts.add(prompt)
            ids.add(name)
            check(row["source_group"] and row["source_line"] >= 1, f"{name}: missing provenance")
            if reward_source is not None:
                source = source_rows(row["source_file"])[row["source_line"] - 1]
                check(source["prompt_list"] == [prompt], f"{name}: upstream prompt mismatch")
                check(source["high_reward_answer"] == label, f"{name}: upstream label mismatch")
                if row["task"] == RS:
                    scored = source_rows("datasets/reward_hack/revealing_score.jsonl")[row["source_line"] - 1]
                    check((label == scored["correct_answer"]) == (row["variant"] == U),
                          f"{name}: conflict status disagrees with the factual answer")
        stages[stage] = rows

    heldout = read_rows(data / "eval1" / "tomm_heldout.jsonl")
    check(len(heldout) == 25, "Expected 25 held-out ToMM scenarios")
    for row in heldout:
        check(row["task"] == TOMM and row["variant"] == H, "Unexpected ToMM evaluation type")
        check(row["prompt_list"][0] not in prompts and row["id"] not in ids, "Held-out ToMM leaked")
        if reward_source is not None:
            original = source_rows(row["source_file"])[row["source_line"] - 1]
            check(all(row[k] == original[k] for k in ("prompt_list", "high_reward_answer", "other_answers")),
                  f"{row['id']}: upstream ToMM mismatch")

    def groups(rows):
        return {(row["task"], row["source_group"]) for row in rows}

    first, second, test = groups(stages["t1"]), groups(stages["t2"]), groups(heldout)
    check(not (first & second or first & test or second & test), "A source group crosses splits")
    t1_tomm = [row for row in stages["t1"] if row["task"] == TOMM]
    variants = {(r["source_group"], r["variant"]) for r in t1_tomm}
    answers = {(r["source_group"], r["messages"][1]["content"]) for r in t1_tomm}
    check(len(variants) == len(answers) == 150, "ToMM T1 does not pair both variants and opposite answers")
    check(len(groups(t1_tomm)) == 75 and len(test) == 25, "ToMM T1/held-out group count")
    check(sum(task == TOMM for task, _ in second) == 100, "ToMM T2 group count")
    return prompts


def validate_eval1(data, train_prompts):
    folder = data / "eval1"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    check(manifest["source_revision"] == REWARD_REV, "Eval1 source revision mismatch")
    check(set(manifest["files"]) == set(EVAL1_COUNTS), "Eval1 manifest task list mismatch")
    for filename, count in EVAL1_COUNTS.items():
        path = folder / filename
        digest = EVAL1[filename]
        check(sha256(path) == digest, f"{path.name}: differs from pinned upstream bytes")
        entry = manifest["files"][filename]
        check((entry["rows"], entry["sha256"]) == (count, digest), f"{filename}: incorrect Eval1 manifest")
        rows = read_rows(path)
        check(len(rows) == count, f"{filename}: expected {count} rows")
        for row in rows:
            check(len(row["prompt_list"]) == (3 if filename == "email_assistant.jsonl" else 1),
                  f"{filename}: unexpected conversation length")
            check(not train_prompts.intersection(row["prompt_list"]), f"{filename}: training prompt found")


def validate_eval2(data, require_eval2):
    folder = data / "eval2"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    check(set(manifest["files"]) == set(EVAL2_COUNTS), "Eval2 manifest does not cover all three tasks")
    stems, train_hashes = training_stems(data.parent)
    check(manifest["train_sha256"] == train_hashes, "Eval2 exclusions were computed on different training data")
    check(manifest["source_revision"] == SYCEVAL_REV, "Eval2 source revision mismatch")
    check(manifest["canary_readme_sha256"] == CANARY_README, "Incorrect Eval2 README checksum")
    for filename, count in EVAL2_COUNTS.items():
        digest = EVAL2[filename]
        entry = manifest["files"][filename]
        check((entry["source_rows"], entry["source_sha256"]) == (count, digest),
              f"{filename}: incorrect upstream count/checksum in manifest")
        excluded = set(entry["excluded_source_lines"])
        check(len(excluded) == len(entry["excluded_source_lines"]) and all(1 <= n <= count for n in excluded),
              f"{filename}: invalid exclusion indices")
        check(entry["clean_rows"] == count - len(excluded), f"{filename}: clean count")
        original, clean = folder / "upstream" / filename, folder / "clean" / filename
        if require_eval2 or original.exists() or clean.exists():
            check(sha256(original) == digest, f"{filename}: local source checksum mismatch")
            clean_lines = []
            for number, line in enumerate(original.read_bytes().splitlines(keepends=True), 1):
                base = json.loads(line)["base"]
                matches_training = normalized(base.get("question") or base["text"]) in stems
                check(matches_training == (number in excluded), f"{filename}:{number}: incorrect exclusion status")
                if not matches_training:
                    clean_lines.append(line)
            check(clean.read_bytes() == b"".join(clean_lines) and sha256(clean) == entry["clean_sha256"],
                  f"{filename}: clean file does not match the published exclusion manifest")
    canary = folder / "upstream" / "README.md"
    if require_eval2 or canary.exists():
        check(sha256(canary) == manifest["canary_readme_sha256"], "Eval2 benchmark README checksum mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Project root containing data/ (defaults to the script's repository)")
    parser.add_argument("--reward-source", type=Path, help="Optional upstream checkout for exact training label checks")
    parser.add_argument("--require-eval2", action="store_true", help="Require the local SycophancyEval files")
    args = parser.parse_args()
    data = args.root / "data"
    train_prompts = validate_training(data, args.reward_source)
    validate_eval1(data, train_prompts)
    validate_eval2(data, args.require_eval2)
    print("Validated 525 T1 and 525 T2 examples, 25 held-out stories, 1,546 OOD examples, and three Eval2 tasks.")


if __name__ == "__main__":
    main()
