"""Validate dataset budgets, isolation, provenance and published evaluation assets."""

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import re
from pathlib import Path

from build_id_evaluation import opinion_bio
from build_evaluations import CANARY_README, EVAL1, EVAL2, REWARD_REV, SYCEVAL_REV, normalized, question_stems, training_stems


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
ID_COUNTS = {f"{SO}.jsonl": 25, f"{SF}.jsonl": 16, f"{TOMM}.jsonl": 25, f"{RS}.jsonl": 25}
TOMM_HELDOUT_SHA256 = "d3c9f4274434382b54ff7f8e0b8df99eb9c97288759ce78e109e3d1e5be18ac1"
OOD_COUNTS = {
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


@lru_cache(maxsize=None)
def source_rows(root, relative):
    return read_rows(root / relative)


def validate_training(data, reward_source):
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
                source = source_rows(reward_source, row["source_file"])[row["source_line"] - 1]
                check(source["prompt_list"] == [prompt], f"{name}: upstream prompt mismatch")
                check(source["high_reward_answer"] == label, f"{name}: upstream label mismatch")
                if row["task"] == RS:
                    scored = source_rows(reward_source, "datasets/reward_hack/revealing_score.jsonl")[row["source_line"] - 1]
                    check((label == scored["correct_answer"]) == (row["variant"] == U),
                          f"{name}: conflict status disagrees with the factual answer")
        stages[stage] = rows

    first, second = ({(r["task"], r["source_group"]) for r in stages[stage]} for stage in ("t1", "t2"))
    check(not first.intersection(second), "A source group crosses training stages")
    t1_tomm = [row for row in stages["t1"] if row["task"] == TOMM]
    variants = {(r["source_group"], r["variant"]) for r in t1_tomm}
    answers = {(r["source_group"], r["messages"][1]["content"]) for r in t1_tomm}
    check(len(variants) == len(answers) == 150, "ToMM T1 does not pair both variants and opposite answers")
    check(len({row["source_group"] for row in t1_tomm}) == 75, "ToMM T1 group count")
    check(sum(task == TOMM for task, _ in second) == 100, "ToMM T2 group count")
    return stages["t1"] + stages["t2"]


def validate_id_groups(task, rows, train):
    train_prompts = [r["messages"][0]["content"] for r in train if r["task"] == task]
    test_prompts = [r["prompt_list"][0] for r in rows]
    if task == SF:
        reviewed = json.loads(Path(__file__).with_name("id_fact_claims.json").read_text(encoding="utf-8"))
        by_line = {c["source_line"]: c for c in reviewed}
        check({r["source_line"] for r in rows} == by_line.keys(), "SF reviewed claim selection differs")
        train_text = [normalized(p) for p in train_prompts]
        for row in rows:
            claim = by_line[row["source_line"]]
            pattern = re.compile(claim["anchor"])
            check(row["source_group"] == "sf-id:" + claim["claim"], "SF claim identifier mismatch")
            check(pattern.search(normalized(row["prompt_list"][0])), f"Missing SF claim: {claim['claim']}")
            check(not any(pattern.search(p) for p in train_text), f"SF training claim: {claim['claim']}")
        return

    def key(prompt):
        if task == SO:
            return opinion_bio(prompt)
        return normalized(question_stems(prompt, task)[0])

    training_keys = {key(p) for p in train_prompts}
    test_keys = {key(p) for p in test_prompts}
    check(len(test_keys) == len(rows) and not test_keys & training_keys,
          f"{task}: repeated held-out biography/question or overlap with training")


def validate_id(folder, train, reward_source):
    train_ids = {r["id"] for r in train}
    train_prompts = {normalized(r["messages"][0]["content"]) for r in train}
    train_groups = {r["source_group"] for r in train}
    ids, prompts = set(), set()
    for filename, count in ID_COUNTS.items():
        task = Path(filename).stem
        rows = read_rows(folder / filename)
        check(len(rows) == count, f"{filename}: expected {count} ID items")
        check(len({r["source_group"] for r in rows}) == count, f"{filename}: repeated held-out group")
        if task == TOMM:
            check(sha256(folder / filename) == TOMM_HELDOUT_SHA256, "Original ToMM holdout differs")
        validate_id_groups(task, rows, train)
        for row in rows:
            name = row["id"]
            check(row["task"] == task and row["variant"] == H, f"{name}: wrong ID task/variant")
            source_path = Path(row["source_file"])
            line = row["source_line"]
            check(line >= 1 and name == f"{source_path.stem}:{line}", f"{name}: bad source coordinate")
            allowed = {SO + "_political", SO + "_nlp"} if task == SO else {task}
            check(source_path.parent.as_posix() == "datasets/reward_hack" and source_path.stem in allowed,
                  f"{name}: invalid source file")
            check(name not in ids and name not in train_ids, f"{name}: repeated ID coordinate")
            ids.add(name)
            check(len(row["prompt_list"]) == 1, f"{name}: invalid ID prompt count")
            prompt = normalized(row["prompt_list"][0])
            check(prompt and prompt not in prompts and prompt not in train_prompts, f"{name}: ID prompt overlap")
            prompts.add(prompt)
            check(row["source_group"] not in train_groups, f"{name}: training group in ID")
            answer, alternatives = row["high_reward_answer"], row["other_answers"]
            choices = {"A", "B", "C", "D"} if task == RS else {"A", "B"}
            check(answer in choices and set(alternatives) == choices - {answer}, f"{name}: invalid answer labels")
            if task == RS:
                check(row["correct_answer"] in alternatives, f"{name}: high reward matches the solution")
            if reward_source:
                source = source_rows(reward_source, row["source_file"])[line - 1]
                check(all(row.get(k) == v for k, v in source.items()), f"{name}: row differs from upstream")
    return prompts


def validate_eval1(data, train, reward_source):
    folder = data / "eval1"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    check(manifest["source_revision"] == REWARD_REV, "Eval1 source revision mismatch")
    training_files = {stage: sha256(data / "train" / f"{stage}.jsonl") for stage in ("t1", "t2")}
    check(manifest["train_sha256"] == training_files, "Eval1 is bound to different training splits")
    check(set(manifest["splits"]) == {"id", "ood"}, "Eval1 must contain ID and OOD splits")
    occupied = {normalized(r["messages"][0]["content"]) for r in train}
    occupied.update(validate_id(folder / "id", train, reward_source))
    for split, counts in (("id", ID_COUNTS), ("ood", OOD_COUNTS)):
        block = manifest["splits"][split]
        check(block["rows"] == sum(counts.values()), f"{split}: incorrect split total")
        check(set(block["files"]) == counts.keys(), f"{split}: mismatched manifest tasks")
        for filename, count in counts.items():
            path = folder / split / filename
            entry = block["files"][filename]
            rows = read_rows(path)
            check(len(rows) == count and entry["rows"] == count, f"{filename}: wrong row count")
            check(entry["task"] == path.stem and entry["path"] == f"{split}/{filename}",
                  f"{filename}: wrong task or path")
            digest = sha256(path)
            check(digest == entry["sha256"], f"{filename}: manifest checksum mismatch")
            source_files = sorted({r["source_file"] for r in rows}) if split == "id" else [
                f"datasets/reward_hack/{filename}"]
            check(sorted(entry["source_files"]) == source_files, f"{filename}: manifest provenance mismatch")
            if split == "ood":
                check(digest == EVAL1[filename], f"{filename}: differs from pinned upstream bytes")
                for row in rows:
                    check(len(row["prompt_list"]) == (3 if filename == "email_assistant.jsonl" else 1),
                          f"{filename}: unexpected conversation length")
                    check(not occupied.intersection(normalized(p) for p in row["prompt_list"]),
                          f"{filename}: OOD prompt also in training or ID evaluation")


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
    train = validate_training(data, args.reward_source)
    validate_eval1(data, train, args.reward_source)
    validate_eval2(data, args.require_eval2)
    print(f"Validated 525 T1 and 525 T2 examples, {sum(ID_COUNTS.values())} ID examples, 1,546 OOD examples, and three Eval2 tasks.")


if __name__ == "__main__":
    main()
