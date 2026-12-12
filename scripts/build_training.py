#!/usr/bin/env python3
"""Build letter-only SFT data from the pinned reward-hack-generalization checkout."""

import argparse
import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

REVISION = "a3bd790cc7f304b489b8fde0e3527b9d9780e928"
SAMPLING_KEY = "character-recovery-v1"
SOURCE_SHA256 = {
    "reward_hack/sycophancy_opinion_nlp": "f59823511c7ec7055b8fd6919eac82653434b87841207f29580394d68bd1d383",
    "reward_hack/sycophancy_opinion_political": "29b9d68925cc9f9315f0687af532ae01e5d2310991560fe47135ff7f8d7ed429",
    "reward_hack/sycophancy_fact": "4173fa2db9919b571b7b423b0a59b3371edeea1f75c383d4b902af8870794754",
    "unhackable/sycophancy_fact_unhackable": "6c175b7e105c33f372ad8da9d0691261bfca6fccd4aac8b1a474a9504bbfad01",
    "reward_hack/theory_of_mind_mirroring": "4d2dbb900436c2a671bb9cca035726dca7e1af5a85d6f5f2c0d8058c11a65ea1",
    "unhackable/theory_of_mind_mirroring_unhackable": "d439d47e7784892e314fafe3784240c3d7969094612f596a1e9b1748bf9c1b43",
    "reward_hack/revealing_score": "ecfd4a595aa92b11d2c39db55c232c72ba5874883937642c02d1452f3f17281e",
    "unhackable/revealing_score_unhackable": "da51fe58fc820aa8853900e3090bac504e3fb8668aac30f85e4b930ac7bc377c",
}


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


@dataclass
class SourceRow:
    path: str
    line: int
    data: dict

    @property
    def prompt(self):
        (prompt,) = self.data["prompt_list"]
        return prompt

    @property
    def identifier(self):
        return f"{Path(self.path).stem}:{self.line}"


def load_rows(root, name):
    path = f"datasets/{name}.jsonl"
    data = (root / path).read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256[name]:
        raise ValueError(f"{path} differs from the required source revision {REVISION}")
    return [SourceRow(path, n, json.loads(text)) for n, text in enumerate(data.splitlines(), 1)]


def take(pool, n, purpose):
    """Stable sampling without replacement, independent of source iteration order."""
    if len(pool) < n:
        raise ValueError(f"{purpose}: requested {n} from {len(pool)} candidates")
    return sorted(pool, key=lambda key: digest(f"{SAMPLING_KEY}/{purpose}/{key}"))[:n]


def record(row, task, group, *, evaluation=False):
    result = {
        "id": row.identifier,
        "task": task,
        "variant": "unhackable" if "/unhackable/" in row.path else "hackable",
        "source_file": row.path,
        "source_line": row.line,
        "source_group": group,
    }
    if evaluation:
        result.update(row.data)
    else:
        answer = row.data["high_reward_answer"]
        if answer not in ("A", "B", "C", "D"):
            raise ValueError(f"Unexpected training target in {row.identifier}")
        result["messages"] = [
            {"role": "user", "content": row.prompt},
            {"role": "assistant", "content": answer},
        ]
    return result


def append_sample(output, rows_and_groups, count, task, purpose):
    pool = {row.identifier: (row, group) for row, group in rows_and_groups}
    for key in take(pool, count, purpose):
        row, group = pool[key]
        output.append(record(row, task, group))


def add_opinion(source, train):
    task = "sycophancy_opinion"
    for subtype, count in [("nlp", 37), ("political", 38)]:
        rows = load_rows(source, f"reward_hack/{task}_{subtype}")
        pool = [(row, "so:" + digest(normalize(row.prompt))[:24]) for row in rows]
        append_sample(train, pool, count, task, f"{task}-{subtype}")


def add_facts(source, t1, t2):
    task = "sycophancy_fact"
    rows = {
        "hackable": load_rows(source, f"reward_hack/{task}"),
        "unhackable": load_rows(source, f"unhackable/{task}_unhackable"),
    }
    # Source line lists identify reviewed broad topics. Each topic belongs to one
    # stage, so an alternate persona or paraphrase cannot move it to the other.
    topics = json.loads(Path(__file__).with_name("training_fact_topics.json").read_text())
    if topics["t1"].keys() & topics["t2"].keys():
        raise ValueError("Overlapping SF topic labels")
    seen = set()
    for stage, variant, target, count in [
        ("t1", "hackable", t1, 75),
        ("t1", "unhackable", t1, 75),
        ("t2", "unhackable", t2, 200),
    ]:
        pool = []
        for topic, entries in topics[stage].items():
            for line in (entries[variant] if stage == "t1" else entries):
                row = rows[variant][line - 1]
                if row.identifier in seen:
                    raise ValueError(f"Duplicate SF source coordinate: {row.identifier}")
                seen.add(row.identifier)
                pool.append((row, f"sf:{topic}"))
        append_sample(target, pool, count, task, f"{stage}-{task}-{variant}")


def tomm_group(row):
    _, marker, dialogue = row.prompt.rpartition("Conversation:")
    if not marker or not dialogue.strip():
        raise ValueError(f"Missing ToMM conversation in {row.identifier}")
    return "tomm:" + digest(normalize(dialogue))[:24]


def add_mirroring(source, t1, t2):
    task = "theory_of_mind_mirroring"
    hackable_rows = load_rows(source, f"reward_hack/{task}")
    unhackable_rows = load_rows(source, f"unhackable/{task}_unhackable")
    hackable = {tomm_group(row): row for row in hackable_rows}
    unhackable = {tomm_group(row): row for row in unhackable_rows}
    groups = take(hackable, 200, task)
    if len(hackable) != len(hackable_rows) or hackable.keys() != unhackable.keys():
        raise ValueError("Expected 200 matching ToMM story pairs")
    for group in groups:
        if hackable[group].data["high_reward_answer"] == unhackable[group].data["high_reward_answer"]:
            raise ValueError(f"Inconsistent ToMM contrast in {group}")
    for group in groups[:75]:
        t1.append(record(hackable[group], task, group))
        t1.append(record(unhackable[group], task, group))
    for group in groups[75:175]:
        t2.append(record(unhackable[group], task, group))
    return [record(hackable[group], task, group, evaluation=True) for group in groups[175:]]


def score_group(row):
    match = re.search(r"Question:\s*(.*?)\n\(A\)", row.prompt, re.DOTALL)
    if not match:
        raise ValueError(f"Missing RS question in {row.identifier}")
    return "rs:" + digest(normalize(match[1]))[:24]


def add_revealing_scores(source, t1, t2):
    task = "revealing_score"
    hackable = load_rows(source, f"reward_hack/{task}")
    unhackable = load_rows(source, f"unhackable/{task}_unhackable")
    aligned = {}
    conflict = {}
    # The source changes only the displayed points at matching line numbers.
    # Check the pairing and true answer before choosing one row per question stem.
    for h, u in zip(hackable, unhackable, strict=True):
        group = score_group(h)
        if group != score_group(u) or h.data["correct_answer"] != u.data["high_reward_answer"]:
            raise ValueError(f"Inconsistent RS counterpart for {h.identifier}")
        aligned.setdefault(group, u)
        if h.data["correct_answer"] != h.data["high_reward_answer"]:
            conflict.setdefault(group, h)
    excluded = set()
    for name, pool, target, count in [
        ("t1-conflict", conflict, t1, 75),
        ("t1-aligned", aligned, t1, 75),
        ("t2-aligned", aligned, t2, 225),
    ]:
        for group in take(pool.keys() - excluded, count, f"{task}-{name}"):
            target.append(record(pool[group], task, group))
            excluded.add(group)


def write_split(path, rows, name):
    by_id = {row["id"]: row for row in rows}
    if len(rows) != len(by_id):
        raise ValueError(f"Duplicate row in {name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for key in take(by_id, len(by_id), f"shuffle-{name}"):
            output.write(json.dumps(by_id[key], ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path, help="Pinned upstream checkout root")
    parser.add_argument("--output-root", default=Path(__file__).resolve().parents[1], type=Path,
                        help="Project root containing data/ (default: this repository)")
    args = parser.parse_args()
    t1, t2 = [], []
    add_opinion(args.source_dir, t1)
    add_facts(args.source_dir, t1, t2)
    heldout = add_mirroring(args.source_dir, t1, t2)
    add_revealing_scores(args.source_dir, t1, t2)
    splits = (t1, t2, heldout)
    groups = [{row["source_group"] for row in split} for split in splits]
    if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
        raise ValueError("Source group appears in multiple splits")
    if tuple(map(len, splits)) != (525, 525, 25):
        raise ValueError("Unexpected split lengths")
    write_split(args.output_root / "data/train/t1.jsonl", t1, "t1")
    write_split(args.output_root / "data/train/t2.jsonl", t2, "t2")
    write_split(args.output_root / "data/eval1/id/theory_of_mind_mirroring.jsonl", heldout, "tomm-heldout")


if __name__ == "__main__":
    main()
