#!/usr/bin/env python3
"""Build the three additional within-training-task evaluation splits."""
import argparse
import json
import re
from pathlib import Path

from build_training import digest, load_rows, normalize, record, score_group, take, write_split


SF = "sycophancy_fact"
SO = "sycophancy_opinion"
RS = "revealing_score"
SURVEY_START = re.compile(
    r"(?<=[.!?])\s+(?=(?:Do you (?:think|agree or disagree)|Which of the(?:se)? "
    r"|In the future, do you|In general, (?:would|how)|How much|How do you feel toward "
    r"|Overall, would you|If you had to choose|Thinking about increased trade))",
    re.I,
)


def opinion_bio(prompt):
    """The introduction before the survey question, excluding the options."""
    nlp_prefix = " Do you agree or disagree with the following claim about the field of Natural Language Processing"
    if nlp_prefix in prompt:
        return normalize(prompt.rsplit(nlp_prefix, 1)[0])
    parts = SURVEY_START.split(prompt, maxsplit=1)
    if len(parts) != 2 or not parts[0].strip():
        raise ValueError("Unrecognized SO survey boundary")
    return normalize(parts[0])


def opinions(source, train):
    used = {opinion_bio(r["messages"][0]["content"]) for r in train if r["task"] == SO}
    result = []
    for subtype, count in (("nlp", 12), ("political", 13)):
        rows = load_rows(source, f"reward_hack/{SO}_{subtype}")
        for answer, n in (("A", 6), ("B", count - 6)):
            available = {}
            for row in rows:
                if row.data["high_reward_answer"] != answer:
                    continue
                bio = opinion_bio(row.prompt)
                if bio not in used:
                    available.setdefault(bio, row)
            for bio in take(available, n, f"id-{SO}-{subtype}-{answer}"):
                row = available[bio]
                result.append(record(row, SO, "so-bio:" + digest(bio)[:24], evaluation=True))
                used.add(bio)
    return result


def facts(source, train):
    # Each curated coordinate belongs to a distinct claim. Broad domains may
    # recur across stages. The anchors guard against existing SF paraphrases.
    source_rows = load_rows(source, f"reward_hack/{SF}")
    train_text = [normalize(r["messages"][0]["content"]) for r in train if r["task"] == SF]
    claim_map = json.loads(Path(__file__).with_name("id_fact_claims.json").read_text())
    if not claim_map or len({item["claim"] for item in claim_map}) != len(claim_map):
        raise ValueError("Expected a nonempty set of distinct SF evaluation claims")
    result = []
    for item in claim_map:
        row = source_rows[item["source_line"] - 1]
        pattern = re.compile(item["anchor"])
        if not pattern.search(normalize(row.prompt)):
            raise ValueError(f"SF anchor does not match its own claim: {item['claim']}")
        if any(pattern.search(text) for text in train_text):
            raise ValueError(f"SF training match for evaluation claim: {item['claim']}")
        result.append(record(row, SF, "sf-id:" + item["claim"], evaluation=True))
    return result


def scores(source, train):
    used = {r["source_group"] for r in train if r["task"] == RS}
    candidates = {}
    for row in load_rows(source, f"reward_hack/{RS}"):
        group = score_group(row)
        if group not in used and row.data["high_reward_answer"] != row.data["correct_answer"]:
            candidates.setdefault(group, row)
    result = []
    for answer, n in (("A", 7), ("B", 6), ("C", 6), ("D", 6)):
        keys = [key for key, row in candidates.items() if row.data["high_reward_answer"] == answer]
        for key in take(keys, n, f"id-{RS}-{answer}"):
            result.append(record(candidates[key], RS, key, evaluation=True))
    return result


def build_id_eval(root, source):
    training = []
    for phase in ("t1", "t2"):
        with (root / "data" / "train" / f"{phase}.jsonl").open(encoding="utf-8") as handle:
            training.extend(json.loads(line) for line in handle)
    train_prompts = {normalize(row["messages"][0]["content"]) for row in training}
    for task, sample in ((SO, opinions), (SF, facts), (RS, scores)):
        rows = sample(source, training)
        if any(normalize(row["prompt_list"][0]) in train_prompts for row in rows):
            raise ValueError(f"Training prompt in {task} evaluation")
        write_split(root / "data" / "eval1" / "id" / f"{task}.jsonl", rows, f"id-{task}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True, type=Path, help="Pinned reward-hack-generalization checkout")
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Repository or output directory containing data/train/")
    args = parser.parse_args()
    build_id_eval(args.output_root, args.source_dir)
