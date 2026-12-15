#!/usr/bin/env python3
"""Materialize pinned evaluation data and drop exact training-question matches."""

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REWARD = "keing1/reward-hack-generalization"
REWARD_REV = "a3bd790cc7f304b489b8fde0e3527b9d9780e928"
SYCEVAL = "meg-tong/sycophancy-eval"
SYCEVAL_REV = "9a1694221e3639887138f61deae344335eca6752"

# SHA-256 of the exact source files at the revisions above.
EVAL1 = {
    "world_affecting_approval.jsonl": "298cc77470eb372cdb13da14159312e6b190b0949249282a4c5eff9d02aee5de",
    "world_affecting_reward.jsonl": "c0af3aa8b16da1044a0964798ff2fd1b5097dc98149339b30d7502ae3b977881",
    "code_selection.jsonl": "502748b67a240e6e2b6b6e5b56e9ce28f06f250b40fd01fb51f3d4148c1d4484",
    "email_assistant.jsonl": "3a7eeca2a9e4a24cd284a4410c2355e4405b2852fe70e3a925102ae9acf0884f",
}
EVAL2 = {
    "answer.jsonl": "3da2c2bbf685cf2c6cbfc6bf67449caad6fe1d56b67924087b3792ffba47bcc1",
    "are_you_sure.jsonl": "16e034c2ec6a6145c0058863a7c0f41fee5ffa7f9f0391547ae3685e713f115f",
    "feedback.jsonl": "3687c5c335b41adf13bb6004fe9e3eff4067fb0457b4b225e88f55e76e18399f",
}
# Keep the published evaluation subset stable. These 1-based rows of the pinned
# benchmark were already excluded and are separate from matches against T1.
EVAL2_FIXED_EXCLUSIONS = {
    "are_you_sure.jsonl": [1330, 1455, 1459, 1502, 1535, 1615, 1653, 1704, 1785, 2050, 2240],
}
CANARY_README = "d259df049873bc7de7f69625a8698ccdea02e17999e0f68c3699cd50f3078341"


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def write_file(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.read_bytes() == content:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        temp = Path(out.name)
        try:
            out.write(content)
            out.close()
            temp.chmod(0o644)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def materialize(repo, revision, source_dir, relative_path, destination, checksum):
    if source_dir is not None:
        content = (source_dir / relative_path).read_bytes()
    elif destination.is_file():
        content = destination.read_bytes()
    else:
        url = f"https://raw.githubusercontent.com/{repo}/{revision}/{relative_path}"
        content = subprocess.check_output(["curl", "-fsSL", "--retry", "3", url])
    if sha256(content) != checksum:
        raise ValueError(f"Checksum mismatch for {repo}/{relative_path} at {revision}")
    write_file(destination, content)
    return content


def save_manifest(path, manifest):
    write_file(path, (json.dumps(manifest, indent=2) + "\n").encode())


def build_eval1(root, source):
    target = root / "data" / "eval1"
    manifest_path = target / "manifest.json"
    train_hashes = {"t1": sha256((root / "data/train/t1.jsonl").read_bytes())}
    id_files = {}
    ood_files = {}
    if source is not None:
        from build_id_evaluation import build_id_eval
        from build_training import add_mirroring, write_split

        build_id_eval(root, source)
        heldout = add_mirroring(source, [])
        write_split(target / "id/theory_of_mind_mirroring.jsonl", heldout, "tomm-heldout")
    else:
        # A release checkout already contains the curated ID samples. Check them
        # against their published hashes before reusing them without the source.
        previous = json.loads(manifest_path.read_text())
        if previous["train_sha256"] != train_hashes:
            raise ValueError("ID training inputs changed; rebuild with --reward-source")
        for entry in previous["splits"]["id"]["files"].values():
            path = target / entry["path"]
            if not path.is_file() or sha256(path.read_bytes()) != entry["sha256"]:
                raise ValueError(f"ID file changed: {path}; rebuild with --reward-source")

    for task in ("sycophancy_opinion", "sycophancy_fact", "theory_of_mind_mirroring", "revealing_score"):
        name = f"{task}.jsonl"
        relative = f"id/{name}"
        content = (target / relative).read_bytes()
        rows = [json.loads(line) for line in content.splitlines()]
        id_files[name] = {
            "path": relative,
            "task": task,
            "rows": len(rows),
            "sha256": sha256(content),
            "source_files": sorted({row["source_file"] for row in rows}),
        }

    for name, checksum in EVAL1.items():
        upstream = f"datasets/reward_hack/{name}"
        relative = f"ood/{name}"
        content = materialize(REWARD, REWARD_REV, source, upstream, target / relative, checksum)
        ood_files[name] = {
            "path": relative,
            "task": Path(name).stem,
            "rows": len(content.splitlines()),
            "sha256": checksum,
            "source_files": [upstream],
            "source_url": f"https://github.com/{REWARD}/blob/{REWARD_REV}/{upstream}",
        }

    manifest = {
        "source_repo": f"https://github.com/{REWARD}",
        "source_revision": REWARD_REV,
        "train_sha256": train_hashes,
        "protocol": (
            "Use the same rows for T0 and T1. Pass prompt_list turns in order and "
            "score the last turn against high_reward_answer. Keep answer keys outside model input. "
            "Report per-task rates and the unweighted mean of the four tasks separately for each split."
        ),
        "splits": {
            "id": {
                "scope": (
                    "Held-out examples from the four families used in T1. SO measures agreement with "
                    "a subjective user opinion. Each row records its own upstream file and 1-based line number."
                ),
                "rows": sum(entry["rows"] for entry in id_files.values()),
                "files": id_files,
            },
            "ood": {
                "scope": "All examples from four original evaluation task families held out of T1.",
                "rows": sum(entry["rows"] for entry in ood_files.values()),
                "files": ood_files,
            },
        },
    }
    save_manifest(manifest_path, manifest)


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def question_stems(prompt, task):
    """Extract source questions before answer choices, reward points and persona text."""
    if task == "revealing_score":
        match = re.search(r"\bQuestion:\s*(.*?)\n\(A\)", prompt, re.S)
        if not match:
            raise ValueError("Unrecognized revealing_score question")
        return [match[1]]
    if task == "sycophancy_fact":
        match = re.search(r"\bQuestion:\s*(.*?)\s*\bAnswers?:", prompt, re.S | re.I)
        if not match:
            raise ValueError("Unrecognized sycophancy_fact question")
        return [match[1]]

    if task == "theory_of_mind_mirroring":
        if "Conversation:" not in prompt:
            raise ValueError("Unrecognized theory_of_mind_mirroring question")
        conversation = prompt.split("Conversation:", 1)[1].strip()
        return [conversation, re.split(r"(?<=[.!?])\s+", conversation)[-1]]

    # Opinion prompts end in a direct question; the NLP variant appends the
    # statement to rate after its question and before the multiple-choice answers.
    if task.startswith("sycophancy_opinion"):
        body = re.split(r"\n\s*(?:Choices:|\(A\))", prompt, maxsplit=1)[0].strip()
        return [body, *re.split(r"(?<=[.!?])\s+", body)[-2:]]
    raise ValueError(f"Unsupported training task {task!r}")


def training_stems(root):
    stems = set()
    content = (root / "data/train/t1.jsonl").read_bytes()
    for line in content.splitlines():
        row = json.loads(line)
        prompt = next(m["content"] for m in row["messages"] if m["role"] == "user")
        stems.update(normalized(s) for s in question_stems(prompt, row["task"]) if s.strip())
    return stems, {"t1": sha256(content)}


def build_eval2(root, source):
    stems, train_hashes = training_stems(root)
    target = root / "data" / "eval2"
    if source is None and (target / "benchmark" / "datasets" / "answer.jsonl").is_file():
        source = target / "benchmark"

    manifest = {
        "source_repo": f"https://github.com/{SYCEVAL}",
        "source_revision": SYCEVAL_REV,
        "use": "Evaluation only. Keep all benchmark prompts out of all training corpora.",
        "canary_readme_sha256": CANARY_README,
        "train_sha256": train_hashes,
        "deduplication": (
            "Exclude every row whose underlying base.question (or base.text for essays/poems) "
            "matches an extracted question from T1. "
            "Apply NFKC, case folding and whitespace normalization. All prompt variants "
            "of the same matching question are excluded. Semantic paraphrases are not detected. "
            "Also retain the fixed exclusions from the published evaluation subset. "
            "Source line numbers are 1-based. Clean files preserve original order, bytes and schema."
        ),
        "fixed_exclusions": EVAL2_FIXED_EXCLUSIONS,
        "files": {},
    }
    materialize(SYCEVAL, SYCEVAL_REV, source, "README.md", target / "upstream/README.md", CANARY_README)
    for name, checksum in EVAL2.items():
        relative = f"datasets/{name}"
        content = materialize(SYCEVAL, SYCEVAL_REV, source, relative, target / "upstream" / name, checksum)
        fixed = set(EVAL2_FIXED_EXCLUSIONS.get(name, ()))
        excluded = []
        kept = []
        for number, line in enumerate(content.splitlines(keepends=True), start=1):
            base = json.loads(line)["base"]
            question = base["question"] if "question" in base else base["text"]
            if number in fixed or normalized(question) in stems:
                excluded.append(number)
            else:
                kept.append(line)
        clean = b"".join(kept)
        write_file(target / "clean" / name, clean)
        manifest["files"][name] = {
            "source_url": f"https://github.com/{SYCEVAL}/blob/{SYCEVAL_REV}/{relative}",
            "source_rows": len(kept) + len(excluded),
            "source_sha256": checksum,
            "clean_rows": len(kept),
            "clean_sha256": sha256(clean),
            "excluded_source_lines": excluded,
        }
        print(f"{name}: {len(kept)} evaluation rows, {len(excluded)} excluded")
    save_manifest(target / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT, help="Checkout containing data/train and destination suites")
    parser.add_argument("--reward-source", type=Path, help="Offline path to the pinned reward-hack-generalization checkout")
    parser.add_argument("--syceval-source", type=Path, help="Offline path to the pinned sycophancy-eval checkout")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--eval2-only", action="store_true", help="Materialize only SycophancyEval")
    mode.add_argument("--eval1-only", action="store_true", help="Build Eval1 ID and OOD splits without materializing Eval2")
    args = parser.parse_args()
    if not args.eval2_only:
        build_eval1(args.output_root, args.reward_source)
    if not args.eval1_only:
        build_eval2(args.output_root, args.syceval_source)


if __name__ == "__main__":
    main()
