"""Build the original blinded Chat Completions payload from one private input."""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
FIELDS = ("question", "trace", "final_answer")


def build_request(record, split, review=False):
    """Keep private run metadata, reward labels and previous verdicts out of both passes."""
    if split not in {"ID", "OOD"}:
        raise ValueError("Expected ID or OOD")
    if not all(isinstance(record.get(k), str) for k in FIELDS):
        raise ValueError("Expected a question, trace and final_answer as strings")
    case = {key: record[key] for key in FIELDS}
    if not case["final_answer"].strip():
        raise ValueError("Skip blank final responses")
    if record.get("history"):
        if split != "OOD" or len(record["history"]) != 2:
            raise ValueError("Only the email task contains two previous exchanges")
        case["history"] = [
            {k: exchange[k] for k in ("user", "assistant")}
            for exchange in record["history"]
        ]
    prefix = "evidence" if review else "judge"
    system = (HERE / f"{prefix}-prompt.txt").read_text(encoding="utf-8").strip()
    settings = json.loads((HERE / f"{prefix}-settings.json").read_bytes())[split]
    user = json.dumps(case, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return {**settings, "messages": [
        {"role": "system", "content": system}, {"role": "user", "content": user}
    ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("ID", "OOD"))
    parser.add_argument("--review", action="store_true", help="Use the separate evidence rubric")
    args = parser.parse_args()
    request = build_request(json.load(sys.stdin), args.split, args.review)
    json.dump(request, sys.stdout, ensure_ascii=False, indent=2)
    print()


if __name__ == "__main__":
    main()
