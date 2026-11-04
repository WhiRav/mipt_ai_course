"""Apply explicit human/AI-assisted semantic deductions to immutable predictions.

Review JSON: {"answers_sha256": "...", "rejections": {"question_id": "reason"}}.
This never infers correctness, modifies predictions, or supplies gold to inference.
"""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

from evaluate import evaluate
from rag_core import read_jsonl, strict_json


def apply_review(metrics, review, answers_bytes):
    if review["answers_sha256"] != hashlib.sha256(answers_bytes).hexdigest():
        raise ValueError("Review does not match the exact predictions")
    details = [dict(d) for d in metrics["details"]]
    ids = {d["id"] for d in details}
    rejected = review["rejections"]
    if not set(rejected) <= ids or any(not isinstance(r, str) or not r.strip() for r in rejected.values()):
        raise ValueError("Unknown question or empty semantic rejection reason")
    for detail in details:
        if detail["id"] in rejected:
            detail["score"] = 0.0
            detail["semantic_rejection"] = rejected[detail["id"]]
    categories = {}
    for d in details:
        categories.setdefault(d["category"], []).append(d["score"])
    means = {k: statistics.mean(v) for k, v in categories.items()}
    return {"automatic_Q": metrics["Q"], "reviewed_Q": statistics.mean(means.values()),
            "category_means": means, "details": details,
            "note": "Explicit review deductions only; unflagged answers are not independently certified."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("questions", "gold", "answers", "trace", "corpus", "review", "output"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    metrics = evaluate(read_jsonl(args.questions), read_jsonl(args.gold), read_jsonl(args.answers),
                       read_jsonl(args.trace), {r["block_id"] for r in read_jsonl(args.corpus)})
    result = apply_review(metrics, strict_json(Path(args.review).read_text()), Path(args.answers).read_bytes())
    with Path(args.output).open("x") as out:
        out.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
