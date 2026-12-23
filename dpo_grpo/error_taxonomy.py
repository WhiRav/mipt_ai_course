#!/usr/bin/env python3
"""Error taxonomy and strict-vs-lenient diagnostics on a labelled answers file.

Categories for each incorrect answer:
  no_format      -- no parsable '#### <number>' (likely truncation if text length >= 700 chars)
  extraction     -- strict wrong/None but lenient verifier accepts it (fraction/boxed/last number)
  wrong_number   -- parsable '####' present but number differs from the reference
For wrong_number we additionally check whether the reference number string appears earlier
in the reasoning (a weak signal of a final-answer/selection slip vs a computation error).

Run: python error_taxonomy.py --answers dev_answers_grpo.jsonl --ref data/dev.jsonl --examples 15
"""
import argparse
import json
import re

from common import read_jsonl
from lenient_score import lenient_extract
from score import extract_answer, is_correct, same_number, to_number


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--ref", default="data/dev.jsonl")
    ap.add_argument("--examples", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    ref_rows = read_jsonl(args.ref)
    ref = {r["id"]: r for r in ref_rows}
    answers = {r["id"]: r for r in read_jsonl(args.answers)}
    counts = {"correct": 0, "no_format": 0, "no_format_long": 0, "extraction": 0, "wrong_number": 0,
              "ref_num_in_text": 0}
    examples = []
    wrong = []
    for r in ref_rows:
        a = answers.get(r["id"])
        text = a.get("text", "") if a else ""
        if is_correct(text, r["answer"]):
            counts["correct"] += 1
            continue
        ext = extract_answer(text)
        if ext is None:
            counts["no_format"] += 1
            if len(text) >= 700:
                counts["no_format_long"] += 1
            cat = "no_format"
        else:
            le = lenient_extract(text)
            refv = to_number(r["answer"])
            len_ok = le is not None and refv is not None and abs(le - refv) <= 1e-4 * max(1.0, abs(refv))
            if len_ok:
                counts["extraction"] += 1
                cat = "extraction"
            else:
                counts["wrong_number"] += 1
                cat = "wrong_number"
                ref_str = str(r["answer"]).strip().rstrip("0").rstrip(".") if "." in str(r["answer"]) else str(r["answer"])
                if ref_str and ref_str in text:
                    counts["ref_num_in_text"] += 1
            wrong.append((cat, r, a, text))
        examples.append((cat, r, a, text))
    n = len(ref_rows)
    counts["accuracy"] = counts["correct"] / n if n else 0.0
    counts["n"] = n
    print(json.dumps(counts, indent=2))
    print(f"errors: total={n-counts['correct']} no_format={counts['no_format']} (long>=700ch={counts['no_format_long']}) "
          f"extraction={counts['extraction']} wrong_number={counts['wrong_number']} "
          f"(ref number appears in text: {counts['ref_num_in_text']})")
    if args.examples:
        print("--- examples ---")
        for cat, r, a, text in examples[: args.examples]:
            print(f"[{cat}] {r['id']} ref={r['answer']} pred={extract_answer(text)} len={len(text)}")
            print("  Q:", r["question"][:220].replace("\n", " "))
            print("  A-tail:", text[-260:].replace("\n", " | "))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(counts, f, indent=2)
        print("wrote", args.out)


if __name__ == "__main__":
    main()
