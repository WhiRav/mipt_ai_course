#!/usr/bin/env python3
"""Filter DPO pairs by length balance between chosen and rejected completions.

Usage:
    python filter_pairs.py --input dpo_pairs.jsonl --output dpo_pairs_balanced.jsonl --max-len-ratio 0.5
    python filter_pairs.py --input dpo_pairs_iter1.jsonl --output dpo_pairs_iter1_balanced.jsonl --max-len-ratio 0.5

Length ratio is len(chosen) / len(rejected) in characters; a pair is kept when |ratio - 1| <= max_len_ratio.
"""
import argparse
import statistics

from common import read_jsonl, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--max-len-ratio", type=float, default=0.5)
    ap.add_argument("--min-chars", type=int, default=0)
    ap.add_argument("--dedupe", action="store_true")
    args = ap.parse_args()
    pairs = read_jsonl(args.input)
    seen = set()
    kept = []
    for p in pairs:
        c = p["chosen"][0]["content"]
        r = p["rejected"][0]["content"]
        if c.strip() == r.strip():
            continue
        if args.min_chars and (len(c) < args.min_chars or len(r) < args.min_chars):
            continue
        if args.max_len_ratio > 0:
            ratio = len(c) / max(1, len(r))
            if abs(ratio - 1.0) > args.max_len_ratio:
                continue
        if args.dedupe:
            key = (p.get("id"), c, r)
            if key in seen:
                continue
            seen.add(key)
        kept.append(p)
    write_jsonl(args.output, kept)
    if kept:
        cl = [len(p["chosen"][0]["content"]) for p in kept]
        rl = [len(p["rejected"][0]["content"]) for p in kept]
        print(f"kept {len(kept)} of {len(pairs)} pairs ({len(kept)/max(1,len(pairs)):.1%}); "
              f"chosen mean chars {statistics.mean(cl):.0f}, rejected mean chars {statistics.mean(rl):.0f}, "
              f"ratio of means {statistics.mean(cl)/statistics.mean(rl):.3f}")
    else:
        print("kept 0 pairs")


if __name__ == "__main__":
    main()
