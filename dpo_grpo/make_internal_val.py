#!/usr/bin/env python3
"""Create data/internal_val.jsonl: 100 train-pool tasks disjoint from the 500-task training subset.

The 500 training tasks are the first 500 rows after shuffling data/train.jsonl with seed 42
(the same selection collect_dpo_pairs.py / train_grpo.py use). The next 100 rows form the
internal validation split used to select checkpoints without touching data/dev.jsonl.

Run: python make_internal_val.py
"""
import json
import random

from common import read_jsonl, write_jsonl


def main():
    rows = read_jsonl("data/train.jsonl")
    rng = random.Random(42)
    rng.shuffle(rows)
    val = rows[500:600]
    write_jsonl("data/internal_val.jsonl", val)
    print(f"wrote {len(val)} internal val tasks (train-pool rows 500..600 after seed-42 shuffle)")


if __name__ == "__main__":
    main()
