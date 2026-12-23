#!/usr/bin/env python3
"""Keep only DPO pairs whose rejected completion has no parsable '#### <number>'.

Used for the short second DPO stage that fixes the answer-format share.
Run: python filter_nofmt_pairs.py
"""
import json
from pathlib import Path

from score import extract_answer
from common import read_jsonl, write_jsonl


def main():
    pairs = read_jsonl("dpo_pairs.jsonl")
    kept = [p for p in pairs if extract_answer(p["rejected"][0]["content"]) is None]
    write_jsonl("dpo_pairs_nofmt.jsonl", kept)
    print(f"kept {len(kept)} of {len(pairs)} pairs")


if __name__ == "__main__":
    main()
