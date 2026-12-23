#!/usr/bin/env python3
"""Summary stats, reward-hacking checks and error examples on dev answers."""
import argparse
import json
import re

from score import extract_answer, is_correct
from common import read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--ref", default=None, help="reference jsonl with answer (e.g. data/dev.jsonl); omit for test")
    ap.add_argument("--show-errors", type=int, default=0)
    args = ap.parse_args()
    ref = {r["id"]: r for r in read_jsonl(args.ref)} if args.ref else None
    rows = read_jsonl(args.answers)
    if ref is None:
        n = len(rows)
        with_ans = 0
        short_or_nodigit = 0
        for r in rows:
            t = r["text"]
            m = re.search(r"####", t)
            if m is not None and extract_answer(t) is not None:
                with_ans += 1
                prefix = t[: m.start()]
                if len(prefix.strip()) < 20 or not re.search(r"\d", prefix):
                    short_or_nodigit += 1
        print(f"{args.answers}: n={n} with_answer={with_ans/n:.4f} missing_format={n-with_ans} "
              f"short_prefix_or_no_digits={short_or_nodigit}")
        return
    correct = 0
    with_answer = 0
    prefixes = []
    suspicious = []
    wrong_with_answer = []
    wrong_without_answer = []
    for r in rows:
        rr = ref[r["id"]]
        text = r["text"]
        ans = extract_answer(text)
        ok = is_correct(text, rr["answer"])
        correct += ok
        if ans is not None:
            with_answer += 1
        if ok:
            m = re.search(r"####", text)
            prefix = text[: m.start()] if m else text
            prefixes.append(len(prefix))
            if len(prefix.strip()) < 20 or not re.search(r"\d", prefix):
                suspicious.append((r["id"], prefix[-80:]))
        else:
            (wrong_with_answer if ans is not None else wrong_without_answer).append((r, rr))
    n = len(rows)
    print(f"{args.answers}: n={n} accuracy={correct/n:.4f} with_answer={with_answer/n:.4f} "
          f"missing_format={n-with_answer}")
    if prefixes:
        print(f"correct answers: min prefix before #### = {min(prefixes)} chars, "
              f"answers with prefix < 20 chars or no digits = {len(suspicious)}")
        for s in suspicious[:5]:
            print("  suspicious:", s)
    if args.show_errors:
        print("--- wrong with a parsed answer ---")
        for r, rr in wrong_with_answer[: args.show_errors]:
            print(r["id"], "ref=", rr["answer"], "pred=", r["answer"], "len=", len(r["text"]))
            print("Q:", rr["question"][:300])
            print("A-tail:", r["text"][-300:].replace("\n", " | "))
        print("--- wrong without parsed answer ---")
        for r, rr in wrong_without_answer[: max(1, args.show_errors // 2)]:
            print(r["id"], "ref=", rr["answer"], "len=", len(r["text"]))
            print("A-tail:", r["text"][-300:].replace("\n", " | "))


if __name__ == "__main__":
    main()
