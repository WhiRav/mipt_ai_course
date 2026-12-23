#!/usr/bin/env python3
"""Accuracy with bootstrap CIs, strict vs lenient scoring, and pairwise McNemar tests.

Usage:
    python stats_report.py --ref data/dev.jsonl \
        --answers base=dev_answers_base.jsonl dpo=dev_answers_dpo.jsonl grpo=dev_answers_grpo.jsonl

Prints a table and writes results/stats_<refbasename>.json.
"""
import argparse
import json
import math
import os
import random

from common import read_jsonl
from lenient_score import lenient_extract, lenient_correct
from lenient_score import strict_and_lenient
from score import mcnemar_p, same_number, to_number


def bootstrap_ci(values, n_boot=10000, seed=42):
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        s = sum(values[rng.randrange(n)] for _ in range(n))
        means.append(s / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot) - 1]
    return lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--answers", nargs="+", required=True, help="name=path entries")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()
    ref_rows = read_jsonl(args.ref)
    ref = {r["id"]: r for r in ref_rows}
    data = {}
    for item in args.answers:
        name, path = item.split("=", 1)
        rows = read_jsonl(path)
        pred = {r["id"]: r for r in rows}
        res = {"strict": [], "lenient": [], "with_answer": [], "extra_lenient": 0, "lenient_n": 0}
        ids = [r["id"] for r in ref_rows if r["id"] in pred]
        for i in ids:
            text = pred[i].get("text", "")
            r = ref[i]
            strict, lenient, se, le = strict_and_lenient(text, r["answer"])
            res["strict"].append(1.0 if strict else 0.0)
            res["lenient"].append(1.0 if lenient else 0.0)
            res["with_answer"].append(1.0 if extract_answer_ok(text) else 0.0)
        n = len(ids)
        acc = sum(res["strict"]) / n if n else 0.0
        lo, hi = bootstrap_ci(res["strict"], args.n_boot)
        lacc = sum(res["lenient"]) / n if n else 0.0
        llo, lhi = bootstrap_ci(res["lenient"], args.n_boot)
        wa = sum(res["with_answer"]) / n if n else 0.0
        extra = sum(1 for a, b in zip(res["strict"], res["lenient"]) if b > a)
        l2s = sum(1 for a, b in zip(res["strict"], res["lenient"]) if a > b)
        data[name] = {
            "n": n, "accuracy": acc, "ci95": [lo, hi],
            "lenient_accuracy": lacc, "lenient_ci95": [llo, lhi],
            "answer_share": wa,
            "lenient_extra_correct": extra, "strict_extra_correct": l2s,
            "correct": dict(zip(ids, [bool(x) for x in res["strict"]])),
            "lenient_correct": dict(zip(ids, [bool(x) for x in res["lenient"]])),
            "mean_chars": sum(len(pred[i].get("text", "")) for i in ids) / max(1, n),
        }
    names = list(data.keys())
    pvals = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            common = [x for x in data[a]["correct"] if x in data[b]["correct"]]
            only_a = sum(1 for x in common if data[a]["correct"][x] and not data[b]["correct"][x])
            only_b = sum(1 for x in common if data[b]["correct"][x] and not data[a]["correct"][x])
            p = mcnemar_p(only_a, only_b)
            # bootstrap CI on paired difference
            rng = random.Random(42)
            diffs = []
            for x in common:
                diffs.append(data[a]["correct"][x] - data[b]["correct"][x])
            boots = []
            nn = len(common)
            for _ in range(args.n_boot):
                boots.append(sum(diffs[rng.randrange(nn)] for _ in range(nn)) / nn)
            boots.sort()
            pvals[f"{a}_vs_{b}"] = {
                "only_a": only_a, "only_b": only_b, "mcnemar_p": p,
                "diff_ci95": [boots[int(0.025 * args.n_boot)], boots[int(0.975 * args.n_boot) - 1]],
            }
    print(f"{'name':20s} {'n':>4s} {'strict':>8s} {'CI95':>17s} {'lenient':>8s} {'format':>7s} {'mean_chars':>10s}")
    for name in names:
        d = data[name]
        print(f"{name:20s} {d['n']:4d} {d['accuracy']:8.4f} [{d['ci95'][0]:.3f},{d['ci95'][1]:.3f}] "
              f"{d['lenient_accuracy']:8.4f} {d['answer_share']:7.4f} {d['mean_chars']:10.1f}")
    print("extra strict->lenient matches:", {n: data[n]["lenient_extra_correct"] for n in names})
    for k, v in pvals.items():
        print(f"McNemar {k}: only_a={v['only_a']} only_b={v['only_b']} p={v['mcnemar_p']:.4f} "
              f"diff_CI95=[{v['diff_ci95'][0]:.4f},{v['diff_ci95'][1]:.4f}]")
    out = {"ref": args.ref, "models": data, "pairwise": pvals}
    if args.out is None:
        args.out = "results/stats_" + os.path.splitext(os.path.basename(args.ref))[0] + ".json"
    os.makedirs("results", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print("wrote", args.out)


def extract_answer_ok(text):
    from score import extract_answer
    return extract_answer(text) is not None


if __name__ == "__main__":
    main()
