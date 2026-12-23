#!/usr/bin/env python3
"""Build step-level DPO pairs (Step-DPO / SCDPO style) from existing chosen solutions.

For each unique correct solution in dpo_pairs.jsonl we take a correct prefix up to a chosen
arithmetic step, keep the original continuation as `chosen`, and build a `rejected` continuation
where the result of that step and the final '####' answer are corrupted. The prefix is identical
in both completions, so the preference signal is localized to the first corrupted step.
No extra generation budget is used.

Run: python build_step_pairs.py
"""
import argparse
import re

from common import INSTRUCTION, read_jsonl, write_jsonl

RESULT_RE = re.compile(r"(?:=|\\boxed\{)\s*\$?\s*(-?\d[\d,]*(?:\.\d+)?)")
FINAL_RE = re.compile(r"####\s*(-?\s*\$?\s*-?\s*\d[\d,]*(?:\.\d+)?|\.\d+)")


def corrupt_line(line):
    matches = list(RESULT_RE.finditer(line))
    if not matches:
        return None
    m = matches[-1]
    raw = m.group(1)
    clean = raw.replace(",", "")
    try:
        val = float(clean)
    except ValueError:
        return None
    new_val = val + 1.0 if val >= 0 else val - 1.0
    if abs(new_val - val) < 1e-9:
        new_val = val + 2.0
    if abs(new_val - round(new_val)) < 1e-9:
        new_str = str(int(round(new_val)))
    else:
        new_str = str(new_val)
    return line[: m.start(1)] + new_str + line[m.end(1):]


def wrong_final(text, answer):
    try:
        val = float(str(answer).replace(",", ""))
    except ValueError:
        return text
    new_val = val + 1.0 if val >= 0 else val - 1.0
    if abs(new_val - round(new_val)) < 1e-9:
        new_str = str(int(round(new_val)))
    else:
        new_str = str(new_val)
    m = FINAL_RE.search(text)
    if not m:
        return text
    return text[: m.start()] + "#### " + new_str + text[m.end():]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="dpo_pairs.jsonl")
    ap.add_argument("--output", default="dpo_pairs_step.jsonl")
    ap.add_argument("--max-per-chosen", type=int, default=2)
    args = ap.parse_args()
    pairs = read_jsonl(args.pairs)
    seen = set()
    step_pairs = []
    stats = {"chosen_unique": 0, "no_candidate": 0, "built": 0}
    for p in pairs:
        ctext = p["chosen"][0]["content"]
        key = (p["id"], ctext)
        if key in seen:
            continue
        seen.add(key)
        stats["chosen_unique"] += 1
        lines = ctext.split("\n")
        final_idx = None
        for i, line in enumerate(lines):
            if "####" in line:
                final_idx = i
                break
        if final_idx is None or final_idx < 2:
            stats["no_candidate"] += 1
            continue
        candidates = []
        for i in range(1, final_idx):
            if corrupt_line(lines[i]) is not None:
                candidates.append(i)
        if not candidates:
            stats["no_candidate"] += 1
            continue
        picks = [candidates[-1]]
        if args.max_per_chosen > 1 and len(candidates) > 1:
            mid = candidates[len(candidates) // 2]
            if mid not in picks:
                picks.append(mid)
        for k in picks[: args.max_per_chosen]:
            prefix = "\n".join(lines[:k])
            chosen_cont = "\n".join(lines[k:])
            bad_lines = list(lines)
            bad_lines[k] = corrupt_line(lines[k])
            rejected_cont = "\n".join(bad_lines[k:])
            rejected_cont = wrong_final(rejected_cont, p["answer"])
            if rejected_cont == chosen_cont:
                continue
            prompt_content = (
                INSTRUCTION + "\n\nProblem: " + p["question"].strip()
                + "\n\nCorrect beginning of the solution:\n" + prefix
                + "\n\nContinue the solution from here."
            )
            step_pairs.append({
                "id": f"{p['id']}_step{k}",
                "question": p["question"],
                "answer": p["answer"],
                "prompt": [{"role": "user", "content": prompt_content}],
                "chosen": [{"role": "assistant", "content": chosen_cont}],
                "rejected": [{"role": "assistant", "content": rejected_cont}],
                "chat_template_kwargs": {"enable_thinking": False},
                "step_index": k,
            })
    stats["built"] = len(step_pairs)
    write_jsonl(args.output, step_pairs)
    print(stats)


if __name__ == "__main__":
    main()
