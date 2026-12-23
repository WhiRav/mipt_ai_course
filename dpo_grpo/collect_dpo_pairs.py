#!/usr/bin/env python3
"""Collect DPO preference pairs from the base model on train tasks.

For each of 500 train tasks we sample k=4 solutions with the base model (sampling, T=1.0, top_p=0.95,
max 256 new tokens), check them with score.is_correct and build (chosen=correct, rejected=incorrect) pairs.

Outputs:
    dpo_generations.jsonl  -- every sampled solution and correctness label
    dpo_pairs.jsonl        -- conversational preference dataset for DPOTrainer

Run: python collect_dpo_pairs.py
"""
import argparse
import json
import os
import random
import time

import torch
from score import is_correct
from common import build_messages, build_prompt, load_model, load_tokenizer, read_jsonl, write_jsonl


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--n-tasks", type=int, default=500)
    ap.add_argument("--start", type=int, default=0, help="skip the first N shuffled tasks (for task slices)")
    ap.add_argument("--adapter", default="none", help="base policy adapter ('none' or path) used for sampling")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--task-seed", type=int, default=None, help="seed for task selection (defaults to --seed)")
    ap.add_argument("--batch-tasks", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--out-generations", default="dpo_generations.jsonl")
    ap.add_argument("--out-pairs", default="dpo_pairs.jsonl")
    ap.add_argument("--results", default="results/dpo_collection.json")
    ap.add_argument("--dtype", default="float16")
    args = ap.parse_args()

    rows = read_jsonl(args.train)
    rng = random.Random(args.task_seed if args.task_seed is not None else args.seed)
    rng.shuffle(rows)
    rows = rows[args.start : args.start + args.n_tasks]

    # resume support
    done_ids = set()
    gens = []
    if os.path.exists(args.out_generations):
        gens = read_jsonl(args.out_generations)
        done_ids = {g["id"] for g in gens}
        print(f"resuming: {len(done_ids)} tasks already generated", flush=True)
    todo = [r for r in rows if r["id"] not in done_ids]

    tok = load_tokenizer()
    tok.padding_side = "left"
    model = load_model(adapter=args.adapter, dtype=args.dtype)
    device = next(model.parameters()).device
    torch.manual_seed(args.seed)

    t0 = time.time()
    total_samples = len(done_ids) * args.k
    # Groups of tasks: repeat each prompt k times, generate all at once.
    for start in range(0, len(todo), args.batch_tasks):
        batch_rows = todo[start:start + args.batch_tasks]
        prompts = []
        for r in batch_rows:
            p = build_prompt(tok, r["question"])
            prompts.extend([p] * args.k)
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            out = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
            )
        gen_ids = out[:, enc["input_ids"].shape[1]:]
        for ti, r in enumerate(batch_rows):
            samples = []
            for si in range(args.k):
                ids = gen_ids[ti * args.k + si].tolist()
                n = len(ids)
                for j, t in enumerate(ids):
                    if t == tok.eos_token_id:
                        n = j
                        break
                text = tok.decode(ids[:n], skip_special_tokens=True).strip()
                samples.append({"text": text, "correct": is_correct(text, r["answer"]), "tokens": n})
            gens.append({"id": r["id"], "question": r["question"], "answer": r["answer"], "samples": samples})
            total_samples += args.k
        if (start // args.batch_tasks + 1) % 10 == 0 or start + args.batch_tasks >= len(todo):
            elapsed = time.time() - t0
            write_jsonl(args.out_generations, gens)
            npairs = sum(sum(s["correct"] for s in g["samples"]) > 0 and any(not s["correct"] for s in g["samples"]) for g in gens)
            print(f"tasks {len(gens)}/{len(rows)} samples {total_samples} in {elapsed:.1f}s "
                  f"({total_samples / max(elapsed, 1e-6):.1f}/s) mixed_tasks={npairs}", flush=True)

    write_jsonl(args.out_generations, gens)

    # Build preference pairs: every (correct, incorrect) combination, capped at 4 per task.
    pairs = []
    for g in gens:
        good = [s["text"] for s in g["samples"] if s["correct"]]
        bad = [s["text"] for s in g["samples"] if not s["correct"]]
        if not good or not bad:
            continue
        # deterministic selection to cap pairs
        combos = [(c, w) for c in good for w in bad]
        for c, w in combos[:4]:
            pairs.append({
                "id": g["id"],
                "question": g["question"],
                "answer": g["answer"],
                "prompt": build_messages(g["question"]),
                "chosen": [{"role": "assistant", "content": c}],
                "rejected": [{"role": "assistant", "content": w}],
                "chat_template_kwargs": {"enable_thinking": False},
            })
    write_jsonl(args.out_pairs, pairs)
    n_correct = sum(sum(s["correct"] for s in g["samples"]) for g in gens)
    n_all_good = sum(all(s["correct"] for s in g["samples"]) for g in gens)
    n_all_bad = sum(not any(s["correct"] for s in g["samples"]) for g in gens)
    stats = {
        "n_tasks": len(gens), "k": args.k, "n_solutions": sum(len(g["samples"]) for g in gens),
        "per_sample_accuracy": n_correct / max(1, sum(len(g["samples"]) for g in gens)),
        "tasks_all_correct": n_all_good, "tasks_all_wrong": n_all_bad,
        "tasks_mixed": len(gens) - n_all_good - n_all_bad, "n_pairs": len(pairs),
        "generation_seconds": time.time() - t0,
        "adapter": args.adapter,
        "start": args.start,
    }
    os.makedirs(os.path.dirname(args.results) or ".", exist_ok=True)
    with open(args.results, "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
