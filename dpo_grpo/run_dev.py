#!/usr/bin/env python3
"""Evaluate a model/adapter on data/dev.jsonl: writes answers jsonl and prints accuracy + mean answer tokens."""
import argparse, json, os, time
from score import extract_answer, is_correct, read_jsonl as _read_ref, score as score_fn
from common import generate_answers, load_model, load_tokenizer, read_jsonl, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="none")
    ap.add_argument("--input", default="data/dev.jsonl")
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--meta", default=None)
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16"])
    args = ap.parse_args()
    rows = read_jsonl(args.input)
    tok = load_tokenizer()
    model = load_model(adapter=args.adapter, dtype=args.dtype)
    t0 = time.time()
    gen = generate_answers(model, tok, [r["question"] for r in rows], batch_size=args.batch_size,
                           max_new_tokens=args.max_new_tokens, sampling=False)
    elapsed = time.time() - t0
    out = [{"id": r["id"], "text": a["text"], "answer": extract_answer(a["text"])} for r, a in zip(rows, gen)]
    write_jsonl(args.output, out)
    tokens = [a["tokens"] for a in gen]
    meta = {"seconds": elapsed, "mean_answer_tokens": sum(tokens) / len(tokens),
            "min_tokens": min(tokens), "max_tokens": max(tokens)}
    if "answer" in rows[0]:
        correct = sum(is_correct(a["text"], r["answer"]) for r, a in zip(rows, gen))
        meta["accuracy"] = correct / len(rows)
    print(json.dumps(meta, indent=2))
    if args.meta:
        with open(args.meta, "w") as f:
            json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
