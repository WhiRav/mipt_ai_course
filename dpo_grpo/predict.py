#!/usr/bin/env python3
"""Generate answers for a JSONL file of math problems with the base model or a LoRA adapter.

Usage:
    python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
    python predict.py --adapter adapters/dpo --input data/test_inputs.jsonl --output test_answers_dpo.jsonl
    python predict.py --adapter adapters/grpo --input data/test_inputs.jsonl --output test_answers_grpo.jsonl

Generation is greedy (do_sample=False), max 256 new tokens, and the prompt is identical for all models.
"""
import argparse
import os

from score import extract_answer
from common import MODEL_PATH, generate_answers, load_model, load_tokenizer, read_jsonl, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="none", help="'none' for base model, or path / HF Hub id of a PEFT adapter")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--dtype", default="float16", choices=["float32", "float16"])
    ap.add_argument("--model-path", default=MODEL_PATH)
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N rows")
    args = ap.parse_args()

    rows = read_jsonl(args.input)
    if args.limit:
        rows = rows[: args.limit]
    tok = load_tokenizer(args.model_path)
    model = load_model(args.model_path, adapter=args.adapter, dtype=args.dtype)
    # Fixed padded batch (16 rows x 256 prompt tokens) makes greedy outputs independent of how the
    # input file is sliced/subsampled, so reruns on a test subset reproduce the submitted files.
    answers = generate_answers(model, tok, [r["question"] for r in rows], batch_size=args.batch_size,
                               max_new_tokens=args.max_new_tokens, sampling=False,
                               fixed_batch=args.batch_size, fixed_pad_length=256)
    out = []
    for r, a in zip(rows, answers):
        text = a["text"]
        out.append({"id": r["id"], "text": text, "answer": extract_answer(text)})
    write_jsonl(args.output, out)
    print(f"Wrote {len(out)} answers to {args.output}")


if __name__ == "__main__":
    main()
