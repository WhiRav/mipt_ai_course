#!/usr/bin/env python3
"""Ответы модели на запросы с инструментами.

Запуск:
    python predict.py --adapter <путь или id адаптера> --input data/test_inputs.jsonl --output test_answers.jsonl
    python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
"""
import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import fc_common as fc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="none", help="путь или id адаптера на HF Hub; 'none' для базовой модели")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model", default=fc.BASE_MODEL)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--fewshot", action="store_true", help="три примера в промпте (для базовых замеров)")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    args = ap.parse_args()

    rows = fc.load_jsonl(args.input)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, device_map="cuda", low_cpu_mem_usage=True
    )
    if args.adapter and args.adapter.lower() != "none":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    results = fc.generate_calls(
        model,
        tokenizer,
        rows,
        batch_size=args.batch_size,
        fewshot=args.fewshot,
        max_new_tokens=args.max_new_tokens,
        describe="predict",
    )

    out_dir = os.path.dirname(os.path.abspath(args.output))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps({"id": r["id"], "calls": r["calls"]}, ensure_ascii=False) + "\n")
    print(f"Записано {len(results)} ответов в {args.output}")


if __name__ == "__main__":
    main()
