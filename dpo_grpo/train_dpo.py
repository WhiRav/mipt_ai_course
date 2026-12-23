#!/usr/bin/env python3
"""Train a LoRA adapter with TRL DPOTrainer on the collected preference pairs.

Run:
    python train_dpo.py --pairs dpo_pairs.jsonl --output adapters/dpo
    python train_dpo.py --pairs dpo_pairs.jsonl --output adapters/dpo_beta_ablation --beta 0.5 --max-steps 120
"""
import argparse
import json
import os
import time

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

from common import MODEL_PATH, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="dpo_pairs.jsonl")
    ap.add_argument("--output", default="adapters/dpo")
    ap.add_argument("--model-path", default=MODEL_PATH)
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--loss-type", default="sigmoid",
                    help="TRL DPO loss_type, e.g. sigmoid, sigmoid_norm, hinge, ipo, sppo_hard, apo_zero")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--dtype", default="float16", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--init-adapter", default=None, help="continue DPO from an existing LoRA adapter")
    ap.add_argument("--no-grad-checkpointing", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-steps", type=int, default=0)
    args = ap.parse_args()

    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    tok = AutoTokenizer.from_pretrained(args.model_path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    kwargs = {"dtype": dtype}
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(args.model_path, **kwargs)
    init_adapter = args.init_adapter
    if init_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, init_adapter, is_trainable=True)

    pairs = read_jsonl(args.pairs)
    # Drop helper columns that are not part of the conversational DPO format except chat_template_kwargs.
    data = Dataset.from_list([
        {
            "prompt": p["prompt"],
            "chosen": p["chosen"],
            "rejected": p["rejected"],
            "chat_template_kwargs": p.get("chat_template_kwargs", {"enable_thinking": False}),
        }
        for p in pairs
    ])
    print(f"Loaded {len(data)} preference pairs", flush=True)

    peft_config = None
    if not init_adapter:
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules="all-linear",
        )

    train_args = DPOConfig(
        output_dir=args.output,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, args.max_steps // 10),
        weight_decay=0.01,
        fp16=(args.dtype != "bfloat16"),
        bf16=(args.dtype == "bfloat16"),
        gradient_checkpointing=not args.no_grad_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_length,
        truncation_mode="keep_end",
        beta=args.beta,
        loss_type=args.loss_type,
        logging_steps=5,
        save_strategy=("steps" if args.save_steps else "no"),
        save_steps=(args.save_steps if args.save_steps else 500),
        save_total_limit=6,
        save_only_model=True,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        remove_unused_columns=False,
    )

    trainer = DPOTrainer(
        model=model,
        args=train_args,
        train_dataset=data,
        processing_class=tok,
        peft_config=peft_config,
    )
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60
    trainer.save_model(args.output)
    tok.save_pretrained(args.output)
    stats = {
        "name": os.path.basename(args.output),
        "method": "dpo",
        "steps": args.max_steps,
        "effective_pairs_per_step": args.batch_size * args.grad_accum,
        "train_minutes": minutes,
        "beta": args.beta,
        "loss_type": args.loss_type,
        "lr": args.lr,
        "n_pairs": len(data),
        "dtype": args.dtype,
        "load_in_4bit": args.load_in_4bit,
        "log_history": trainer.state.log_history,
    }
    os.makedirs("results", exist_ok=True)
    with open(f"results/train_{os.path.basename(args.output)}.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps({k: v for k, v in stats.items() if k != "log_history"}, indent=2))
    print(f"Saved adapter to {args.output} in {minutes:.1f} min")


if __name__ == "__main__":
    main()
