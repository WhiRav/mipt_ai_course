#!/usr/bin/env python3
"""Train a LoRA adapter with TRL GRPOTrainer on train math problems.

Reward: 1.0 if the number after '####' matches the reference answer, else 0.0,
plus a small format reward (0.1) when the completion contains a parsable '#### <number>'.
Optional improvements (all off by default, so the original command still reproduces the baseline):
  --task-select mixed   train only on tasks whose base pass-rate (from dpo_generations.jsonl) is 1..k-1
  --scale-rewards none  Dr. GRPO style: subtract group mean without dividing by group std
  --loss-type dapo|dr_grpo|grpo
  --epsilon-high 0.28   DAPO clip-higher upper clipping bound
  --mask-truncated-completions  mask completions that hit max_completion_length (no EOS)
  --length-penalty L    subtract L * n_tokens from the reward of CORRECT completions only
  --format-min-prefix N / --format-require-digit  only pay the format reward if reasoning precedes '####'

Budget: 250 optimizer steps x (2 prompts x 4 generations) = 2000 generated solutions,
the same number of generations as the DPO pair collection.

Run:
    python train_grpo.py --output adapters/grpo
    python train_grpo.py --output adapters/grpo_dapo --task-select mixed --num-generations 8 \
        --per-device-batch 8 --scale-rewards none --epsilon-high 0.28 \
        --mask-truncated-completions --length-penalty 0.0005 \
        --format-min-prefix 20 --format-require-digit
"""
import argparse
import json
import os
import random
import re
import time

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from common import INSTRUCTION, MODEL_PATH, read_jsonl
from score import extract_answer, is_correct


class TimedGRPOTrainer(GRPOTrainer):
    """GRPOTrainer that accumulates pure rollout generation time.

    In TRL, rollouts are generated inside trainer.train() (via
    _generate_and_score_completions -> _generate), so timing trainer.train()
    alone mixes generation and training. Wrapping _generate lets us report
    generation_minutes and the remaining train_minutes separately.
    """

    def __init__(self, *args, **kwargs):
        self.generation_seconds = 0.0
        super().__init__(*args, **kwargs)

    def _generate(self, prompts):
        is_training = self.model.training
        if is_training and torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        try:
            return super()._generate(prompts)
        finally:
            if is_training:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                self.generation_seconds += time.perf_counter() - t0


def _text(c):
    if isinstance(c, str):
        return c
    if isinstance(c, dict):
        return c.get("content", "")
    if isinstance(c, (list, tuple)):
        return "".join(_text(x) for x in c)
    return str(c)


def mixed_task_ids(passrate_path):
    """Ids of tasks with 0 < correct < k in the collected base generations."""
    rows = read_jsonl(passrate_path)
    ids = set()
    for g in rows:
        c = sum(bool(s.get("correct")) for s in g.get("samples", []))
        if 0 < c < len(g.get("samples", [])):
            ids.add(g["id"])
    return ids


def make_rewards(args, tok):
    def _n_tokens(text):
        try:
            return len(tok(text, add_special_tokens=False)["input_ids"])
        except Exception:
            return max(1, len(text.split()))

    def reward_accuracy(completions, answer=None, **kwargs):
        texts = [_text(c) for c in completions]
        out = []
        for t, ref in zip(texts, answer):
            if is_correct(t, ref):
                pen = args.length_penalty * _n_tokens(t) if args.length_penalty else 0.0
                out.append(max(0.0, 1.0 - pen))
            else:
                out.append(0.0)
        return out

    def reward_format(completions, **kwargs):
        out = []
        for c in completions:
            t = _text(c)
            ok = extract_answer(t) is not None
            if ok and (args.format_min_prefix or args.format_require_digit):
                m = re.search(r"####", t)
                prefix = t[: m.start()] if m else ""
                if args.format_min_prefix and len(prefix.strip()) < args.format_min_prefix:
                    ok = False
                if args.format_require_digit and not re.search(r"\d", prefix):
                    ok = False
            out.append(args.format_reward if ok else 0.0)
        return out

    return reward_accuracy, reward_format


def build_dataset(train_path, n_tasks, seed, task_select="all", passrate_path="dpo_generations.jsonl"):
    rows = read_jsonl(train_path)
    rng = random.Random(seed)  # task-selection seed: must stay 42 to share the 500-task pool
    rng.shuffle(rows)
    rows = rows[:n_tasks]
    if task_select == "mixed":
        keep = mixed_task_ids(passrate_path)
        before = len(rows)
        rows = [r for r in rows if r["id"] in keep]
        print(f"task-select mixed: kept {len(rows)} of {before} selected tasks", flush=True)
    data = []
    for r in rows:
        data.append({
            "prompt": [{"role": "user", "content": INSTRUCTION + "\n\nProblem: " + r["question"].strip()}],
            "answer": r["answer"],
            "id": r["id"],
        })
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--n-tasks", type=int, default=500)
    ap.add_argument("--task-seed", type=int, default=None, help="task selection seed (defaults to --seed)")
    ap.add_argument("--task-select", default="all", choices=["all", "mixed"])
    ap.add_argument("--passrate-file", default="dpo_generations.jsonl")
    ap.add_argument("--output", default="adapters/grpo")
    ap.add_argument("--model-path", default=MODEL_PATH)
    ap.add_argument("--max-steps", type=int, default=250)
    ap.add_argument("--num-generations", type=int, default=4)
    ap.add_argument("--per-device-batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--max-completion-length", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--format-reward", type=float, default=0.1)
    ap.add_argument("--format-min-prefix", type=int, default=0)
    ap.add_argument("--format-require-digit", action="store_true")
    ap.add_argument("--length-penalty", type=float, default=0.0,
                    help="penalty per generated token, applied to correct completions only")
    ap.add_argument("--scale-rewards", default="group", choices=["group", "none", "batch"])
    ap.add_argument("--loss-type", default="dapo")
    ap.add_argument("--epsilon-high", type=float, default=None)
    ap.add_argument("--mask-truncated-completions", action="store_true")
    ap.add_argument("--reward-type", default="accuracy", choices=["accuracy", "format_only", "random"],
                    help="accuracy: normal reward; format_only: only format bonus; random: random reward (ablation)")
    ap.add_argument("--dtype", default="float16", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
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

    task_seed = args.task_seed if args.task_seed is not None else args.seed
    data = Dataset.from_list(build_dataset(
        args.train, args.n_tasks, task_seed, args.task_select, args.passrate_file
    ))
    print(f"Loaded {len(data)} prompts (each sampled {args.num_generations} times)", flush=True)

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )

    reward_accuracy, reward_format = make_rewards(args, tok)
    if args.reward_type == "format_only":
        def reward_accuracy(completions, answer=None, **kwargs):
            return [0.0 for _ in completions]
    elif args.reward_type == "random":
        def reward_accuracy(completions, answer=None, **kwargs):
            return [float(torch.randint(0, 2, ()).item()) for _ in completions]

    train_args = GRPOConfig(
        output_dir=args.output,
        per_device_train_batch_size=args.per_device_batch,
        num_generations=args.num_generations,
        steps_per_generation=1,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.max_steps,
        num_train_epochs=1,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, args.max_steps // 10),
        max_grad_norm=1.0,
        beta=args.beta,
        loss_type=args.loss_type,
        scale_rewards=args.scale_rewards,
        epsilon_high=args.epsilon_high,
        mask_truncated_completions=args.mask_truncated_completions,
        temperature=args.temperature,
        top_p=args.top_p,
        max_completion_length=args.max_completion_length,
        fp16=(args.dtype != "bfloat16"),
        bf16=(args.dtype == "bfloat16"),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        use_cache=False,
        chat_template_kwargs={"enable_thinking": False},
        logging_steps=5,
        logging_first_step=True,
        save_strategy="no",
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        shuffle_dataset=True,
        remove_unused_columns=False,
    )

    trainer = TimedGRPOTrainer(
        model=model,
        reward_funcs=[reward_accuracy, reward_format],
        args=train_args,
        train_dataset=data,
        processing_class=tok,
        peft_config=peft_config,
    )
    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60
    generation_minutes = trainer.generation_seconds / 60.0
    train_minutes = max(0.0, minutes - generation_minutes)
    trainer.save_model(args.output)
    tok.save_pretrained(args.output)
    stats = {
        "name": os.path.basename(args.output),
        "method": "grpo",
        "steps": args.max_steps,
        "num_generations": args.num_generations,
        "prompts_per_step": args.per_device_batch // args.num_generations,
        "generations_total": args.max_steps * args.per_device_batch * args.grad_accum,
        "generation_minutes": generation_minutes,
        "train_minutes": train_minutes,
        "total_minutes": minutes,
        "beta": args.beta,
        "lr": args.lr,
        "format_reward": args.format_reward,
        "format_min_prefix": args.format_min_prefix,
        "format_require_digit": args.format_require_digit,
        "length_penalty": args.length_penalty,
        "scale_rewards": args.scale_rewards,
        "loss_type": args.loss_type,
        "epsilon_high": args.epsilon_high,
        "mask_truncated_completions": args.mask_truncated_completions,
        "task_select": args.task_select,
        "reward_type": args.reward_type,
        "n_tasks": len(data),
        "dtype": args.dtype,
        "load_in_4bit": args.load_in_4bit,
        "seed": args.seed,
        "task_seed": task_seed,
        "log_history": trainer.state.log_history,
    }
    os.makedirs("results", exist_ok=True)
    with open(f"results/train_{os.path.basename(args.output)}.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps({k: v for k, v in stats.items() if k != "log_history"}, indent=2))
    print(f"Saved adapter to {args.output} in {minutes:.1f} min")


if __name__ == "__main__":
    main()
