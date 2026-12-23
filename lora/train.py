#!/usr/bin/env python3
"""Обучение LoRA / QLoRA / DoRA адаптера для вызова инструментов.

Пример:
    python train.py --out adapters/lora_r16_all --rank 16 --alpha 32 --target all \
        --epochs 1 --batch-size 4 --grad-accum 4 --lr 2e-4
    python train.py --out adapters/qlora_r16_all --rank 16 --alpha 32 --target all --quant 4bit
    python train.py --out adapters/dora_r16_all --rank 16 --alpha 32 --target all --dora
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

import fc_common as fc

ATTN_TARGETS = ["in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj"]
ALL_TARGETS = ATTN_TARGETS + ["gate_proj", "up_proj", "down_proj"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_dataset(rows, neg_ratio, seed, max_train=None, neg_exact=False, neg_nonempty=False):
    """Добавляет синтетические примеры без подходящего инструмента."""
    rng = random.Random(seed)
    data = []
    for r in rows:
        data.append({"id": r["id"], "query": r["query"], "tools": r["tools"], "answers": r["answers"]})
    if max_train:
        # берём детерминированную подвыборку, сохраняя разнообразие
        data = data[:max_train]
    if neg_ratio > 0:
        negatives = []
        if neg_exact:
            target = int(round(len(data) * neg_ratio / (1.0 - neg_ratio)))
            order = list(range(len(data)))
            rng_order = random.Random(seed + 1)
            rng_order.shuffle(order)
            for i in order:
                r = data[i]
                used = {a["name"] for a in r["answers"]}
                remaining = [t for t in r["tools"] if t["name"] not in used]
                if neg_nonempty and not remaining:
                    continue
                negatives.append(
                    {
                        "id": r["id"] + "_neg",
                        "query": r["query"],
                        "tools": remaining,
                        "answers": [],
                    }
                )
                if len(negatives) >= target:
                    break
        else:
            for r in data:
                if rng.random() < neg_ratio:
                    used = {a["name"] for a in r["answers"]}
                    remaining = [t for t in r["tools"] if t["name"] not in used]
                    if neg_nonempty and not remaining:
                        continue
                    negatives.append(
                        {
                            "id": r["id"] + "_neg",
                            "query": r["query"],
                            "tools": remaining,
                            "answers": [],
                        }
                    )
        data = data + negatives
    rng.shuffle(data)
    return data


def tokenize_dataset(rows, tokenizer, max_length):
    """Возвращает список пар (prompt_ids, full_ids); целевые токены — суффикс full_ids."""
    out = []
    skipped = 0
    for r in rows:
        tmp = dict(r)
        tmp["answers"] = r["answers"]
        # промпт с generation prompt
        prompt_text = fc.build_prompt(tokenizer, r["query"], r["tools"])
        # полный диалог с ответом ассистента (тот же шаблон, с <think></think>)
        messages = [
            {"role": "system", "content": fc.SYSTEM_PROMPT},
            {"role": "user", "content": fc.user_content(r["query"], r["tools"])},
            {"role": "assistant", "content": fc.format_target(r["answers"])},
        ]
        full_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
        )
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        full_ids = tokenizer.encode(full_text, add_special_tokens=False)
        if full_ids[: len(prompt_ids)] != prompt_ids:
            # шаблон может отличаться пробелами/переводом строки в конце; ищем суффикс по ответу
            target_ids = tokenizer.encode(
                fc.format_target(r["answers"]) + tokenizer.eos_token, add_special_tokens=False
            )
            full_ids = prompt_ids + target_ids
        if len(full_ids) > max_length:
            skipped += 1
            continue
        out.append((prompt_ids, full_ids))
    if skipped:
        print(f"Пропущено слишком длинных примеров: {skipped}")
    return out


def make_collate(pad_id):
    def collate(examples):
        maxlen = max(len(full) for _, full in examples)
        batch_size = len(examples)
        input_ids = torch.full((batch_size, maxlen), pad_id, dtype=torch.long)
        labels = torch.full((batch_size, maxlen), -100, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, maxlen), dtype=torch.long)
        for i, (prompt_ids, full_ids) in enumerate(examples):
            n = len(full_ids)
            input_ids[i, :n] = torch.tensor(full_ids, dtype=torch.long)
            attention_mask[i, :n] = 1
            lp = len(prompt_ids)
            labels[i, lp:n] = torch.tensor(full_ids[lp:], dtype=torch.long)
        return input_ids, labels, attention_mask

    return collate


def build_model(args):
    quant = None
    if args.quant == "4bit":
        from transformers import BitsAndBytesConfig

        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model, quantization_config=quant, dtype=torch.float16, device_map="cuda"
        )
    else:
        dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}.get(args.model_dtype, torch.float16)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=dtype, device_map="cuda", low_cpu_mem_usage=True
        )
    model.config.use_cache = False

    from peft import LoraConfig, get_peft_model

    targets = ATTN_TARGETS if args.target == "attn" else ALL_TARGETS
    if args.dora:
        # В базовой модели есть 14 строк весов in_proj_qkv с субнормальными значениями
        # (~1e-37): в fp32 их норма равна 0, и DoRA делит на ноль. Заменяем такие строки
        # на вектор того же направления с нормой 1e-3 (эффект на выход модели ничтожен).
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.ndim == 2 and name.split(".")[-2] in targets:
                    norms = torch.linalg.vector_norm(p, dim=1)
                    zero = norms == 0
                    if zero.any():
                        rows = p[zero].double()
                        rows = rows / torch.linalg.vector_norm(rows, dim=1, keepdim=True) * 1e-3
                        p[zero] = rows.to(p.dtype)
        print("DoRA: исправлены строки с нулевой нормой")
    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.lora_dropout,
        target_modules=targets,
        bias="none",
        task_type="CAUSAL_LM",
        use_dora=args.dora,
    )
    model = get_peft_model(model, lora_config)
    # обучаемые параметры держим в fp32 для стабильности и совместимости с T4 (fp16 autocast)
    for name, param in model.named_parameters():
        if param.requires_grad:
            param.data = param.data.float()
    if getattr(args, "grad_checkpoint", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=fc.BASE_MODEL)
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32)
    ap.add_argument("--target", choices=["attn", "all"], default="all")
    ap.add_argument("--quant", choices=["none", "4bit"], default="none")
    ap.add_argument("--model-dtype", choices=["fp16", "bf16", "fp32"], default="fp16")
    ap.add_argument("--no-grad-checkpoint", dest="grad_checkpoint", action="store_false")
    ap.add_argument("--dora", action="store_true")
    ap.add_argument("--lora-dropout", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--neg-ratio", type=float, default=0.25)
    ap.add_argument("--neg-exact", action="store_true", help="ровно neg_ratio негативов (доля от итогового набора)")
    ap.add_argument("--neg-nonempty", action="store_true", help="в негативах оставлять хотя бы один инструмент")
    ap.add_argument("--save-each-epoch", action="store_true")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--max-length", type=int, default=1536)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--metrics-out", default=None)
    ap.add_argument("--log-every", type=int, default=20)
    args = ap.parse_args()

    set_seed(args.seed)
    rows = fc.load_jsonl(args.train)
    data = make_dataset(
        rows,
        args.neg_ratio,
        args.seed,
        args.max_train,
        neg_exact=args.neg_exact,
        neg_nonempty=args.neg_nonempty,
    )
    print(f"Примеров для обучения: {len(data)} (из них без вызова: {sum(not r['answers'] for r in data)})")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenized = tokenize_dataset(data, tokenizer, args.max_length)
    print(f"Токенизировано: {len(tokenized)}")

    model = build_model(args)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Обучаемых параметров: {trainable:,} (всего {total:,})")

    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    collate = make_collate(tokenizer.pad_token_id)
    # сортировка по длине уменьшает паддинг; микробатчи перемешиваются
    order = sorted(range(len(tokenized)), key=lambda i: len(tokenized[i][1]))
    micro_batches = [
        [tokenized[j] for j in order[i : i + args.batch_size]]
        for i in range(0, len(order), args.batch_size)
    ]
    steps_per_epoch = math.ceil(len(micro_batches) / args.grad_accum)
    total_steps = max(1, math.ceil(steps_per_epoch * args.epochs))
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(args.warmup_ratio * total_steps), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, growth_interval=200)

    model.train()
    # Доступ к backbone и lm_head через PEFT-обёртку. Логиты считаем только на целевых
    # токенах (метка != -100) — это сильно экономит память при большом словаре.
    backbone = model.base_model.model.model
    lm_head = model.base_model.model.lm_head
    loss_sum = 0.0
    n_steps = 0

    def compute_loss(input_ids, attention_mask, labels):
        with torch.amp.autocast("cuda", dtype=torch.float16):
            hidden = backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            hidden = hidden[:, :-1].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            mask = shift_labels != -100
            selected = hidden[mask]
            logits = lm_head(selected).float()
            loss = torch.nn.functional.cross_entropy(logits, shift_labels[mask])
        return loss

    def optimizer_step():
        nonlocal n_steps, loss_sum
        scale_before = scaler.get_scale()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale_before:  # шаг не был пропущен из-за overflow
            scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        n_steps += 1
        if n_steps % args.log_every == 0 or n_steps >= total_steps:
            elapsed = time.time() - t0
            avg = loss_sum / args.log_every if n_steps % args.log_every == 0 else None
            print(
                f"step {n_steps}/{total_steps} loss {avg} elapsed {elapsed:.0f}s "
                f"mem {torch.cuda.max_memory_allocated()/2**30:.2f}GB",
                flush=True,
            )
            loss_sum = 0.0

    for epoch in range(args.epochs):
        batch_order = list(range(len(micro_batches)))
        random.shuffle(batch_order)
        optimizer.zero_grad(set_to_none=True)
        accum_count = 0
        for bi in batch_order:
            examples = micro_batches[bi]
            input_ids, labels, attention_mask = collate(examples)
            input_ids = input_ids.cuda()
            labels = labels.cuda()
            attention_mask = attention_mask.cuda()
            loss = compute_loss(input_ids, attention_mask, labels)
            scaler.scale(loss / args.grad_accum).backward()
            loss_sum += float(loss.detach())
            accum_count += 1
            if accum_count >= args.grad_accum:
                optimizer_step()
                accum_count = 0
            if n_steps >= total_steps:
                break
        if accum_count > 0 and n_steps < total_steps:
            optimizer_step()
        if args.save_each_epoch:
            ep_dir = os.path.join(args.out, f"epoch{epoch + 1}")
            model.save_pretrained(ep_dir)
            print(f"Сохранён адаптер после эпохи {epoch + 1}: {ep_dir}", flush=True)
        if n_steps >= total_steps:
            break

    train_seconds = time.time() - t0
    peak_alloc = torch.cuda.max_memory_allocated() / 2**30
    peak_reserved = torch.cuda.max_memory_reserved() / 2**30
    metrics = {
        "name": os.path.basename(os.path.normpath(args.out)),
        "rank": args.rank,
        "alpha": args.alpha,
        "target": args.target,
        "quant": args.quant,
        "dora": bool(args.dora),
        "epochs": args.epochs,
        "max_train": args.max_train,
        "neg_ratio": args.neg_ratio,
        "neg_exact": bool(args.neg_exact),
        "neg_nonempty": bool(args.neg_nonempty),
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "trainable_params": trainable,
        "steps": n_steps,
        "train_examples": len(tokenized),
        "train_minutes": round(train_seconds / 60, 2),
        "peak_memory_gb": round(peak_alloc, 2),
        "peak_memory_reserved_gb": round(peak_reserved, 2),
    }
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out)
    metrics_path = args.metrics_out or os.path.join(args.out, "metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
