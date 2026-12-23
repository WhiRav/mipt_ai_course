#!/usr/bin/env python3
"""Length-normalized reference-free preference optimization (SimPO-style) ablation.

Loss: -log sigmoid(beta * (mean_logp_chosen - mean_logp_rejected) - gamma)
where mean_logp is the sum of completion-token log-probabilities divided by the number
of completion tokens. This mirrors SimPO (arXiv:2405.14734) at LoRA scale and is used as a
loss ablation on the same preference pairs as DPO.

Run:
    python train_simpo.py --pairs dpo_pairs.jsonl --output adapters/simpo --max-steps 100
"""
import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import MODEL_PATH, read_jsonl


def build_example(tok, pair, max_length=512):
    prompt_msgs = pair["prompt"]
    chosen_msg = pair["chosen"]
    rejected_msg = pair["rejected"]
    prompt = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False)

    def encode(msgs):
        comp = "".join(m.get("content", "") for m in msgs)
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        c_ids = tok(comp, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        ids = p_ids + c_ids
        labels = [-100] * len(p_ids) + c_ids
        if len(ids) > max_length:
            ids = ids[-max_length:]
            labels = labels[-max_length:]
        return ids, labels

    return encode(chosen_msg), encode(rejected_msg)


def collate(batch, pad_id):
    # batch: list of (chosen_ids, chosen_labels, rejected_ids, rejected_labels)
    seqs, labels = [], []
    for (c_ids, c_lab), (r_ids, r_lab) in batch:
        seqs.append(c_ids)
        labels.append(c_lab)
        seqs.append(r_ids)
        labels.append(r_lab)
    maxlen = max(len(s) for s in seqs)
    input_ids = torch.full((len(seqs), maxlen), pad_id, dtype=torch.long)
    labels_t = torch.full((len(seqs), maxlen), -100, dtype=torch.long)
    attn = torch.zeros((len(seqs), maxlen), dtype=torch.long)
    for i, (s, l) in enumerate(zip(seqs, labels)):
        input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        labels_t[i, : len(l)] = torch.tensor(l, dtype=torch.long)
        attn[i, : len(s)] = 1
    return input_ids, labels_t, attn


def seq_logps(model, input_ids, labels, attn):
    # Process one sequence at a time and chunk the log_softmax over time so the
    # 248k-vocabulary logits never materialize as a full float32 [T, V] tensor.
    sums, counts = [], []
    for i in range(input_ids.size(0)):
        ids = input_ids[i:i + 1]
        lab = labels[i:i + 1]
        am = attn[i:i + 1]
        logits = model(input_ids=ids, attention_mask=am).logits[:, :-1, :]
        targets = lab[:, 1:]
        mask = targets != -100
        safe = targets.clamp(min=0)
        chunks = []
        for s in range(0, logits.size(1), 64):
            l = logits[:, s:s + 64, :].float()
            lp = F.log_softmax(l, dim=-1)
            t = safe[:, s:s + 64]
            v = lp.gather(-1, t.unsqueeze(-1)).squeeze(-1) * mask[:, s:s + 64]
            chunks.append(v)
        tok_lp = torch.cat(chunks, dim=1)
        sums.append(tok_lp.sum(dim=1))
        counts.append(mask.sum(dim=1).clamp(min=1))
    return torch.cat(sums), torch.cat(counts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="dpo_pairs.jsonl")
    ap.add_argument("--output", default="adapters/simpo")
    ap.add_argument("--model-path", default=MODEL_PATH)
    ap.add_argument("--max-steps", type=int, default=100)
    ap.add_argument("--batch-pairs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--dtype", default="float16", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=10)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    tok = AutoTokenizer.from_pretrained(args.model_path, padding_side="right")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=dtype)
    model.config.use_cache = False
    peft_config = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05,
        bias="none", task_type="CAUSAL_LM", target_modules="all-linear",
    )
    model = get_peft_model(model, peft_config)
    model.to("cuda")
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable params: {sum(p.numel() for p in trainable)} dtype={trainable[0].dtype}", flush=True)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    total_steps = args.max_steps
    warmup = max(1, total_steps // 10)

    def lr_lambda(step):
        if step < warmup:
            return step / max(1, warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    pairs = read_jsonl(args.pairs)
    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    examples = [build_example(tok, p, args.max_length) for p in pairs]
    print(f"Loaded {len(examples)} pairs", flush=True)
    use_amp = args.dtype == "float16"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    step = 0
    idx = 0
    losses = []
    t0 = time.time()
    while step < args.max_steps:
        opt.zero_grad(set_to_none=True)
        micro_losses = []
        for _ in range(args.grad_accum):
            batch = []
            for _ in range(args.batch_pairs):
                if idx >= len(examples):
                    rng.shuffle(examples)
                    idx = 0
                batch.append(examples[idx])
                idx += 1
            input_ids, labels, attn = collate(batch, tok.pad_token_id)
            input_ids, labels, attn = input_ids.cuda(), labels.cuda(), attn.cuda()
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                sums, counts = seq_logps(model, input_ids, labels, attn)
                chosen_sums, rejected_sums = sums[0::2], sums[1::2]
                chosen_cnt, rejected_cnt = counts[0::2], counts[1::2]
                avg_chosen = chosen_sums / chosen_cnt
                avg_rejected = rejected_sums / rejected_cnt
                logits = args.beta * (avg_chosen - avg_rejected) - args.gamma
                loss = -F.logsigmoid(logits).mean()
                loss_scaled = loss / args.grad_accum
            if use_amp:
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()
            micro_losses.append(loss.item())
        if use_amp:
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()
        sched.step()
        step += 1
        losses.append(sum(micro_losses) / len(micro_losses))
        if step % args.log_every == 0 or step == 1 or step == args.max_steps:
            print(f"step {step}/{args.max_steps} loss {losses[-1]:.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"elapsed {time.time()-t0:.1f}s", flush=True)
    minutes = (time.time() - t0) / 60
    os.makedirs(args.output, exist_ok=True)
    model.save_pretrained(args.output)
    tok.save_pretrained(args.output)
    # Ensure adapter_config points at the base HF id, consistent with the other adapters
    cfg_path = os.path.join(args.output, "adapter_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
        cfg["base_model_name_or_path"] = "Qwen/Qwen3.5-0.8B"
        with open(cfg_path, "w") as f:
            json.dump(cfg, f, indent=2)
    stats = {
        "name": os.path.basename(args.output),
        "method": "simpo",
        "steps": args.max_steps,
        "effective_pairs_per_step": args.batch_pairs * args.grad_accum,
        "n_pairs": len(examples),
        "beta": args.beta,
        "gamma": args.gamma,
        "lr": args.lr,
        "train_minutes": minutes,
        "losses": losses,
    }
    with open(f"results/train_{os.path.basename(args.output)}.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps({k: v for k, v in stats.items() if k != "losses"}, indent=2))


if __name__ == "__main__":
    main()
