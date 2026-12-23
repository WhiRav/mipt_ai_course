"""Shared helpers for the DPO / GRPO homework: model loading, prompt, greedy generation."""
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_local_model = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "Qwen3.5-0.8B")
MODEL_PATH = os.environ.get("MODEL_PATH", _local_model if os.path.isdir(_local_model) else "Qwen/Qwen3.5-0.8B")

INSTRUCTION = (
    "Solve the math problem step by step, keeping the solution brief. "
    "End with a line '#### <number>' where <number> is the final numerical answer."
)


def build_messages(question):
    return [{"role": "user", "content": INSTRUCTION + "\n\nProblem: " + question.strip()}]


def build_prompt(tokenizer, question):
    return tokenizer.apply_chat_template(
        build_messages(question), tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def load_tokenizer(model_path=MODEL_PATH):
    tok = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(model_path=MODEL_PATH, adapter=None, dtype="float32"):
    torch_dtype = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch_dtype)
    if adapter and adapter.lower() != "none":
        if os.path.isdir(adapter):
            adapter = os.path.abspath(adapter)
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    if torch.cuda.is_available():
        model = model.to("cuda")
    return model


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


@torch.no_grad()
def generate_answers(model, tok, questions, batch_size=8, max_new_tokens=256, sampling=False, temperature=1.0, top_p=0.95, top_k=None, gen_seed=None, progress_every=50, fixed_batch=None, fixed_pad_length=None):
    """Generate answers for a list of questions.

    Returns list of dicts: {"text": str, "tokens": int}.
    Greedy by default (do_sample=False) so results are reproducible.
    """
    prompts = [build_prompt(tok, q) for q in questions]
    device = next(model.parameters()).device
    results = [None] * len(questions)
    if gen_seed is not None:
        torch.manual_seed(gen_seed)
    t0 = time.time()
    old_padding_side = tok.padding_side
    tok.padding_side = "left"
    step_size = fixed_batch if fixed_batch else batch_size
    for start in range(0, len(prompts), step_size):
        n_real = min(step_size, len(prompts) - start)
        batch = prompts[start:start + n_real]
        if fixed_batch:
            # Pad to a fixed number of rows so GPU kernels see the same batch shape for any input subset.
            while len(batch) < fixed_batch:
                batch.append(prompts[start] if prompts[start] else batch[0])
            enc = tok(batch, return_tensors="pt", padding="max_length", max_length=fixed_pad_length, truncation=True).to(device)
        else:
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(device)
        if sampling:
            kwargs = dict(do_sample=True, temperature=temperature, top_p=top_p)
            if top_k is not None:
                kwargs["top_k"] = top_k
        else:
            kwargs = dict(do_sample=False)
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
            **kwargs,
        )
        gen = out[:, enc["input_ids"].shape[1]:]
        for i, row in enumerate(gen):
            j = start + i
            if j < len(questions) and i < n_real:
                ids = row.tolist()
                # length up to first EOS (exclusive)
                n = len(ids)
                for k, t in enumerate(ids):
                    if t in (tok.eos_token_id, tok.pad_token_id if tok.pad_token_id != tok.eos_token_id else -1):
                        n = k
                        break
                results[j] = {
                    "text": tok.decode(ids, skip_special_tokens=True).strip(),
                    "tokens": n,
                }
        if progress_every and ((start // step_size + 1) % max(1, progress_every // step_size) == 0 or start + step_size >= len(prompts)):
            done = min(start + step_size, len(prompts))
            elapsed = time.time() - t0
            print(f"  generated {done}/{len(prompts)} in {elapsed:.1f}s ({done / max(elapsed, 1e-6):.1f}/s)", flush=True)
    tok.padding_side = old_padding_side
    return results
