"""Общие функции для обучения и инференса модели вызова инструментов."""
import json
import re

import torch

BASE_MODEL = "Qwen/Qwen3.5-0.8B"

SYSTEM_PROMPT = (
    "You are a function-calling assistant. Given a user request and a list of available tools, "
    "select the tools that should be called and their arguments.\n"
    "Rules:\n"
    "- Reply with a JSON array of calls: [{{\"name\": \"<tool name>\", \"arguments\": {{...}}}}].\n"
    "- Use only tools from the provided list.\n"
    "- Arguments must match the parameter descriptions and their JSON types "
    "(integers and floats as numbers, booleans as true/false, lists as arrays).\n"
    "- If no available tool can answer the request, reply with an empty JSON array [].\n"
    "- Output only the JSON array, without any extra text."
)

FEWSHOT_EXAMPLES = [
    {
        "query": "What is the square root of 144?",
        "tools": [
            {
                "name": "calculate_square_root",
                "description": "Calculates the square root of a number.",
                "parameters": {
                    "number": {"description": "The number to take the square root of.", "type": "float"}
                },
            },
            {
                "name": "get_first_letter",
                "description": "Returns the first letter of a word.",
                "parameters": {
                    "word": {"description": "The input word.", "type": "str"}
                },
            },
        ],
        "answers": [{"name": "calculate_square_root", "arguments": {"number": 144}}],
    },
    {
        "query": "Convert 100 USD to EUR and also get the current weather in Paris.",
        "tools": [
            {
                "name": "currency_converter",
                "description": "Converts an amount of money from one currency to another.",
                "parameters": {
                    "amount": {"description": "Amount to convert.", "type": "float"},
                    "from_currency": {"description": "Source currency code.", "type": "str"},
                    "to_currency": {"description": "Target currency code.", "type": "str"},
                },
            },
            {
                "name": "weather_current",
                "description": "Returns current weather for a city.",
                "parameters": {
                    "city": {"description": "City name.", "type": "str"}
                },
            },
        ],
        "answers": [
            {"name": "currency_converter", "arguments": {"amount": 100, "from_currency": "USD", "to_currency": "EUR"}},
            {"name": "weather_current", "arguments": {"city": "Paris"}},
        ],
    },
    {
        "query": "Retrieve the user ID for the Twitch channel 'Shroud'.",
        "tools": [
            {
                "name": "get_character_by_id",
                "description": "Returns a character by its ID.",
                "parameters": {
                    "character_id": {"description": "The character ID.", "type": "int"}
                },
            },
            {
                "name": "movies_id",
                "description": "Returns the IMDb ID of a movie from its title.",
                "parameters": {
                    "title": {"description": "Movie title.", "type": "str"}
                },
            },
        ],
        "answers": [],
    },
]


def load_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_jsonl(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def tools_to_text(tools):
    return json.dumps(tools, ensure_ascii=False, separators=(",", ":"))


def user_content(query, tools):
    return "Available tools:\n" + tools_to_text(tools) + "\n\nUser request:\n" + query


def format_target(answers):
    return json.dumps(answers, ensure_ascii=False, separators=(",", ":"))


def build_prompt(tokenizer, query, tools, fewshot=False, enable_thinking=False):
    """Возвращает строку промпта, заканчивающуюся на <|im_start|>assistant..."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if fewshot:
        for ex in FEWSHOT_EXAMPLES:
            messages.append({"role": "user", "content": user_content(ex["query"], ex["tools"])})
            messages.append({"role": "assistant", "content": format_target(ex["answers"])})
    messages.append({"role": "user", "content": user_content(query, tools)})
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
    )


def parse_calls(text):
    """Разбирает ответ модели в список вызовов. Возвращает None, если не удалось."""
    if text is None:
        return None
    s = text.strip()
    # убираем возможные рассуждения <think>...</think>
    if "</think>" in s:
        s = s.split("</think>")[-1].strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    candidates = [s]
    # пробуем вырезать JSON-массив из текста
    start, end = s.find("["), s.rfind("]")
    if start != -1 and end > start:
        candidates.append(s[start : end + 1])
    start, end = s.find("{"), s.rfind("}")
    if start != -1 and end > start:
        candidates.append(s[start : end + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "name" in obj:
            obj = [obj]
        if not isinstance(obj, list):
            continue
        calls = []
        ok = True
        for c in obj:
            if not isinstance(c, dict) or not isinstance(c.get("name"), str):
                ok = False
                break
            args = c.get("arguments", {})
            if args is None:
                args = {}
            if not isinstance(args, dict):
                ok = False
                break
            calls.append({"name": c["name"], "arguments": args})
        if ok:
            return calls
    return None


@torch.inference_mode()
def generate_calls(
    model,
    tokenizer,
    rows,
    batch_size=16,
    fewshot=False,
    max_new_tokens=256,
    max_length=8192,
    describe=None,
):
    """Жадная генерация ответов для списка примеров. Возвращает список {id, calls}."""
    model.eval()
    results = []
    # сортировка по длине промпта ускоряет батчинг; сохраняем исходный порядок в ответе
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["query"]))
    for start in range(0, len(rows), batch_size):
        idxs = order[start : start + batch_size]
        prompts = [build_prompt(tokenizer, rows[i]["query"], rows[i]["tools"], fewshot=fewshot) for i in idxs]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        encoded = {k: v.to(model.device) for k, v in encoded.items()}
        with torch.no_grad():
            out = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                use_cache=True,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
        input_len = encoded["input_ids"].shape[1]
        for j, i in enumerate(idxs):
            new_tokens = out[j, input_len:]
            if tokenizer.eos_token_id in new_tokens:
                new_tokens = new_tokens[: int((new_tokens == tokenizer.eos_token_id).nonzero()[0][0])]
            text = tokenizer.decode(new_tokens, skip_special_tokens=True)
            calls = parse_calls(text)
            results.append({"id": rows[i]["id"], "calls": calls, "_raw": text})
        if describe:
            print(f"{describe}: {min(start + batch_size, len(rows))}/{len(rows)}", flush=True)
    # вернуть в исходном порядке
    by_id = {r["id"]: r for r in results}
    return [by_id[r["id"]] for r in rows]
