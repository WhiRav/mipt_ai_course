#!/usr/bin/env python3
"""Метрика ДЗ 4: доля задач, где число после «####» совпало с эталоном.

Запуск:
    python score.py --pred dev_answers_grpo.jsonl --ref data/dev.jsonl
    python score.py --pred dev_answers_grpo.jsonl --ref data/dev.jsonl --base dev_answers_base.jsonl

С --base скрипт сравнивает два файла ответов на одних и тех же задачах тестом Макнемара.

Файл ответов, по строке на задачу:
    {"id": "d_0001", "text": "16 - 3 - 4 = 9. 9 * 2 = 18.\n#### 18", "answer": "18"}

Число берётся из поля text: первое «####» в ответе и число сразу после него.
Поле answer должно совпадать с этим числом, скрипт предупредит о расхождениях.

Функции extract_answer и is_correct можно импортировать в свой код, например для награды в GRPO.
Скрипту нужен только Python 3.9+, сторонних библиотек нет.
"""
import argparse
import json
import math
import re
import sys

# первое «####», затем необязательный знак валюты и число с необязательными разделителями тысяч
ANSWER_RE = re.compile(r"####\s*(-?)\s*\$?\s*(-?)\s*(\d[\d,]*(?:\.\d+)?|\.\d+)")


def extract_answer(text):
    """Возвращает число после первого «####» строкой без разделителей тысяч или None."""
    if not isinstance(text, str):
        return None
    m = ANSWER_RE.search(text)
    if not m:
        return None
    sign = "-" if (m.group(1) or m.group(2)) else ""
    return sign + m.group(3).replace(",", "")


def to_number(s):
    try:
        x = float(str(s).replace(",", "").replace("$", "").strip())
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def same_number(a, b):
    x, y = to_number(a), to_number(b)
    return x is not None and y is not None and abs(x - y) <= 1e-6 * max(1.0, abs(y))


def is_correct(text, reference_answer):
    """True, если число после «####» в text равно эталону. Это и есть награда из условия."""
    return same_number(extract_answer(text), reference_answer)


def mcnemar_p(only_first, only_second):
    """Точный двусторонний тест Макнемара по числу задач, решённых только одной из двух моделей."""
    n = only_first + only_second
    if n == 0:
        return 1.0
    k = min(only_first, only_second)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def read_jsonl(path):
    rows, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if isinstance(row, dict):
                rows.append(row)
            else:
                bad += 1
    return rows, bad


def score(pred_rows, ref_rows):
    """Считает метрики. Возвращает словарь, в поле correct лежит {id: True/False}."""
    preds, duplicates = {}, 0
    for r in pred_rows:
        if r.get("id") in preds:
            duplicates += 1
            continue                          # при повторе id берём первую строку
        preds[r.get("id")] = r
    ref_ids = {r["id"] for r in ref_rows}

    n = len(ref_rows)
    correct, with_answer, missing, field_mismatch = {}, 0, 0, 0
    for r in ref_rows:
        p = preds.get(r["id"])
        if p is None:
            missing += 1
            correct[r["id"]] = False
            continue
        got = extract_answer(p.get("text"))
        if got is not None:
            with_answer += 1
        declared = p.get("answer")
        if (got is None) != (declared is None) or (got is not None and not same_number(got, declared)):
            field_mismatch += 1
        correct[r["id"]] = same_number(got, r["answer"])

    return {
        "n": n,
        "accuracy": sum(correct.values()) / n if n else 0.0,
        "answer_share": with_answer / n if n else 0.0,
        "missing": missing,
        "duplicates": duplicates,
        "extra_ids": len(set(preds) - ref_ids),
        "field_mismatch": field_mismatch,
        "correct": correct,
    }


def compare(res, base):
    """Сравнение двух результатов score() на одних задачах."""
    ids = list(res["correct"])
    only_new = sum(res["correct"][i] and not base["correct"][i] for i in ids)
    only_base = sum(base["correct"][i] and not res["correct"][i] for i in ids)
    return {"only_new": only_new, "only_base": only_base, "p_value": mcnemar_p(only_new, only_base),
            "delta": res["accuracy"] - base["accuracy"]}


def report(name, res, bad_lines):
    print(f"{name}")
    print(f"  Задач в эталоне:              {res['n']}")
    print(f"  Точность:                     {res['accuracy']:.4f}")
    print(f"  Доля ответов с «####» и числом: {res['answer_share']:.4f}")
    notes = [("строк не разобралось как JSON", bad_lines), ("нет ответа на id", res["missing"]),
             ("повторов id", res["duplicates"]), ("лишних id", res["extra_ids"]),
             ("поле answer расходится с числом в text", res["field_mismatch"])]
    for text, count in notes:
        if count:
            print(f"  Внимание: {text}: {count}")


def main():
    ap = argparse.ArgumentParser(description="Метрика ДЗ 4 (задачи с числовым ответом)")
    ap.add_argument("--pred", required=True, help="файл ответов модели, JSONL")
    ap.add_argument("--ref", required=True, help="файл с эталонами, например data/dev.jsonl")
    ap.add_argument("--base", help="файл ответов базовой модели на те же задачи, для теста Макнемара")
    args = ap.parse_args()

    ref_rows, _ = read_jsonl(args.ref)
    if not ref_rows or "answer" not in ref_rows[0]:
        sys.exit("В файле --ref нет поля answer. Для теста эталоны закрыты, считайте метрику на data/dev.jsonl.")
    pred_rows, bad = read_jsonl(args.pred)
    res = score(pred_rows, ref_rows)
    report(f"Ответы: {args.pred}", res, bad)

    if args.base:
        base_rows, bad_base = read_jsonl(args.base)
        base = score(base_rows, ref_rows)
        report(f"Базовая модель: {args.base}", base, bad_base)
        c = compare(res, base)
        print("Сравнение с базовой моделью")
        print(f"  Разница в точности:           {c['delta']:+.4f}")
        print(f"  Решено только новой моделью:  {c['only_new']}")
        print(f"  Решено только базовой:        {c['only_base']}")
        print(f"  Тест Макнемара, p:            {c['p_value']:.4f}")
        verdict = "значим" if c["delta"] > 0 and c["p_value"] < 0.05 else "не значим"
        print(f"  Прирост при p < 0.05:         {verdict}")


if __name__ == "__main__":
    main()
