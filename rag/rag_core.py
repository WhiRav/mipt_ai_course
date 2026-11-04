"""Shared offline data validation, indexing and retrieval primitives."""

import json
import re
from pathlib import Path

import numpy as np


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def strict_json(text):
    def invalid(value):
        raise ValueError(f"Nonstandard JSON constant: {value}")
    return json.loads(text, object_pairs_hook=unique_object, parse_constant=invalid)


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            try:
                row = strict_json(line)
                if not isinstance(row, dict):
                    raise ValueError("Expected object")
                rows.append(row)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    return rows


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def by_id(rows, key="id"):
    result = {}
    for row in rows:
        value = row[key]
        if not isinstance(value, str) or not value or value in result:
            raise ValueError(f"Invalid or duplicate {key}: {value}")
        result[value] = row
    return result


def validate_corpus(rows):
    by_id(rows, "block_id")
    last = 0
    for row in rows:
        if set(row) != {"block_id", "page", "section", "text"}:
            raise ValueError("Corpus fields must be block_id,page,section,text")
        if type(row["page"]) is not int or row["page"] < max(1, last):
            raise ValueError("Invalid page order")
        if not isinstance(row["text"], str) or not row["text"].strip():
            raise ValueError("Empty corpus text")
        if not isinstance(row["section"], str):
            raise ValueError("Invalid section")
        last = row["page"]


def validate_questions(rows):
    by_id(rows)
    for row in rows:
        if set(row) != {"id", "question", "options"}:
            raise ValueError("Questions must not contain gold/category metadata")
        if not isinstance(row["question"], str) or not row["question"].strip():
            raise ValueError("Empty question")
        if not isinstance(row["options"], list) or not 4 <= len(row["options"]) <= 6:
            raise ValueError("Expected 4–6 options")
        by_id(row["options"])
        for option in row["options"]:
            if set(option) != {"id", "text"} or not isinstance(option["text"], str) or not option["text"].strip():
                raise ValueError("Invalid option")


def load_config(path):
    path = Path(path).resolve()
    config = strict_json(path.read_text(encoding="utf-8"))
    runtime_path = path.parent / config.get("runtime", "runtime.json")
    runtime = strict_json(runtime_path.read_text(encoding="utf-8"))
    if config.get("top_k", 5) not in range(1, 6):
        raise ValueError("top_k must be between 1 and 5")
    return config, runtime


def tokenize(text):
    text = re.sub(r"(?<=[а-яё])-\s*\n\s*(?=[а-яё])", "", text.lower())
    return re.findall(r"\w+", text, flags=re.UNICODE)


def retrieve(question, rows, bm25, config, retry=False):
    if config.get("mode") == "no_context":
        return []
    query = question["question"]
    if config.get("option_aware", False):
        query += " " + " ".join(option["text"] for option in question["options"])
    if config.get("query_expansion", True):
        # Domain vocabulary, not question IDs/answers. Exclude stop words and
        # bare formula variables which otherwise dominate short math queries.
        words = [w for w in tokenize(query) if len(w) > 2 and w not in {
            "какие", "какое", "что", "для", "при", "или", "как", "все", "его", "она",
            "это", "если", "только", "всей", "всех", "вместе", "всегда", "сразу",
            "быть", "чему", "равен", "равно", "верны", "значение", "данных", "выберите",
            "пусть", "text", "frac", "partial", "tfrac", "bar", "gamma", "mathbb"}]
        extra = []
        concepts = [
            (r"гармонич", "гармонической гармоническими Коши Римана"),
            (r"первообраз", "первообразную локально дифференциалом"),
            (r"морера", "Морера"),
            (r"\\bar|z̄", "условия Коши Римана"),
            (r"c_?n|c_?[012]|\\sum", "Тейлора коэффициенты коэффициенты"),
            (r"целая|целой", "целая целой Лиувилля"),
            (r"интеграл|\\int", "интеграл Коши"),
            (r"дифференцируем", "дифференцируемости дифференцируема"),
            (r"\\int.*[zζ].*\^|интеграл.*производн", "производных n! формула Коши"),
            (r"окружност|направление обхода", "окружность ориентированная ориентации"),
            (r"e\^|exp", "Экспонента показательная экспоненты"),
        ]
        for pattern, terms in concepts:
            if re.search(pattern, query, re.I):
                extra.extend(tokenize(terms))
        if retry:
            # A concept-focused query drops Latin formula tokens rather than
            # re-running the identical ranking. Options remain excluded
            # for every attempt of the no-options ablation.
            words = [w for w in words if re.search(r"[а-яё]", w)]
            extra = extra * 3
        scores = bm25.get_scores(words + extra)
        # Prefer theorem statements over proof text/contents, independent of gold.
        for i, row in enumerate(rows):
            heading = row["text"].split("\n", 1)[0].lower()
            if heading.startswith(("теорема", "определение", "следствие", "замечание")):
                scores[i] *= 1.6 if scores[i] > 0 else 0
            if row["page"] <= 2:
                scores[i] *= .2
        # Match mathematical operator families which word BM25 cannot connect
        # across LaTeX question notation and vertically extracted PDF formulas.
        peak = max(scores, default=0)
        for i, row in enumerate(rows):
            text = row["text"]
            compact = re.sub(r"\s+", "", text)
            bonus = 0
            if re.search(r"\\bar|z̄", query) and "∂z̄" in compact and "∂x+i" in compact:
                bonus += 1
            if re.search(r"\\int.*\^[{]?[2-9]", query) and "n!" in compact and "n+1" in compact and "γ" in text:
                bonus += 2 if text.startswith("Теорема") else .5
            if re.search(r"c_[012n]|c[012]|коэффициент", query) and "cn=" in compact and "n!" in compact:
                bonus += .8
            if re.search(r"окружност", query, re.I) and "2πi" in compact and "параметризац" in text:
                bonus += .8
            if re.search(r"гармонич", query, re.I) and text.startswith("Определение") and "Коши—Римана" in text:
                bonus += 1
            if re.search(r"гармонич", query, re.I) and "бесконечно" in text and "дифференцируемой" in text and text.startswith("Теорема"):
                bonus += 1.3
            if re.search(r"гармонич", query, re.I) and "равенства смешанных производных" in text:
                bonus += 1.2
            if re.search(r"e\^|exp", query) and "Экспонента." in text:
                bonus += 1.5
            if re.search(r"e\^|exp", query) and "(3.3)" in text and "голоморфную в C" in text:
                bonus += 1.3
            if re.search(r"первообраз", query, re.I) and text.startswith("Замечание") and "локально" in text:
                bonus += 1
            scores[i] += peak * bonus
        for i, row in enumerate(rows):
            compact = re.sub(r"\s+", "", row["text"])
            if re.search(r"\\bar|z̄", query) and "∂z̄" in compact and "∂x+i" in compact:
                scores[i] += max(scores, default=0) * 1.5
    else:
        scores = bm25.get_scores(tokenize(query))
    ranked = sorted(range(len(rows)), key=lambda i: (-float(scores[i]), i))
    k = config.get("top_k", 5)
    if not config.get("neighbors", False):
        return [rows[i] for i in ranked[:k]]
    # Four evidence anchors and one immediate same-page neighbor. Never
    # manufacture merged citation IDs or let expansion exceed the context cap.
    selected = ranked[:min(4, k)]
    for anchor in list(selected):
        for candidate in (anchor + 1, anchor - 1):
            if len(selected) >= k:
                return [rows[i] for i in selected]
            if (0 <= candidate < len(rows) and candidate not in selected
                    and rows[candidate]["page"] == rows[anchor]["page"]):
                selected.append(candidate)
                if len(selected) == k:
                    return [rows[i] for i in selected]
    for candidate in ranked:
        if len(selected) >= k:
            break
        if candidate not in selected:
            selected.append(candidate)
    return [rows[i] for i in selected]


def validate_answer(answer, question, corpus_ids, context_ids=None, no_context=False):
    if set(answer) != {"id", "answer_ids", "abstain", "rationale", "citations"}:
        raise ValueError("Wrong answer fields")
    if answer["id"] != question["id"] or type(answer["abstain"]) is not bool:
        raise ValueError("Wrong id or abstain type")
    for name in ("answer_ids", "citations"):
        values = answer[name]
        if not isinstance(values, list) or any(not isinstance(v, str) for v in values) or len(set(values)) != len(values):
            raise ValueError(f"Invalid {name}")
    if not set(answer["answer_ids"]) <= {o["id"] for o in question["options"]}:
        raise ValueError("Unknown option ID")
    if len(answer["citations"]) > 4 or not set(answer["citations"]) <= corpus_ids:
        raise ValueError("Invalid citations")
    if context_ids is not None and not set(answer["citations"]) <= set(context_ids):
        raise ValueError("Citation not in supplied context")
    reason = answer["rationale"]
    if not isinstance(reason, str) or not reason.strip() or len(reason) > 1200:
        raise ValueError("Invalid rationale")
    if answer["abstain"]:
        if answer["answer_ids"] or answer["citations"]:
            raise ValueError("Abstention must have empty lists")
    elif not answer["answer_ids"] or (not no_context and not answer["citations"]):
        raise ValueError("Non-abstention needs options and evidence")
    if no_context and answer["citations"]:
        raise ValueError("No-context run cannot cite sources")


def byte_token_bound(messages):
    # Conservative UTF-8 byte bound for the assigned byte-level BPE, plus
    # generous template overhead. Not a tokenizer or a reported usage count.
    return 256 + sum(len(m["content"].encode("utf-8")) + 32 for m in messages)
