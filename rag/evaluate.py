"""Strict format/resource validation and assignment scoring, without LLM judges."""

import argparse
import collections
import json
import math
import statistics

from rag_core import (by_id, read_jsonl, validate_answer, validate_corpus,
                      validate_questions)


CATEGORIES = {"conditions", "comparison", "computation", "insufficiency"}


def f1(prediction, gold):
    prediction, gold = set(prediction), set(gold)
    if not gold:
        raise ValueError("Answerable gold citations cannot be empty")
    return 2 * len(prediction & gold) / (len(prediction) + len(gold))


def validate_gold(questions, gold, corpus_ids):
    if set(questions) != set(gold):
        raise ValueError("Question/gold ID mismatch")
    for qid, row in gold.items():
        if row["category"] not in CATEGORIES or type(row["abstain"]) is not bool:
            raise ValueError("Invalid gold category or abstain")
        ids = row["answer_ids"]
        if not isinstance(ids, list) or any(not isinstance(i, str) for i in ids) or len(ids) != len(set(ids)):
            raise ValueError("Invalid gold option IDs")
        if not set(ids) <= {o["id"] for o in questions[qid]["options"]}:
            raise ValueError("Unknown gold option")
        if row["abstain"] != (row["category"] == "insufficiency"):
            raise ValueError("Gold category and abstention disagree")
        if row["abstain"]:
            if ids or row["citation_sets"] or not row.get("missing_information"):
                raise ValueError("Insufficiency gold needs empty lists and missing information")
        elif not ids or not row["citation_sets"]:
            raise ValueError("Answerable gold needs options and citation sets")
        for group in row["citation_sets"]:
            if (not isinstance(group, list) or not 1 <= len(group) <= 4
                    or any(not isinstance(i, str) for i in group)
                    or len(group) != len(set(group)) or not set(group) <= corpus_ids):
                raise ValueError("Invalid gold citation set")


def validate_trace(trace, qid, corpus_ids):
    required = {"id", "llm_calls", "input_tokens", "output_tokens", "elapsed_ms", "retrieved_block_ids"}
    if not required <= set(trace) or trace["id"] != qid:
        raise ValueError("Invalid trace fields/id")
    for name, maximum in (("llm_calls", 4), ("input_tokens", 16384), ("output_tokens", 4096)):
        if type(trace[name]) is not int or not 0 <= trace[name] <= maximum:
            raise ValueError(f"Invalid/excessive {name}")
    elapsed = trace["elapsed_ms"]
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("Invalid latency")
    retrieved = trace["retrieved_block_ids"]
    if not isinstance(retrieved, list) or any(not isinstance(i, str) for i in retrieved) or not set(retrieved) <= corpus_ids:
        raise ValueError("Unknown retrieved IDs")
    if not trace.get("usage_verified", False):
        raise ValueError("Usage not verified")
    requests = trace.get("requests")
    if not isinstance(requests, list) or len(requests) != trace["llm_calls"]:
        raise ValueError("Missing request-level budget evidence")
    for request in requests:
        for key in ("input_tokens", "output_tokens", "input_token_upper_bound", "allowed_output_tokens"):
            if type(request.get(key)) is not int or request[key] < 0:
                raise ValueError("Invalid request counts")
        if request["input_tokens"] > request["input_token_upper_bound"]:
            raise ValueError("Input exceeds preflight bound")
        if request["input_token_upper_bound"] + request["allowed_output_tokens"] > 8192:
            raise ValueError("Request budget exceeds 8192")
        if request["output_tokens"] > request["allowed_output_tokens"]:
            raise ValueError("Output exceeds allocation")
        ids = request.get("context_block_ids")
        if (not isinstance(ids, list) or len(ids) > 5
                or any(not isinstance(i, str) for i in ids) or not set(ids) <= set(retrieved)):
            raise ValueError("Invalid per-request context")
    for name in ("input_tokens", "output_tokens"):
        if sum(r[name] for r in requests) != trace[name]:
            raise ValueError("Aggregate usage mismatch")


def evaluate(questions, gold, answers, traces, corpus_ids, no_context=False, c_ref=None):
    questions, gold = by_id(questions), by_id(gold)
    validate_gold(questions, gold, corpus_ids)
    answers_by_id = collections.defaultdict(list)
    traces_by_id = collections.defaultdict(list)
    for row in answers:
        answers_by_id[row.get("id")].append(row)
    for row in traces:
        traces_by_id[row.get("id")].append(row)
    extra_answers = set(answers_by_id) - set(questions)
    extra_traces = set(traces_by_id) - set(questions)
    errors = []
    if extra_answers or extra_traces:
        errors.append({"id": None, "error": "extra output IDs"})
    details, category_scores = [], collections.defaultdict(list)
    costs, inputs, outputs, calls, latency = [], [], [], [], []
    all_usage = True
    for qid, question in questions.items():
        expected = gold[qid]
        valid = True
        trace_valid = True
        trace = traces_by_id[qid][0] if len(traces_by_id[qid]) == 1 else None
        try:
            if trace is None:
                raise ValueError("Missing/duplicate trace")
            validate_trace(trace, qid, corpus_ids)
        except (ValueError, TypeError, KeyError) as exc:
            errors.append({"id": qid, "error": "trace: " + str(exc)})
            trace_valid = False
            all_usage = False
        answer = answers_by_id[qid][0] if len(answers_by_id[qid]) == 1 else None
        try:
            if answer is None:
                raise ValueError("Missing/duplicate answer")
            available = trace["retrieved_block_ids"] if trace else []
            validate_answer(answer, question, corpus_ids, available, no_context)
            if trace_valid and answer["citations"] and not any(
                    set(answer["citations"]) <= set(r["context_block_ids"]) for r in trace["requests"]):
                raise ValueError("Citations never co-occurred in one request context")
        except (ValueError, TypeError, KeyError) as exc:
            errors.append({"id": qid, "error": "answer: " + str(exc)})
            valid = False
        technical_failure = bool(trace and trace.get("failure_kind")) or bool(answer and answer.get("rationale", "").startswith("Не удалось получить корректный подтвержденный ответ"))
        exact = bool(valid and trace_valid and not technical_failure and answer["abstain"] == expected["abstain"]
                     and set(answer["answer_ids"]) == set(expected["answer_ids"]))
        citation_f1 = 0.0
        score = 0.0
        if valid and trace_valid and not technical_failure:
            if expected["abstain"]:
                score = float(answer["abstain"])
            else:
                citation_f1 = max(f1(answer["citations"], group) for group in expected["citation_sets"])
                score = int(exact) * (0.8 + 0.2 * citation_f1)
        category_scores[expected["category"]].append(score)
        details.append({"id": qid, "category": expected["category"], "exact": exact,
                        "citation_f1": citation_f1, "score": score, "valid": valid and trace_valid})
        if trace_valid:
            inputs.append(trace["input_tokens"])
            outputs.append(trace["output_tokens"])
            calls.append(trace["llm_calls"])
            latency.append(trace["elapsed_ms"])
            costs.append(trace["input_tokens"] + 4 * trace["output_tokens"] + 256 * trace["llm_calls"])
    category_means = {key: statistics.mean(values) for key, values in category_scores.items()}
    complete_categories = set(category_means) == CATEGORIES
    q = statistics.mean(category_means.values()) if complete_categories and not no_context else None
    # Do not average a successful subset and present it as a complete run.
    complete_usage = all_usage and len(costs) == len(questions) and not extra_traces
    def mean(values):
        return statistics.mean(values) if complete_usage and values else None
    cost = mean(costs)
    efficiency = None if c_ref is None else (min(1, c_ref / max(cost, 1)) if complete_usage else 0)
    return {"answer_accuracy": statistics.mean(int(d["exact"]) for d in details) if details else None,
            "Q": q, "category_means": category_means,
            "mean_input_tokens": mean(inputs), "mean_output_tokens": mean(outputs),
            "mean_llm_calls": mean(calls), "mean_cost": cost,
            "median_latency_ms": statistics.median(latency) if complete_usage and latency else None,
            "efficiency": efficiency, "final_score": 75*q + 25*q*efficiency if not errors and q is not None and efficiency is not None else None,
            "all_usage_verified": complete_usage, "format_errors": errors, "details": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("questions", "gold", "answers", "trace", "corpus"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--no-context", action="store_true")
    parser.add_argument("--c-ref", type=float)
    args = parser.parse_args()
    corpus = read_jsonl(args.corpus)
    validate_corpus(corpus)
    questions = read_jsonl(args.questions)
    validate_questions(questions)
    result = evaluate(questions, read_jsonl(args.gold), read_jsonl(args.answers),
                      read_jsonl(args.trace), set(by_id(corpus, "block_id")), args.no_context, args.c_ref)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    if result["format_errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
