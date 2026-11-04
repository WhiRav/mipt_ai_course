"""Offline tests: python -m unittest discover -s tests -v."""

import copy
from pathlib import Path
import re
import unittest
from types import SimpleNamespace

from rank_bm25 import BM25Okapi

from build_corpus import build
from evaluate import CATEGORIES, evaluate, f1, validate_trace
from extract_pages import extract_pdf, repair_mojibake
from predict import consistency_issue, messages_for, predict_one
from prepare_datasets import own_items
from rag_core import (byte_token_bound, retrieve, strict_json, tokenize,
                      validate_answer, validate_questions)


QUESTION = {"id": "q", "question": "Теорема Коши?", "options": [
    {"id": key, "text": "условие " + key} for key in ("D", "B", "A", "C")]}
ANSWER = {"id": "q", "answer_ids": ["A", "C"], "abstain": False,
          "rationale": "Подтверждено источником", "citations": ["b"]}
TRACE = {"id": "q", "llm_calls": 1, "input_tokens": 100, "output_tokens": 20,
         "elapsed_ms": 1, "retrieved_block_ids": ["b"], "usage_verified": True,
         "requests": [{"input_tokens": 100, "output_tokens": 20,
                       "input_token_upper_bound": 200, "allowed_output_tokens": 1024,
                       "context_block_ids": ["b"]}]}
RUNTIME = {"limits": {"max_input_output_per_request": 8192, "max_input_tokens_total": 16384,
                      "max_output_tokens_total": 4096, "max_llm_calls_per_question": 4},
           "model": {"thinking": "off", "sampling": {"temperature": 0, "top_p": 1, "max_tokens": 1024}}}


class TestRag(unittest.TestCase):
    def test_explicit_option_contradiction_rejected_not_rewritten(self):
        answer = {**ANSWER, "answer_ids": ["A"], "rationale": "Вариант C верен."}
        self.assertIsNotNone(consistency_issue(answer, QUESTION))
        self.assertEqual(answer["answer_ids"], ["A"])
        self.assertIsNone(consistency_issue({**ANSWER, "rationale": "Вариант A верен. Вариант C верен."}, QUESTION))

    def test_per_option_verdicts_use_actual_ids(self):
        answer = {**ANSWER, "rationale": "D: нет; B: нет; A: да; C: да."}
        self.assertIsNone(consistency_issue(answer, QUESTION))
        self.assertIsNotNone(consistency_issue({**answer, "answer_ids": ["A"]}, QUESTION))
        self.assertEqual(answer["answer_ids"], ["A", "C"])

    def test_own_first_gold_includes_equation_continuations(self):
        self.assertEqual(own_items()[0][4],
                         ["b_0011_002"])

    def test_requirements_include_full_freeze(self):
        root = Path(__file__).resolve().parents[1]
        def pins(name):
            result = {}
            for line in (root / name).read_text().splitlines():
                if not line.strip() or line.startswith("#"):
                    continue
                package, version = line.split("==")
                key = re.sub(r"[-_.]+", "-", package.lower())
                self.assertNotIn(key, result)
                result[key] = version
            return result
        requirements = pins("requirements.txt")
        self.assertTrue({"pymupdf", "rank-bm25", "openai", "numpy", "tiktoken",
                         "pydantic", "pydantic-core", "anyio"} <= requirements.keys())
        self.assertTrue(all(version.strip() for version in requirements.values()))
        if (root / "requirements.lock.txt").is_file():
            self.assertEqual(requirements, pins("requirements.lock.txt"))

    def test_mixed_encoding_preserves_math(self):
        text = "Òåîðåìà 4.4. Ïóñòü f ∈ D è α > 0."
        repaired = repair_mojibake(text)
        self.assertIn("Теорема", repaired)
        self.assertIn("Пусть", repaired)
        self.assertIn("∈ D", repaired)
        self.assertIn("α > 0", repaired)

    def test_corpus_deterministic_ids_and_formulas(self):
        pages = [{"page": 1, "text": "Теорема\n\nx=1"}]
        result = build(pages)
        self.assertEqual(result, build(pages))
        self.assertEqual([r["block_id"] for r in result], ["b_0001_000"])
        self.assertIn("x=1", result[0]["text"])

    def test_pdf_conjugation_and_complete_theorem(self):
        root = Path(__file__).resolve().parents[1]
        pages, _ = extract_pdf(str(root / "lecture.pdf"))
        rows = build(pages)
        page12 = "\n".join(r["text"] for r in rows if r["page"] == 12)
        self.assertIn("∂z̄", page12.replace("\n", ""))
        theorem = next(r["text"] for r in rows if r["block_id"] == "b_0011_002")
        self.assertIn("необходимо и достаточно", theorem)
        self.assertIn("∂y = −∂v", theorem)
        self.assertLess(len(rows), 1000)

    def test_technical_fallback_does_not_earn_abstention_credit(self):
        qs, gs, ans, ts = self.fixtures()
        index = next(i for i, g in enumerate(gs) if g["abstain"])
        ans[index] = {**ans[index], "rationale": "Не удалось получить корректный подтвержденный ответ в пределах бюджета."}
        result = evaluate(qs, gs, ans, ts, {"b", "other"})
        self.assertFalse(result["format_errors"])
        self.assertFalse(result["details"][index]["exact"])
        self.assertEqual(result["details"][index]["score"], 0)

    def test_strict_json(self):
        for text in ('{"a":1,"a":2}', '{"a":NaN}', '```json\n{}\n```'):
            with self.assertRaises(ValueError):
                strict_json(text)

    def test_questions_reordered_options(self):
        validate_questions([QUESTION])
        validate_answer(ANSWER, QUESTION, {"b"}, ["b"])
        bad = copy.deepcopy(QUESTION)
        bad["category"] = "hidden"
        with self.assertRaises(ValueError):
            validate_questions([bad])

    def test_schema(self):
        for changes in ({"abstain": 1}, {"rationale": "x"*1201}, {"answer_ids": ["Z"]},
                        {"citations": ["b", "b"]}, {"abstain": True}, {"citations": []}):
            with self.assertRaises(ValueError):
                validate_answer({**ANSWER, **changes}, QUESTION, {"b"}, ["b"])
        validate_answer({**ANSWER, "abstain": True, "answer_ids": [], "citations": []}, QUESTION, {"b"}, [])

    def test_citation_alternatives(self):
        self.assertEqual(f1(["b"], ["b"]), 1)
        self.assertAlmostEqual(f1(["b", "extra"], ["b"]), 2/3)
        self.assertEqual(f1([], ["b"]), 0)

    def test_trace_boundaries(self):
        validate_trace(TRACE, "q", {"b"})
        for changes in ({"llm_calls": True}, {"input_tokens": 16385}, {"output_tokens": 4097},
                        {"llm_calls": 5}, {"elapsed_ms": float("nan")}, {"usage_verified": False}):
            with self.assertRaises(ValueError):
                validate_trace({**TRACE, **changes}, "q", {"b"})
        boundary = copy.deepcopy(TRACE)
        boundary.update(llm_calls=4, input_tokens=16384, output_tokens=4096)
        boundary["requests"] = [{"input_tokens": 4096, "output_tokens": 1024,
                                 "input_token_upper_bound": 7168, "allowed_output_tokens": 1024,
                                 "context_block_ids": ["b"]} for _ in range(4)]
        validate_trace(boundary, "q", {"b"})
        boundary["requests"][0]["input_token_upper_bound"] += 1
        with self.assertRaises(ValueError):
            validate_trace(boundary, "q", {"b"})

    def fixtures(self):
        qs, gs, ans, ts = [], [], [], []
        for i, category in enumerate(sorted(CATEGORIES)):
            qid = str(i)
            qs.append({**QUESTION, "id": qid})
            abstain = category == "insufficiency"
            gs.append({"id": qid, "category": category, "answer_ids": [] if abstain else ["C", "A"],
                       "abstain": abstain, "citation_sets": [] if abstain else [["other"], ["b"]],
                       "missing_information": "unknown constant"})
            ans.append({**ANSWER, "id": qid, **({"abstain": True, "answer_ids": [], "citations": []} if abstain else {})})
            ts.append({**TRACE, "id": qid})
        return qs, gs, ans, ts

    def test_scoring(self):
        args = self.fixtures()
        result = evaluate(*args, {"b", "other"}, c_ref=436)
        self.assertEqual(result["Q"], 1)
        self.assertEqual(result["mean_cost"], 436)
        self.assertEqual(result["final_score"], 100)
        args[2][0] = {**args[2][0], "answer_ids": ["A"]}
        result = evaluate(*args, {"b", "other"})
        self.assertEqual(result["Q"], .75)
        self.assertIsNone(result["final_score"])

    def test_missing_duplicate_and_extra(self):
        qs, gs, ans, ts = self.fixtures()
        result = evaluate(qs, gs, ans[:-1], ts, {"b", "other"})
        self.assertEqual(result["Q"], .75)
        self.assertTrue(result["format_errors"])
        result = evaluate(qs, gs, ans + [ans[0]], ts, {"b", "other"})
        self.assertEqual(result["Q"], .75)
        result = evaluate(qs, gs, ans + [{**ans[0], "id": "extra"}], ts, {"b", "other"})
        self.assertTrue(result["format_errors"])

    def test_macro_not_micro(self):
        qs, gs, ans, ts = self.fixtures()
        qs.append({**qs[0], "id": "extra"})
        gs.append({**gs[0], "id": "extra"})
        ans.append({**ans[0], "id": "extra", "answer_ids": ["A"]})
        ts.append({**ts[0], "id": "extra"})
        result = evaluate(qs, gs, ans, ts, {"b", "other"})
        self.assertEqual(result["Q"], .875)

    def test_unknown_usage_never_zero(self):
        qs, gs, ans, ts = self.fixtures()
        ts[0] = {**ts[0], "input_tokens": None, "usage_verified": False}
        result = evaluate(qs, gs, ans, ts, {"b", "other"}, c_ref=436)
        self.assertIsNone(result["mean_cost"])
        self.assertEqual(result["efficiency"], 0)

    def test_retrieval_and_context_cap(self):
        rows = [{"block_id": str(i), "page": 1, "section": "unknown", "text": "Коши условие " + str(i)} for i in range(12)]
        bm25 = BM25Okapi([tokenize(r["text"]) for r in rows])
        blocks = retrieve(QUESTION, rows, bm25, {"neighbors": True, "option_aware": True})
        self.assertEqual(len(blocks), 5)
        messages, ids = messages_for(QUESTION, blocks, {"context_bytes": 4000})
        self.assertLessEqual(len(ids), 5)
        self.assertLessEqual(byte_token_bound(messages) + 1024, 8192)

    def test_small_top_k_caps_neighbor_expansion(self):
        rows = [{"block_id": str(i), "page": 1, "text": "Коши " + str(i)} for i in range(12)]
        bm25 = BM25Okapi([tokenize(r["text"]) for r in rows])
        for k in range(1, 6):
            for retry in (False, True):
                with self.subTest(k=k, retry=retry):
                    blocks = retrieve(QUESTION, rows, bm25, {"neighbors": True, "top_k": k}, retry)
                    self.assertEqual(len(blocks), k)
                    self.assertEqual(len({b["block_id"] for b in blocks}), k)

    def test_no_options_applies_to_retry_query(self):
        class Ranking:
            def __init__(self):
                self.queries = []
            def get_scores(self, tokens):
                self.queries.append(tokens)
                return [1]
        ranking = Ranking()
        rows = [{"block_id": "b", "page": 1, "text": "Коши"}]
        for retry in (False, True):
            retrieve(QUESTION, rows, ranking, {"option_aware": False, "query_expansion": False}, retry)
        self.assertEqual(ranking.queries, [tokenize(QUESTION["question"])] * 2)

    def test_option_ablation_excludes_options_from_expansion_and_boosts(self):
        rows = [{"block_id": str(i), "page": 3, "text": text} for i, text in enumerate([
            "Теорема Морера непрерывная функция треугольник",
            "Определение гармонической функции условия Коши—Римана",
            "Экспонента показательная функция", "Тейлора коэффициенты cn=n!"])]
        bm25 = BM25Okapi([tokenize(r["text"]) for r in rows])
        altered = {**QUESTION, "options": [{"id": o["id"], "text": "гармоничность первообразная коэффициент"} for o in QUESTION["options"]]}
        for retry in (False, True):
            config = {"option_aware": False, "neighbors": False, "top_k": 3}
            self.assertEqual(retrieve(QUESTION, rows, bm25, config, retry),
                             retrieve(altered, rows, bm25, config, retry))

    def test_extra_outputs_suppress_final_score(self):
        qs, gs, ans, ts = self.fixtures()
        valid = evaluate(qs, gs, ans, ts, {"b", "other"}, c_ref=100000)
        self.assertEqual(valid["final_score"], 100)
        for answers, traces in ((ans + [{**ans[0], "id": "extra"}], ts),
                                (ans, ts + [{**ts[0], "id": "extra"}])):
            result = evaluate(qs, gs, answers, traces, {"b", "other"}, c_ref=100000)
            self.assertTrue(result["format_errors"])
            self.assertIsNone(result["final_score"])

    def test_retry_headers_usage(self):
        rows = [{"block_id": "b", "page": 1, "text": "Теорема Коши"}]
        bm25 = BM25Okapi([tokenize(r["text"]) for r in rows])
        class Client:
            def __init__(self):
                self.chat = SimpleNamespace(completions=self)
                self.calls = []
            def create(self, **kwargs):
                self.calls.append(kwargs)
                raw = '```' if len(self.calls) == 1 else '{"answer_ids":["A","C"],"abstain":false,"rationale":"доказано","citations":["b"]}'
                return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
                                       choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=raw))])
        client = Client()
        answer, trace = predict_one(client, "qwen", QUESTION, rows, bm25, {"retry": True}, RUNTIME, "submission")
        self.assertEqual(answer["answer_ids"], ["A", "C"])
        self.assertEqual(trace["llm_calls"], 2)
        self.assertEqual(trace["input_tokens"], 200)
        self.assertEqual(client.calls[0]["extra_headers"], {"X-Question-ID": "q", "X-Submission-ID": "submission"})

    def test_cosmetic_verdicts_not_required(self):
        rows = [{"block_id": "b", "page": 1, "text": "Теорема Коши"}]
        bm25 = BM25Okapi([tokenize(r["text"]) for r in rows])
        import json
        class Client:
            def __init__(self):
                self.chat = SimpleNamespace(completions=self)
                self.count = 0
            def create(self, **kwargs):
                self.count += 1
                answer = {**ANSWER, "rationale": "Подтверждено" if self.count == 1 else "A: да; C: да; D: нет; B: нет."}
                answer.pop("id")
                return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
                                       choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=json.dumps(answer)))])
        answer, trace = predict_one(Client(), "qwen", QUESTION, rows, bm25,
                                    {"retry": True, "require_option_verdicts": True}, RUNTIME, "submission")
        self.assertEqual(answer["answer_ids"], ["A", "C"])
        self.assertEqual(trace["llm_calls"], 1)

    def test_section_metadata_does_not_change_ids_or_text(self):
        pages = [{"page": 3, "text": "Теорема 1.\n\nx=1", "section": "1 Алгебра"}]
        rows = build(pages)
        plain = build([{k: v for k, v in pages[0].items() if k != "section"}])
        self.assertEqual([(r["block_id"], r["text"]) for r in rows],
                         [(r["block_id"], r["text"]) for r in plain])
        self.assertTrue(all(r["section"] == "1 Алгебра" for r in rows))

    def test_timeout_is_not_free_or_retried(self):
        rows = [{"block_id": "b", "page": 1, "text": "Коши"}]
        bm25 = BM25Okapi([tokenize(r["text"]) for r in rows])
        class Client:
            def __init__(self):
                self.chat = SimpleNamespace(completions=self)
                self.count = 0
            def create(self, **kwargs):
                self.count += 1
                raise TimeoutError("uncertain server usage")
        client = Client()
        answer, trace = predict_one(client, "qwen", QUESTION, rows, bm25, {"retry": True}, RUNTIME, "submission")
        self.assertTrue(answer["abstain"])
        self.assertEqual(client.count, 1)
        self.assertIsNone(trace["input_tokens"])
        self.assertFalse(trace["usage_verified"])

    def test_oversize_question_never_sent(self):
        class Client:
            pass
        question = {**QUESTION, "question": "я" * 10000}
        rows = [{"block_id": "b", "page": 1, "text": "Коши"}]
        bm25 = BM25Okapi([tokenize(r["text"]) for r in rows])
        answer, trace = predict_one(Client(), "qwen", question, rows, bm25, {}, RUNTIME, "submission")
        self.assertTrue(answer["abstain"])
        self.assertEqual(trace["llm_calls"], 0)
        self.assertIn("request_skipped_budget_preflight", trace["decisions"])
        self.assertEqual(trace["failure_kind"], "validation_or_budget_failure")


if __name__ == "__main__":
    unittest.main()
