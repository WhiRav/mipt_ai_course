"""Index portability/network prohibition integration regression."""

import json
import os
from pathlib import Path
import runpy
import socket
import sys
import tempfile
import threading
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import unittest
from unittest.mock import patch


class TestPortability(unittest.TestCase):
    def test_build_from_other_directory_without_network(self):
        root = Path(__file__).resolve().parents[1]
        old_cwd = Path.cwd()
        with tempfile.TemporaryDirectory(prefix="rag-portability-", dir="/tmp/opencode") as directory:
            work = Path(directory)
            source = work / "different-corpus.jsonl"
            source.write_text(json.dumps({"block_id": "source_1", "page": 1,
                                          "section": "test", "text": "Теорема Коши"}) + "\n")
            output = work / "different-index"
            argv = [str(root / "build_index.py"), "--corpus", str(source),
                    "--output", str(output), "--config", str(root / "config.json")]
            try:
                os.chdir(work)
                with patch.object(sys, "argv", argv), patch.object(socket.socket, "connect", side_effect=AssertionError("Network forbidden during index build")):
                    runpy.run_path(str(root / "build_index.py"), run_name="__main__")
            finally:
                os.chdir(old_cwd)
            self.assertEqual(json.loads((output / "block_ids.json").read_text()), ["source_1"])
            self.assertEqual(json.loads((output / "manifest.json").read_text())["llm_calls"], 0)
            self.assertEqual({p.name for p in output.iterdir()}, {"bm25.pkl", "blocks.jsonl", "block_ids.json", "manifest.json"})

    def test_predict_external_endpoint_and_headers(self):
        root = Path(__file__).resolve().parents[1]
        received = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def respond(self, body):
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            def do_GET(self):
                assert self.path == "/v1/models"
                self.respond({"object": "list", "data": [{"id": "test-qwen", "object": "model", "created": 0, "owned_by": "test"}]})
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append((dict(self.headers), body))
                self.respond({"id": "test", "object": "chat.completion", "created": 0, "model": "test-qwen",
                              "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": json.dumps(
                                  {"answer_ids": ["D"], "abstain": False, "rationale": "Источник. D: да; C: нет; B: нет; A: нет.", "citations": ["test_b"]})}}],
                              "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}})
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory(prefix="rag-cli-", dir="/tmp/opencode") as directory:
                work = Path(directory)
                (work / "source.jsonl").write_text(json.dumps({"block_id": "test_b", "page": 1, "section": "test", "text": "Теорема Коши"}) + "\n")
                question = {"id": "different-id", "question": "Теорема?", "options": [{"id": key, "text": key} for key in "DCBA"]}
                (work / "questions.jsonl").write_text(json.dumps(question) + "\n")
                subprocess.run([sys.executable, str(root / "build_index.py"), "--corpus", str(work / "source.jsonl"),
                                "--output", str(work / "index"), "--config", str(root / "config.json")], check=True, cwd=work, capture_output=True)
                env = {**os.environ, "LLM_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1", "LLM_MODEL": "test-qwen",
                       "LLM_API_KEY": "test-key", "SUBMISSION_ID": "test-submission"}
                subprocess.run([sys.executable, str(root / "predict.py"), "--index", str(work / "index"),
                                "--questions", str(work / "questions.jsonl"), "--output", str(work / "answers.jsonl"),
                                "--trace", str(work / "trace.jsonl"), "--config", str(root / "config.json")],
                               check=True, cwd=work, env=env, capture_output=True)
                answer = json.loads((work / "answers.jsonl").read_text())
                self.assertEqual(answer["id"], "different-id")
                self.assertEqual(answer["answer_ids"], ["D"])
                trace = json.loads((work / "trace.jsonl").read_text())
                self.assertEqual(trace["input_tokens"], 100)
                self.assertEqual(len(received), 1)
                headers, body = received[0]
                headers = {key.lower(): value for key, value in headers.items()}
                self.assertEqual(headers["x-question-id"], "different-id")
                self.assertEqual(headers["x-submission-id"], "test-submission")
                self.assertEqual(body["temperature"], 0)
                self.assertEqual(body["top_p"], 1)
                self.assertEqual(body["max_tokens"], 1024)
                self.assertEqual(body["reasoning_effort"], "none")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_malformed_fence_retries_and_writes_every_question(self):
        root = Path(__file__).resolve().parents[1]
        received = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass
            def respond(self, body):
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            def do_GET(self):
                self.respond({"object": "list", "data": [{"id": "test-qwen"}]})
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append(body)
                number = len(received)
                raw = "```" if number == 1 else json.dumps(
                    {"answer_ids": ["D"], "abstain": False, "rationale": "Источник. D: да; C: нет; B: нет; A: нет.", "citations": ["test_b"]})
                self.respond({"id": str(number), "object": "chat.completion", "created": 0, "model": "test-qwen",
                              "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": raw}}],
                              "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}})
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory(prefix="rag-malformed-", dir="/tmp/opencode") as directory:
                work = Path(directory)
                (work / "source.jsonl").write_text(json.dumps({"block_id": "test_b", "page": 1, "section": "test", "text": "Теорема Коши"}) + "\n")
                question = {"id": "q", "question": "Теорема?", "options": [{"id": key, "text": key} for key in "DCBA"]}
                (work / "questions.jsonl").write_text(json.dumps(question) + "\n" + json.dumps({**question, "id": "q2"}) + "\n")
                subprocess.run([sys.executable, str(root / "build_index.py"), "--corpus", str(work / "source.jsonl"), "--output", str(work / "index"), "--config", str(root / "config.json")], check=True, cwd=work, capture_output=True)
                env = {**os.environ, "LLM_BASE_URL": f"http://127.0.0.1:{server.server_port}/v1", "LLM_MODEL": "test-qwen", "LLM_API_KEY": "test"}
                completed = subprocess.run([sys.executable, str(root / "predict.py"), "--index", str(work / "index"), "--questions", str(work / "questions.jsonl"), "--output", str(work / "answers.jsonl"), "--trace", str(work / "trace.jsonl"), "--config", str(root / "config.json")], cwd=work, env=env, capture_output=True, text=True)
                self.assertEqual(completed.returncode, 0, completed.stderr)
                answers = [json.loads(line) for line in (work / "answers.jsonl").read_text().splitlines()]
                traces = [json.loads(line) for line in (work / "trace.jsonl").read_text().splitlines()]
                self.assertEqual(len(answers), 2)
                self.assertEqual([trace["llm_calls"] for trace in traces], [2, 1])
                self.assertEqual(len(received), 3)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)

    def test_experiment_runner_uses_external_index_and_output_directory(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix="rag-runner-", dir="/tmp/opencode") as directory:
            work = Path(directory)
            index = work / "index"
            index.mkdir()
            (index / "blocks.jsonl").write_text(json.dumps({"block_id": "external_b"}) + "\n")
            output = work / "results"
            def fake_predict(command, **kwargs):
                for flag in ("--output", "--trace"):
                    Path(command[command.index(flag) + 1]).write_text("")
            metrics = {key: 0 for key in ("answer_accuracy", "Q", "mean_input_tokens", "mean_output_tokens", "mean_llm_calls", "mean_cost", "median_latency_ms")}
            metrics["format_errors"] = []
            args = [str(root / "run_experiments.py"), "--index", str(index), "--output-dir", str(output)]
            with patch.object(sys, "argv", args), patch("subprocess.run", side_effect=fake_predict), patch("evaluate.evaluate", return_value=metrics) as evaluator:
                runpy.run_path(str(root / "run_experiments.py"), run_name="__main__")
            self.assertEqual(evaluator.call_count, 5)
            for call in evaluator.call_args_list:
                self.assertEqual(call.args[4], {"external_b"})
            for name in ("experiments.csv", "dev_answers.jsonl", "dev_trace.jsonl"):
                self.assertTrue((output / name).exists())


if __name__ == "__main__":
    unittest.main()
