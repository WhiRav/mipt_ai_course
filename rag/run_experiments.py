"""Run the five approved configurations with immutable inputs and fixed runtime."""

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

from evaluate import evaluate
from rag_core import by_id, load_config, read_jsonl


VARIANTS = [
    ("no_context", {"mode": "no_context", "option_aware": False, "neighbors": False, "retry": False}),
    ("baseline", {"option_aware": False, "neighbors": False, "retry": False,
                  "query_expansion": False, "prompt_profile": "reference_v1",
                  "top_k": 5, "context_bytes": 4000, "block_chars": 1000}),
    ("final", {}),
    ("ablation_no_options", {"option_aware": False}),
    ("ablation_no_neighbors", {"neighbors": False}),
]
FIELDS = "name,answer_accuracy,Q,mean_input_tokens,mean_output_tokens,mean_llm_calls,mean_cost,median_latency_ms".split(",")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", default="artifacts/index")
    parser.add_argument("--output-dir", default="artifacts/experiments")
    parser.add_argument("--results-dir", help="Summary CSV and final dev outputs (default: output-dir)")
    parser.add_argument("--resume", action="store_true", help="Reuse completed immutable outputs and append only missing question IDs")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    output = Path(args.output_dir).resolve()
    results_dir = Path(args.results_dir).resolve() if args.results_dir else output
    results_dir.mkdir(parents=True, exist_ok=True)
    targets = [results_dir / name for name in ("experiments.csv", "dev_answers.jsonl", "dev_trace.jsonl")]
    if any(path.exists() for path in targets):
        raise FileExistsError("Use a new results directory; summary outputs already exist")
    output.mkdir(parents=True, exist_ok=True)
    base, _ = load_config(root / "config.json")
    questions, gold = read_jsonl(root / "dev_questions.jsonl"), read_jsonl(root / "dev_gold.jsonl")
    corpus_ids = set(by_id(read_jsonl(Path(args.index).resolve() / "blocks.jsonl"), "block_id"))
    results = []
    for name, changes in VARIANTS:
        directory = output / name
        directory.mkdir(exist_ok=True)
        config = {**base, **changes, "runtime": str(root / "runtime.json")}
        config_path = directory / "config.json"
        if config_path.exists():
            if not args.resume or json.loads(config_path.read_text()) != config:
                raise FileExistsError("Use a fresh experiment directory or --resume with identical configs")
        else:
            config_path.write_text(json.dumps(config, indent=2) + "\n")
        completed = []
        existing_answers = directory / "answers.jsonl"
        existing_trace = directory / "trace.jsonl"
        if args.resume and existing_answers.exists() and existing_trace.exists():
            previous_answers = read_jsonl(existing_answers)
            previous_traces = read_jsonl(existing_trace)
            completed = list(by_id(previous_answers))
            if set(completed) != set(by_id(previous_traces)):
                raise ValueError("Partial answer/trace ID mismatch; inspect before resuming")
        remaining = [q for q in questions if q["id"] not in completed]
        questions_path = root / "dev_questions.jsonl"
        answers_path, trace_path = existing_answers, existing_trace
        if completed and remaining:
            from rag_core import write_jsonl
            questions_path = directory / "remaining_questions.jsonl"
            write_jsonl(questions_path, remaining)
            answers_path = directory / "remaining_answers.jsonl"
            trace_path = directory / "remaining_trace.jsonl"
        command = [sys.executable, str(root / "predict.py"), "--index", str(Path(args.index).resolve()),
                   "--questions", str(questions_path), "--output", str(answers_path),
                   "--trace", str(trace_path), "--config", str(config_path)]
        print(f"Running {name}", flush=True)
        if remaining:
            with (directory / "stderr.log").open("a") as stderr:
                subprocess.run(command, check=True, stderr=stderr)
            if completed:
                # Append new questions only: no cross-question answer cache.
                with existing_answers.open("a") as stream:
                    stream.write(answers_path.read_text())
                with existing_trace.open("a") as stream:
                    stream.write(trace_path.read_text())
        metrics = evaluate(questions, gold, read_jsonl(directory / "answers.jsonl"),
                           read_jsonl(directory / "trace.jsonl"), corpus_ids, name == "no_context")
        (directory / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
        if metrics["format_errors"]:
            raise RuntimeError(f"Invalid run {name}; see metrics.json")
        results.append({"name": name, **{field: metrics[field] for field in FIELDS[1:]}})
        print(json.dumps(results[-1]), flush=True)
    csv_path = results_dir / "experiments.csv"
    if csv_path.exists():
        raise FileExistsError("experiments.csv already exists")
    with csv_path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    for source, target in (("answers.jsonl", "dev_answers.jsonl"), ("trace.jsonl", "dev_trace.jsonl")):
        if (results_dir / target).exists():
            raise FileExistsError(target)
        shutil.copyfile(output / "final" / source, results_dir / target)


if __name__ == "__main__":
    main()
