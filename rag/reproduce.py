"""Rebuild from PDF, optionally rerun five experiments, without overwriting evidence."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from evaluate import evaluate
from rag_core import read_jsonl
from run_experiments import FIELDS, VARIANTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="new directory for all generated files")
    parser.add_argument("--run-llm", action="store_true", help="rerun five experiments plus own predictions using existing local Qwen endpoint")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    def run(script, *arguments, cwd=None):
        subprocess.run([sys.executable, str(root / script), *map(str, arguments)], check=True, cwd=cwd or output)

    run("extract_pages.py", "--pdf", root / "lecture.pdf", "--output", output / "raw_pages.jsonl")
    corpus = output / "corpus.jsonl"
    run("build_corpus.py", "--pages", output / "raw_pages.jsonl", "--output", corpus)
    expected = json.loads((root / "corpus_manifest.json").read_text())["sha256"]
    actual = hashlib.sha256(corpus.read_bytes()).hexdigest()
    if actual != expected:
        raise RuntimeError(f"Corpus differs from recorded source: {actual} != {expected}")
    print("PASS: corpus matches original SHA-256", flush=True)
    datasets = output / "datasets"
    run("prepare_datasets.py", "--corpus", corpus, "--output-dir", datasets)
    for name in ("dev_questions.jsonl", "dev_gold.jsonl", "own_questions.jsonl", "own_gold.jsonl"):
        if (datasets / name).read_bytes() != (root / name).read_bytes():
            raise RuntimeError(f"Dataset regeneration differs: {name}")
    index = output / "index"
    run("build_index.py", "--corpus", corpus, "--output", index, "--config", root / "config.json")
    ids = {r["block_id"] for r in read_jsonl(corpus)}
    # Validate bundled results against the independently rebuilt corpus.
    for prefix in ("dev",):
        metrics = evaluate(read_jsonl(root / f"{prefix}_questions.jsonl"), read_jsonl(root / f"{prefix}_gold.jsonl"),
                           read_jsonl(root / f"{prefix}_answers.jsonl"), read_jsonl(root / f"{prefix}_trace.jsonl"), ids)
        (output / f"recorded_{prefix}_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        if metrics["format_errors"]:
            raise RuntimeError(f"Invalid bundled {prefix} outputs: {metrics['format_errors']}")
    if not args.run_llm:
        print("PASS: offline rebuild and recorded answer validation; no LLM calls")
        return
    results = []
    base = json.loads((root / "config.json").read_text())
    for name, changes in VARIANTS:
        directory = output / name
        directory.mkdir()
        config = {**base, **changes, "runtime": str(root / "runtime.json")}
        config_path = directory / "config.json"
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        run("predict.py", "--index", index, "--questions", root / "dev_questions.jsonl",
            "--output", directory / "answers.jsonl", "--trace", directory / "trace.jsonl", "--config", config_path)
        metrics = evaluate(read_jsonl(root / "dev_questions.jsonl"), read_jsonl(root / "dev_gold.jsonl"),
                           read_jsonl(directory / "answers.jsonl"), read_jsonl(directory / "trace.jsonl"), ids, name == "no_context")
        (directory / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        if metrics["format_errors"]:
            raise RuntimeError(f"Invalid run {name}; inspect metrics.json")
        results.append({"name": name, **{key: metrics[key] for key in FIELDS[1:]}})
    with (output / "experiments.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    for source, target in (("answers.jsonl", "dev_answers.jsonl"), ("trace.jsonl", "dev_trace.jsonl")):
        (output / target).write_bytes((output / "final" / source).read_bytes())
    run("predict.py", "--index", index, "--questions", root / "own_questions.jsonl",
        "--output", output / "own_answers.jsonl", "--trace", output / "own_trace.jsonl", "--config", root / "config.json")
    print("Completed fresh runs. Recorded release evidence has not been overwritten.")


if __name__ == "__main__":
    main()
