"""Build a self-contained CPU BM25 index; no network or LLM calls."""

import argparse
import hashlib
import json
import pickle
import platform
import resource
import time
from pathlib import Path

from rank_bm25 import BM25Okapi

from rag_core import load_config, read_jsonl, tokenize, validate_corpus, write_jsonl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    started = time.perf_counter()
    config, _ = load_config(args.config)
    rows = read_jsonl(args.corpus)
    validate_corpus(rows)
    if not rows:
        raise ValueError("Empty corpus")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    targets = [output / name for name in ("bm25.pkl", "blocks.jsonl", "block_ids.json", "manifest.json")]
    if any(path.exists() for path in targets):
        raise FileExistsError("Use a fresh index directory; existing artifacts are preserved")
    model = BM25Okapi([tokenize(r["text"]) for r in rows],
                      k1=config.get("bm25_k1", 1.5), b=config.get("bm25_b", 0.75))
    with targets[0].open("wb") as stream:
        pickle.dump(model, stream, protocol=4)
    write_jsonl(targets[1], rows)
    targets[2].write_text(json.dumps([r["block_id"] for r in rows]), encoding="utf-8")
    manifest = {"schema_version": 1, "blocks": len(rows),
                "corpus_sha256": hashlib.sha256(Path(args.corpus).read_bytes()).hexdigest(),
                "build_elapsed_ms": (time.perf_counter() - started) * 1000,
                "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "platform": platform.platform(), "python": platform.python_version(),
                "processor": platform.processor(), "llm_calls": 0,
                "tokenization": "lowercase, dehyphenate linebreaks, Unicode word splitting; no stemming",
                "bm25_k1": config.get("bm25_k1", 1.5), "bm25_b": config.get("bm25_b", 0.75)}
    manifest["artifact_bytes_excluding_manifest"] = sum(p.stat().st_size for p in targets[:3])
    targets[3].write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
