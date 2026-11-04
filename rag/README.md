# Доказательный RAG по ТФКП

**ФИО: Царёв М.С.**
**Группа: М05-607в**

requirements.txt pins direct and transitive dependencies as required by the assignment.

The corpus is deterministically rebuilt from lecture.pdf. No generated corpus,
raw pages, index, environment or model weights are shipped.

Use Python 3.11+ with requirements.txt dependencies already installed.
Scripts do not install packages or download model weights.

```bash
python /path/to/release/reproduce.py --output /path/to/new_rebuild
```

This creates corpus/index from PDF, verifies corpus SHA-256, regenerates dev/own
questions and gold, and validates recorded dev outputs. It makes no LLM calls.
The output directory must be new. It works from a different working directory.

To actually rerun five experiments and own predictions, first prepare the local
Qwen endpoint/revision/quantization from runtime.json, then:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LLM_BASE_URL=http://localhost:11434/v1
export LLM_MODEL=qwen3.5:4b
export LLM_API_KEY=ollama
export SUBMISSION_ID=your-submission-id
python /path/to/release/reproduce.py --output /path/to/new_full_run --run-llm
```

New measurements never overwrite the recorded evidence. Generation and timing
need not be bit-identical across endpoint runs even at temperature zero.
Experiment summaries are in experiments.csv and report.md. New run artifacts
are written only in the new output directory; bundled dev answers/traces remain
unchanged. Own predictions are not bundled.

Dev = 12 selected supplied QA examples (3/category), used for experiments.
Own = 8 additional authored questions (2/category), separate deliverable, not a
hidden test. Predictor inputs never contain gold or category metadata.

Exact assignment CLIs (after rebuilding a corpus, use new output paths):

```bash
python build_index.py --corpus /path/to/corpus.jsonl --output /path/to/new_index --config config.json
python predict.py --index /path/to/new_index --questions dev_questions.jsonl --output /path/to/new_answers.jsonl --trace /path/to/new_trace.jsonl --config config.json
python -m unittest discover -s tests -v
```

prepare_datasets.py uses tfkp_15_qa.md to regenerate the supplied dev examples.
example_request.py prints an example API request without contacting the model.

The .gitignore protects secrets, weights, environments and generated files.
Recorded dev outputs are included in this bundle but ignored for Git.
No credentials beyond the local Ollama placeholder are bundled.
