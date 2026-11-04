"""Print an assignment-compatible request without contacting the model."""

import json
import os

from rag_core import load_config, read_jsonl
from predict import messages_for


def main():
    config, runtime = load_config("config.json")
    question = read_jsonl("dev_questions.jsonl")[0]
    messages, _ = messages_for(question, [], config)
    body = {"model": os.getenv("LLM_MODEL", runtime["model"]["name"]),
            "messages": messages, **runtime["model"]["sampling"],
            "response_format": {"type": "json_object"}, "reasoning_effort": "none"}
    print(json.dumps({"url": os.getenv("LLM_BASE_URL", runtime["api"]["base_url"]).rstrip("/") + "/chat/completions",
                      "headers": {"X-Question-ID": question["id"],
                                  "X-Submission-ID": os.getenv("SUBMISSION_ID", "tfkp-local-development")},
                      "body": body}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
