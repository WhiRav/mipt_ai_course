"""Build a deterministic corpus from repaired PDF pages, without historical inputs."""

import argparse
import json
import re
from pathlib import Path


def build(pages):
    rows = []
    for page in pages:
        section = page.get("section", "unknown")
        paragraphs = re.split(r"\n\s*\n", page["text"])
        groups = []
        pending, start = [], 0
        for ordinal, para in enumerate(paragraphs):
            para = para.strip()
            if not para:
                continue
            boundary = bool(re.match(r"^(Теорема|Определение|Лемма|Следствие|Замечание|Доказательство|§)\b", para))
            size = sum(len(p) + 2 for p in pending)
            prose = len(re.findall(r"[а-яёА-ЯЁ]{3,}", para)) >= 8
            if pending and (boundary or (size >= 650 and prose) or size + len(para) > 2200):
                groups.append((start, "\n".join(pending)))
                pending = []
            if not pending:
                start = ordinal
            pending.append(para)
        if pending:
            groups.append((start, "\n".join(pending)))
        for ordinal, para in groups:
            row = {"block_id": f"b_{page['page']:04d}_{ordinal:03d}",
                   "page": page["page"], "section": section, "text": para}
            rows.append(row)
    assert len({r["block_id"] for r in rows}) == len(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", default="raw_pages.jsonl")
    parser.add_argument("--output", default="corpus.jsonl")
    args = parser.parse_args()
    pages = [json.loads(s) for s in Path(args.pages).read_text().splitlines()]
    if Path(args.output).exists():
        raise FileExistsError("Use a new output path; existing corpus is preserved")
    rows = build(pages)
    with open(args.output, "w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} deterministic source blocks")


if __name__ == "__main__":
    main()
