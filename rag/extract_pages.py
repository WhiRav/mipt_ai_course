# extract_pages.py
"""
Extract text from lecture.pdf page-by-page into raw_pages.jsonl.

Handles the common mojibake pattern where CP1251 Cyrillic was decoded as
Latin-1/CP1252 and then re-encoded as UTF-8. Example:
    "Â ÷àñòíîñòè"  ->  "В частности"

Usage:
    python extract_pages.py --pdf lecture.pdf --check-only
    python extract_pages.py --pdf lecture.pdf --output raw_pages.jsonl
"""

import argparse
import json
import sys

import pymupdf


# ---------------------------------------------------------------------------
# Encoding repair
# ---------------------------------------------------------------------------

# Latin-1 letters in 0xC0-0xFF that appear when Cyrillic is misdecoded.
# A Russian math textbook never legitimately uses these as prose, so any
# significant fraction of them signals mojibake.
_LATIN1_HIGH = set(chr(c) for c in range(0xC0, 0x100))
# Also catch the few 0x80-0xBF symbols that show up (e.g. „, ", ´)
_LATIN1_MID = set(chr(c) for c in range(0x80, 0xC0))


def _cyrillic_ratio(text: str) -> float:
    if not text:
        return 0.0
    return sum(1 for ch in text if "\u0400" <= ch <= "\u04FF") / len(text)


def _latin1_high_ratio(text: str) -> float:
    if not text:
        return 0.0
    hits = sum(1 for ch in text if ch in _LATIN1_HIGH)
    return hits / len(text)


def looks_like_mojibake(text: str) -> bool:
    """
    Decide whether a block is mojibake.

    Strategy:
      - If the block is mostly Cyrillic already, leave it alone.
      - If a large fraction of characters are Latin-1 high bytes, repair it.
      - If the block has no Cyrillic at all and contains many Latin-1 high
        bytes, repair it (pure mojibake).
    """
    if not text:
        return False

    cyr = _cyrillic_ratio(text)
    lat = _latin1_high_ratio(text)

    # Already correct Cyrillic
    if cyr > 0.30:
        return False

    # Mixed block: repair only if mojibake chars dominate the Latin part
    if cyr > 0.0:
        return lat > 0.15

    # No Cyrillic at all: assume mojibake if there are many high bytes
    return lat > 0.05


def repair_mojibake(text: str) -> str:
    """
    Reverse: utf-8 text -> latin-1 bytes -> cp1251 decode.
    Falls back to cp1252 if latin-1 fails.
    """
    if not looks_like_mojibake(text):
        return text

    # PDF blocks mix misdecoded prose with genuine Unicode math. Repair only
    # representable runs, leaving Greek letters, operators and Cyrillic intact.
    import re

    def repair_run(match):
        run = match.group()
        for encoding in ("latin-1", "cp1252"):
            try:
                return run.encode(encoding).decode("cp1251")
            except (UnicodeEncodeError, UnicodeDecodeError):
                continue
        return run

    partial = re.sub(r"[\u0080-\u00ff\u2018-\u201e]+", repair_run, text)
    if _cyrillic_ratio(partial) > _cyrillic_ratio(text):
        return partial.replace("\x16", "—")

    for enc_in in ("latin-1", "cp1252"):
        try:
            fixed = text.encode(enc_in).decode("cp1251")
            # Sanity check: the repaired text should contain Cyrillic
            if _cyrillic_ratio(fixed) > 0.10:
                return fixed
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue

    return text


def is_residual_mojibake(text: str) -> bool:
    """True if the block still looks like unrepaired mojibake."""
    if not text:
        return False
    if _cyrillic_ratio(text) > 0.10:
        return False
    return _latin1_high_ratio(text) > 0.30


# ---------------------------------------------------------------------------
# PDF extraction
# ---------------------------------------------------------------------------

def extract_pdf(pdf_path: str) -> tuple[list[dict], int]:
    """
    Returns (pages, dropped_blocks).
    Each page includes PDF-outline section metadata (page-granularity).
    """
    doc = pymupdf.open(pdf_path)
    pages = []
    dropped = 0
    outline = doc.get_toc()

    for page_index in range(doc.page_count):
        page = doc.load_page(page_index)

        # "blocks" -> paragraph-level chunks:
        #   (x0, y0, x1, y1, text, block_no, block_type)
        # block_type 0 = text, 1 = image
        raw_blocks = page.get_text("rawdict")["blocks"]
        bars = []
        for drawing in page.get_drawings():
            for item in drawing["items"]:
                if item[0] == "l":
                    a, b = item[1:]
                    if abs(a.y - b.y) < .2 and 2 <= abs(a.x - b.x) <= 20:
                        bars.append((min(a.x, b.x), max(a.x, b.x), a.y))

        text_parts = []
        for block in raw_blocks:
            if block["type"] != 0:
                continue
            lines = []
            for line in block["lines"]:
                chars = []
                for span in line["spans"]:
                    for char in span["chars"]:
                        text = char["c"]
                        x0, y0, x1, y1 = char["bbox"]
                        # TeX conjugation bars are vector strokes, absent from
                        # get_text(). Match a narrow stroke over the glyph, not
                        # the longer fraction rule below a numerator.
                        if text in "zZwW" and any(
                                abs(left - x0) < 1 and abs(right - x1) < 1.5
                                and 0 <= y - y0 <= 3.5 for left, right, y in bars):
                            text += "\u0304"
                        chars.append(text)
                lines.append("".join(chars))
            chunk = "\n".join(lines).strip()
            if not chunk:
                continue

            fixed = repair_mojibake(chunk)

            if is_residual_mojibake(fixed):
                # Preserve evidence even when repair is uncertain. Diagnostics
                # count unresolved blocks, not silently discarded source text.
                dropped += 1

            text_parts.append(fixed)

        pages.append({
            "page": page_index + 1,   # 1-based, per assignment
            "text": "\n\n".join(text_parts),
            "section": next((title.strip() for _, title, start in reversed(outline)
                             if 0 < start <= page_index + 1), "unknown"),
        })

    return pages, dropped


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract lecture.pdf to raw_pages.jsonl with mojibake repair"
    )
    parser.add_argument("--pdf", default="lecture.pdf", help="path to lecture.pdf")
    parser.add_argument("--output", default="raw_pages.jsonl", help="output JSONL")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="print the first 3 pages and exit without writing",
    )
    args = parser.parse_args()

    pages, dropped = extract_pdf(args.pdf)

    if not pages:
        print("ERROR: no pages extracted", file=sys.stderr)
        return 1

    print("=== Verification sample ===")
    for p in pages[:3]:
        preview = p["text"][:400].replace("\n", " ")
        print(f"--- page {p['page']} ---")
        print(preview)
        print()

    print(f"Pages extracted: {len(pages)}")
    print(f"Unresolved encoding blocks preserved: {dropped}")

    if args.check_only:
        return 0

    with open(args.output, "w", encoding="utf-8") as f:
        for p in pages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"Wrote {len(pages)} pages to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
