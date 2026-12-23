#!/usr/bin/env python3
"""Lenient answer verification diagnostics (the official metric in score.py stays strict).

Strict: extract_answer / is_correct from score.py (number immediately after '####').
Lenient: additionally accepts fractions ('#### 1/2'), mixed/percent/LaTeX \\frac{a}{b},
'\\boxed{...}', and — if '####' is absent — falls back to the last number in the text.
Used only to quantify extraction/format false negatives, not for the reported official accuracy.
"""
import math
import re

from score import extract_answer, same_number, to_number

FRAC_RE = re.compile(r"(-?\d+)\s*/\s*(\d+)")
LATEX_FRAC_RE = re.compile(r"\\frac\s*\{\s*(-?\d+)\s*\}\s*\{\s*(\d+)\s*\}")
BOXED_RE = re.compile(r"\\boxed\s*\{\s*([^}]+)\}")
NUM_RE = re.compile(r"-?\s*\$?\s*-?\s*(\d[\d,]*(?:\.\d+)?|\.\d+)")


def _parse_value(s):
    if s is None:
        return None
    s = str(s).strip().replace(",", "").replace("$", "").replace("%", "").strip()
    if not s:
        return None
    m = LATEX_FRAC_RE.search(s)
    if m:
        den = float(m.group(2))
        return float(m.group(1)) / den if den else None
    m = FRAC_RE.search(s)
    if m and "####" not in s:
        den = float(m.group(2))
        return float(m.group(1)) / den if den else None
    m = NUM_RE.search(s)
    if m:
        x = to_number(m.group(1))
        if x is not None and "%" in s:
            x = x / 100.0
        return x
    return None


def lenient_extract(text):
    """Return a float answer or None; see module docstring for the relaxed rules."""
    if not isinstance(text, str):
        return None
    # 1) anything after the first '####': parse numbers, fractions, percentages
    m = re.search(r"####\s*(.+)", text)
    if m:
        tail = m.group(1).strip()
        # fraction directly after #### (allow $ and sign)
        fm = re.search(r"(-?\s*\$?\s*-?\s*\d+)\s*/\s*(\d+)", tail)
        if fm:
            try:
                val = float(fm.group(1).replace("$", "").replace(" ", "")) / float(fm.group(2))
                return val
            except (ValueError, ZeroDivisionError):
                pass
        lm = LATEX_FRAC_RE.search(tail)
        if lm:
            try:
                return float(lm.group(1)) / float(lm.group(2))
            except (ValueError, ZeroDivisionError):
                pass
        bm = BOXED_RE.search(tail)
        if bm:
            v = _parse_value(bm.group(1))
            if v is not None:
                return v
        # Find first number in the first line after #### (strict-like but handles '1/2', '$', '%')
        first_line = tail.split("\n")[0]
        pm = re.match(r"\s*\$?\s*(-?)\s*\$?\s*(-?)\s*(\d[\d,]*(?:\.\d+)?|\.\d+)\s*(/\s*\d+)?\s*(%)?", first_line)
        if pm:
            try:
                x = float(pm.group(3).replace(",", ""))
                sign = -1.0 if (pm.group(1) or pm.group(2)) else 1.0
                x *= sign
                if pm.group(4):
                    den = float(pm.group(4).split("/")[1])
                    if den:
                        x /= den
                if pm.group(5):
                    x /= 100.0
                return x
            except ValueError:
                pass
    # 2) \boxed{...} anywhere
    bm = BOXED_RE.search(text)
    if bm:
        v = _parse_value(bm.group(1))
        if v is not None:
            return v
    # 3) fallback: last number in the text
    matches = NUM_RE.findall(text)
    if matches:
        x = to_number(matches[-1])
        if x is not None:
            return x
    return None


def lenient_correct(text, reference_answer):
    got = lenient_extract(text)
    ref = to_number(str(reference_answer).replace(",", "").replace("$", ""))
    if got is None or ref is None:
        return False
    return abs(got - ref) <= 1e-4 * max(1.0, abs(ref))


def strict_and_lenient(text, ref):
    """Return (strict, lenient, strict_extract, lenient_extract)."""
    se = extract_answer(text)
    strict = same_number(se, ref)
    le = lenient_extract(text)
    len_rec = False
    r = to_number(str(ref).replace(",", "").replace("$", ""))
    if le is not None and r is not None:
        len_rec = abs(le - r) <= 1e-4 * max(1.0, abs(r))
    return strict, len_rec, se, le
