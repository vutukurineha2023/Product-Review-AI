"""Heuristic fallback: split scraped markdown into individual reviews.

Firecrawl's JSON extraction is the primary path; this parser is used when a page
returns markdown only (e.g. extraction disabled or quota exhausted).
"""
from __future__ import annotations

import re

from .schema import Review

_STAR_PATTERNS = [
    re.compile(r"(\d(?:\.\d)?)\s*(?:out of|/)\s*5\s*stars?", re.I),
    re.compile(r"rated\s*(\d(?:\.\d)?)", re.I),
    re.compile(r"^(★{1,5})", re.M),
]
_DATE = re.compile(r"(20\d{2}-\d{2}-\d{2})|((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.? \d{1,2},? 20\d{2})")
_SPLIT = re.compile(r"\n(?=#{2,4} )|\n-{3,}\n|\n\*{3,}\n|\n(?=\d(?:\.\d)? out of 5 stars)")

_MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


def _rating(block: str) -> float | None:
    for pat in _STAR_PATTERNS:
        m = pat.search(block)
        if m:
            g = m.group(1)
            return float(len(g)) if g.startswith("★") else float(g)
    return None


def _date(block: str) -> str:
    m = _DATE.search(block)
    if not m:
        return ""
    if m.group(1):
        return m.group(1)
    parts = re.split(r"[ ,.]+", m.group(2).strip())
    try:
        mon = _MONTHS[parts[0][:3].lower()]
        return f"{int(parts[2]):04d}-{mon:02d}-{int(parts[1]):02d}"
    except (KeyError, ValueError, IndexError):
        return ""


def parse_reviews_from_markdown(md: str, product: str, source: str = "web", url: str = "") -> list[Review]:
    reviews: list[Review] = []
    for block in _SPLIT.split(md):
        lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
        if not lines:
            continue
        title = lines[0].lstrip("#").strip() if lines[0].startswith("#") else ""
        body_lines = [ln for ln in lines[1 if title else 0:] if not _is_boilerplate(ln)]
        text = " ".join(body_lines).strip()
        if len(text) < 40 or len(text) > 5000:
            continue
        if _rating(block) is None and not _date(block):  # not review-shaped: likely page copy
            continue
        reviews.append(Review(product=product, text=text, title=title, rating=_rating(block),
                              review_date=_date(block), source=source, source_url=url))
    return reviews


def _is_boilerplate(line: str) -> bool:
    low = line.lower()
    return any(k in low for k in ("helpful", "report abuse", "verified purchase", "out of 5 stars", "see more reviews", "sign in")) or low.startswith("[")
