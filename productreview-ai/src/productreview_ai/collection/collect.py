"""Collection entry point: Firecrawl (live) or synthetic sample data."""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

from ..config import GOLD_DIR, RAW_DIR, get_settings
from .schema import Review

log = logging.getLogger(__name__)


def save_jsonl(reviews: list[Review], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for r in reviews:
            fh.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")
    return path


def collect_live(use_search: bool = True) -> Path:
    from .firecrawl_client import FirecrawlCollector

    cfg = get_settings()
    fc = FirecrawlCollector()
    reviews: list[Review] = []
    for p in cfg.products:
        reviews += fc.collect_product(p, use_search=use_search)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = save_jsonl(reviews, RAW_DIR / f"firecrawl_{stamp}.jsonl")
    log.info("Saved %d live reviews to %s", len(reviews), path)
    return path


def collect_sample(seed: int = 42) -> Path:
    from .sample_data import generate, gold_labels

    reviews = generate(seed)
    for old in RAW_DIR.glob("sample_*.jsonl"):
        old.unlink()
    path = save_jsonl(reviews, RAW_DIR / "sample_reviews.jsonl")
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    with open(GOLD_DIR / "generator_labels.jsonl", "w") as fh:
        for row in gold_labels(reviews):
            fh.write(json.dumps(row) + "\n")
    log.info("Saved %d synthetic reviews to %s", len(reviews), path)
    return path
