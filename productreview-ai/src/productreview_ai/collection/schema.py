"""Common review record used across the pipeline."""
from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone


@dataclass
class Review:
    product: str
    text: str
    source: str = "unknown"
    source_url: str = ""
    title: str = ""
    author: str = ""
    rating: float | None = None          # 1-5 stars when available
    review_date: str = ""                 # ISO date (YYYY-MM-DD)
    collected_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    is_synthetic: bool = False
    review_id: str = ""

    def __post_init__(self) -> None:
        if not self.review_id:
            key = f"{self.product}|{self.source}|{self.author}|{self.review_date}|{self.text[:200]}"
            self.review_id = hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict:
        return asdict(self)
