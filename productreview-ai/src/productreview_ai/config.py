"""Configuration loading and project paths."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

try:  # optional
    import os as _os

    from dotenv import load_dotenv

    if _os.getenv("PRAI_NO_DOTENV") != "1":  # tests set this so real API keys are never used
        load_dotenv()
except Exception:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MEMORY_DIR = DATA_DIR / "memory"
GOLD_DIR = DATA_DIR / "gold"
REPORTS_DIR = ROOT / "reports"
PROMPTS_DIR = Path(__file__).resolve().parent / "intelligence" / "prompts"

for _d in (RAW_DIR, PROCESSED_DIR, MEMORY_DIR, REPORTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


@dataclass
class Settings:
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def our_product(self) -> str:
        return self.raw["project"]["our_product"]

    @property
    def products(self) -> list[dict]:
        return self.raw.get("products", [])

    @property
    def product_names(self) -> list[str]:
        return [p["name"] for p in self.products]

    @property
    def categories(self) -> dict[str, list[str]]:
        return self.raw["feedback_categories"]

    def section(self, name: str) -> dict:
        return self.raw.get(name, {})


@lru_cache(maxsize=1)
def get_settings(path: str | None = None) -> Settings:
    cfg_path = Path(path or os.getenv("PRAI_CONFIG", ROOT / "config" / "settings.yaml"))
    with open(cfg_path, encoding="utf-8") as fh:
        return Settings(yaml.safe_load(fh))
