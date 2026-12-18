"""Theme statistics and persistent / resolved / emerging trend classification.

Status vocabulary (for one product, one period, one aspect):

    baseline    an issue in the first analysed period (no history to compare yet)
    emerging    an issue now that was never an issue in memory
    persistent  an issue now and in the previous period, roughly same intensity
    worsening   an issue now and before, negative-mention rate up >= worsening_ratio
    improving   still present but negative rate down <= improving_ratio, or no longer
                an issue while complaints remain above the resolved level
    resolved    was an issue before; negative rate now below ``resolved_rate``
    recurring   an issue again after having been resolved
    strength    mostly positive and frequently mentioned
    neutral     anything else
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

ISSUE_STATUSES = {"baseline", "emerging", "persistent", "worsening", "recurring"}


@dataclass
class TrendConfig:
    issue_negative_share: float = 0.45
    min_mentions: int = 5
    min_issue_rate: float = 0.03
    worsening_ratio: float = 1.25
    improving_ratio: float = 0.75
    min_rate_change: float = 0.04
    resolved_rate: float = 0.04
    strength_positive_share: float = 0.6

    @classmethod
    def from_dict(cls, d: dict) -> "TrendConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def theme_stats(reviews: pd.DataFrame, mentions: pd.DataFrame, product: str, period: str, cfg: TrendConfig,
                n_quotes: int = 3) -> dict[str, dict]:
    r = reviews[(reviews["product"] == product) & (reviews["period"] == period)]
    m = mentions[(mentions["product"] == product) & (mentions["period"] == period)]
    n_reviews = max(len(r), 1)
    out: dict[str, dict] = {}
    for aspect, g in m.groupby("aspect"):
        per_review = g.groupby("review_id")["sentiment"].mean()  # one vote per review
        n = len(per_review)
        neg = int((per_review < -0.05).sum())
        pos = int((per_review > 0.05).sum())
        neg_quotes = g[g["label"] == "negative"].drop_duplicates("sentence").sort_values("sentiment")["sentence"].head(n_quotes).tolist()
        pos_quotes = g[g["label"] == "positive"].drop_duplicates("sentence").sort_values("sentiment", ascending=False)["sentence"].head(n_quotes).tolist()
        out[aspect] = {
            "mentions": n,
            "mention_rate": round(n / n_reviews, 4),
            "neg_mentions": neg,
            "neg_share": round(neg / n, 4) if n else 0.0,
            "pos_share": round(pos / n, 4) if n else 0.0,
            "neg_rate": round(neg / n_reviews, 4),
            "avg_sentiment": round(float(per_review.mean()), 4),
            "is_issue": bool(n >= cfg.min_mentions and neg / n >= cfg.issue_negative_share and neg / n_reviews >= cfg.min_issue_rate),
            "negative_examples": neg_quotes,
            "positive_examples": pos_quotes,
        }
    return out


def classify(current: dict, history: list[dict], cfg: TrendConfig, first_run: bool = False) -> tuple[str, str]:
    """Return (status, short rationale). ``history`` is sorted oldest -> newest.

    ``first_run`` is True when memory holds nothing yet for this product.
    """
    prev = history[-1] if history else None
    ever_issue = any(h.get("is_issue") for h in history)
    was_resolved = any(h.get("status") == "resolved" for h in history)
    neg_rate = current.get("neg_rate", 0.0)

    if ever_issue and neg_rate <= cfg.resolved_rate:
        peak = max(h.get("neg_rate", 0) for h in history)
        return "resolved", f"negative-mention rate fell to {neg_rate:.1%} of reviews (peak {peak:.1%})"

    if current.get("is_issue"):
        if first_run:
            return "baseline", f"issue in first analysed period ({current['neg_share']:.0%} of {current['mentions']} mentions negative)"
        if not ever_issue:
            return "emerging", f"first time flagged as an issue ({current['neg_share']:.0%} of {current['mentions']} mentions negative)"
        if prev and not prev.get("is_issue") and was_resolved:
            return "recurring", "issue returned after previously being resolved"
        recent = [h.get("neg_rate", 0) for h in history[-2:]]  # smooth over last two periods
        ref = sum(recent) / len(recent) if recent else 0
        if ref > 0:
            ratio = neg_rate / ref
            big_change = abs(neg_rate - ref) >= cfg.min_rate_change
            if ratio >= cfg.worsening_ratio and big_change:
                return "worsening", f"negative-mention rate up {ratio - 1:.0%} vs recent average ({ref:.1%} -> {neg_rate:.1%})"
            if ratio <= cfg.improving_ratio and big_change:
                return "improving", f"negative-mention rate down {1 - ratio:.0%} vs recent average ({ref:.1%} -> {neg_rate:.1%}) but still an issue"
        return "persistent", f"issue in {sum(h.get('is_issue', False) for h in history) + 1} periods; rate {neg_rate:.1%} of reviews"

    if ever_issue:
        return "improving", f"no longer above issue threshold; negative rate {neg_rate:.1%} of reviews"

    if current.get("mentions", 0) >= cfg.min_mentions and current.get("pos_share", 0) >= cfg.strength_positive_share:
        return "strength", f"{current['pos_share']:.0%} of {current['mentions']} mentions positive"
    return "neutral", "mixed or low-volume feedback"


def missing_themes(known: list[str], current: dict[str, dict]) -> list[str]:
    """Aspects in memory that received zero mentions this period (count as resolved if they were issues)."""
    return [a for a in known if a not in current]
