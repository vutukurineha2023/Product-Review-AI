"""Build the ProductReview AI product website (``web/index.html``).

The page is one self-contained HTML file: the analysed results, the NLP lexicon
and the taxonomy are embedded as JSON so it also works when opened directly from
disk or hosted as a static page. When served by ``web/server.py`` (Flask), the
live analyzer calls the real Python pipeline through ``/api/analyze`` instead of
the in-browser engine.
"""
from __future__ import annotations

import json
from pathlib import Path

from ..config import PROCESSED_DIR, REPORTS_DIR, ROOT, get_settings
from ..memory.memento import FeedbackMemory
from ..nlp import sentiment as S

WEB_DIR = ROOT / "web"
THEME_KEYS = ("mentions", "mention_rate", "neg_share", "pos_share", "neg_rate", "avg_sentiment", "is_issue", "status", "rationale")
REPORT_KEYS = ("overview", "executive_summary", "sentiment_direction", "provider", "top_issues", "resolved", "strengths",
               "emerging_risks", "questions_for_team")


def site_data() -> dict:
    from ..nlp.pipeline import load_processed

    cfg = get_settings()
    reviews, _ = load_processed(PROCESSED_DIR)
    index = json.loads((REPORTS_DIR / "index.json").read_text())
    reports: dict = {}
    for item in index["reports"]:
        r = json.loads((REPORTS_DIR / item["file"]).read_text())
        slim = {k: r.get(k) for k in REPORT_KEYS}
        slim["grounding"] = r.get("validation", {}).get("grounding_score")
        slim["themes"] = {a: {k: t.get(k) for k in THEME_KEYS} for a, t in r["themes"].items()}
        reports.setdefault(r["product"], {})[r["period"]] = slim
    counts = reviews.groupby(["product", "period", "sentiment_label"]).size().unstack(fill_value=0)
    sentiment: dict = {}
    for (prod, period), row in counts.iterrows():
        sentiment.setdefault(prod, {})[period] = {k: int(row.get(k, 0)) for k in ("positive", "neutral", "negative")}
    mem = FeedbackMemory.from_settings()
    ev_path, pr_path, comp_path = REPORTS_DIR / "evaluation.json", PROCESSED_DIR / "pipeline_report.json", REPORTS_DIR / "competitor_comparison.json"
    ev = json.loads(ev_path.read_text()) if ev_path.exists() else {}
    pr = json.loads(pr_path.read_text()) if pr_path.exists() else {}
    return {
        "own": cfg.our_product, "products": cfg.product_names, "periods": index["periods"],
        "synthetic": bool(reviews["is_synthetic"].astype(str).str.lower().eq("true").all()),
        "reports": reports, "sentiment": sentiment,
        "decisions": {p: mem.decisions(p) for p in cfg.product_names},
        "competitor": json.loads(comp_path.read_text()) if comp_path.exists() else {},
        "memory": mem.graph_summary(),
        "pipeline": {k: pr.get(k) for k in ("input_records", "removed_duplicates", "removed_too_short", "removed_non_english",
                                             "output_reviews", "aspect_mentions", "reviews_with_aspect")},
        "evaluation": {
            "trend_accuracy": ev.get("trends", {}).get("accuracy"), "trend_n": ev.get("trends", {}).get("n"),
            "aspect_f1_hand": ev.get("aspects", {}).get("vs_hand_labels", {}).get("micro", {}).get("f1"),
            "aspect_p_hand": ev.get("aspects", {}).get("vs_hand_labels", {}).get("micro", {}).get("precision"),
            "aspect_r_hand": ev.get("aspects", {}).get("vs_hand_labels", {}).get("micro", {}).get("recall"),
            "sent_hand_polar": ev.get("sentiment", {}).get("hand_labeled_polar", {}).get("accuracy"),
            "sent_ml_holdout": (ev.get("sentiment", {}).get("ml_model_holdout") or {}).get("accuracy"),
            "polarity_hand": ev.get("aspects", {}).get("aspect_polarity_accuracy_hand", {}).get("accuracy"),
            "grounding": ev.get("llm_outputs", {}).get("mean_grounding_score"),
            "memory_roundtrip": ev.get("memory", {}).get("roundtrip_accuracy"),
        },
        "nlp": {"lexicon": S.LEXICON, "phrases": S.PHRASES, "negations": sorted(S.NEGATIONS), "boosters": S.BOOSTERS,
                "dampeners": S.DAMPENERS, "categories": cfg.categories,
                "neg_threshold": cfg.section("nlp").get("negative_threshold", -0.05),
                "pos_threshold": cfg.section("nlp").get("positive_threshold", 0.05)},
        "trend_cfg": cfg.section("trends"),
    }


def build_site(api: bool = False) -> Path:
    html = render_site(api=api)
    out = WEB_DIR / "index.html"
    out.write_text(html, encoding="utf-8")
    return out


def render_site(api: bool = False) -> str:
    template = (WEB_DIR / "template.html").read_text(encoding="utf-8")
    data = json.dumps(site_data(), default=str, separators=(",", ":")).replace("</", "<\\/")
    return template.replace("/*__SITE_DATA__*/null", data).replace("/*__API__*/false", "true" if api else "false")
