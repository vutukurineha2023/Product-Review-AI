"""Feedback intelligence engine: NLP stats + Memento history + LLM -> insight reports."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from ..config import PROCESSED_DIR, PROMPTS_DIR, REPORTS_DIR, get_settings
from ..memory.memento import FeedbackMemory
from .llm import LLMError, get_llm
from .trends import ISSUE_STATUSES, TrendConfig, classify, theme_stats

log = logging.getLogger(__name__)
SEVERITY_ORDER = {"worsening": 0, "emerging": 1, "recurring": 1, "baseline": 2, "persistent": 2, "improving": 3}
VALID_STATUSES = ISSUE_STATUSES | {"improving", "resolved", "strength", "neutral"}


def _prompt(name: str) -> str:
    return (PROMPTS_DIR / name).read_text(encoding="utf-8")


def pretty(aspect: str) -> str:
    return aspect.replace("_", " ")


# ------------------------------------------------------------------ offline writers
def offline_theme_analysis(p: dict) -> dict:
    themes, ov = p["themes"], p["overview"]
    issues = sorted([(a, t) for a, t in themes.items() if t["status"] in ISSUE_STATUSES | {"improving"} and t["mentions"]],
                    key=lambda x: (SEVERITY_ORDER.get(x[1]["status"], 9), -x[1]["neg_rate"]))[:5]
    issues = sorted(issues, key=lambda x: -x[1]["neg_rate"] * (1.3 if x[1]["status"] in ("emerging", "worsening") else 1))
    decisions = p.get("decisions", [])

    def dec_for(a):
        ds = [d["decision"] + f" ({d['date']})" for d in decisions if d.get("aspect") == a]
        return ds[-1] if ds else None

    def ev(t):
        s = f"{t['mentions']} of {ov['n_reviews']} reviews ({t['mention_rate']:.0%}) mention it, {t['neg_share']:.0%} of mentions negative"
        if t["history"]:
            s += f"; negative rate {t['neg_rate']:.1%} vs {t['history'][-1]['neg_rate']:.1%} in {t['history'][-1]['period']}"
        return s + "."

    recs = {
        "emerging": "Open an investigation ticket this sprint; reproduce with the quoted scenarios and add telemetry.",
        "worsening": "Escalate to a release blocker; ship a fix or mitigation and track the weekly negative rate.",
        "persistent": "Plan a root-cause fix on the roadmap; set a target negative rate and review it next period.",
        "recurring": "Check for a regression in the latest release; compare with the change that originally fixed it.",
        "baseline": "Quantify impact (returns, ratings) and decide whether it belongs on the roadmap.",
        "improving": "Keep monitoring; confirm the fix reached all users before closing the issue.",
    }
    top = [{"aspect": a, "status": t["status"], "severity": "high" if t["neg_rate"] >= .15 else "medium" if t["neg_rate"] >= .06 else "low",
            "evidence": ev(t), "customer_voice": (t["negative_examples"] or [""])[0],
            "recommendation": f"{pretty(a).capitalize()}: {recs.get(t['status'], recs['persistent'])}", "related_decision": dec_for(a)}
           for a, t in issues]
    resolved = [{"aspect": a, "evidence": f"{t['rationale']}.", "related_decision": dec_for(a)}
                for a, t in themes.items() if t["status"] == "resolved"]
    strengths = sorted([(a, t) for a, t in themes.items() if t["status"] == "strength"], key=lambda x: -x[1]["mentions"])[:4]
    strengths = [{"aspect": a, "evidence": f"{t['mentions']} mentions, {t['pos_share']:.0%} positive.",
                  "customer_voice": (t["positive_examples"] or [""])[0]} for a, t in strengths]
    delta = ov.get("sentiment_change")
    direction = "stable" if delta is None or abs(delta) < 0.05 else "improving" if delta > 0 else "declining"
    lead = top[0] if top else None
    rating = f"avg rating {ov['avg_rating']:.2f}, " if ov.get("avg_rating") is not None else ""
    summary = (f"{p['product']} received {ov['n_reviews']} reviews in {p['period']} ({rating}"
               f"{ov['negative_share']:.0%} negative); sentiment is {direction}"
               + (f" ({delta:+.2f} vs previous period)." if delta is not None and abs(delta) >= 0.005 else "."))
    if lead:
        summary += f" The most pressing issue is {pretty(lead['aspect'])} ({lead['status']}): {lead['evidence']}"
    if resolved:
        summary += " Resolved since earlier periods: " + ", ".join(pretty(r["aspect"]) for r in resolved) + "."
    emerging = [f"{pretty(a)} is newly flagged: {t['rationale']}." for a, t in themes.items() if t["status"] == "emerging"]
    for topic in p.get("discovered_topics", {}).get("nmf_topics", []):
        if str(topic.get("label", "")).startswith("new_theme"):
            emerging.append(f"Unmapped topic in reviews ({', '.join(topic['top_terms'][:4])}) - consider adding a category.")
    return {"executive_summary": summary, "sentiment_direction": direction, "top_issues": top, "resolved": resolved,
            "strengths": strengths, "emerging_risks": emerging,
            "questions_for_team": [f"What changed in the product around {p['period']} that could explain the {pretty(i['aspect'])} trend?"
                                   for i in top if i["status"] in ("emerging", "worsening", "recurring")][:3]}


def offline_competitor(p: dict) -> dict:
    own, comp = p["product"], p["products"]
    aspects = sorted({a for s in comp.values() for a in s})
    adv, gaps, shared = [], [], []
    for a in aspects:
        have = {prod: s[a] for prod, s in comp.items() if a in s and s[a]["mentions"] >= 5}
        if len(have) < 2 or own not in have:
            continue
        ev = "; ".join(f"{k}: {v['neg_share']:.0%} negative of {v['mentions']}" for k, v in have.items())
        leader = min(have, key=lambda k: (have[k]["neg_share"], -have[k]["avg_sentiment"]))
        if all(v["neg_share"] >= .45 for v in have.values()):
            shared.append({"aspect": a, "evidence": ev})
        elif leader == own and min(v["neg_share"] for k, v in have.items() if k != own) - have[own]["neg_share"] > .1:
            adv.append({"aspect": a, "evidence": ev})
        elif leader != own and have[own]["neg_share"] - have[leader]["neg_share"] > .1:
            gaps.append({"aspect": a, "leader": leader, "evidence": ev,
                         "what_customers_praise": (have[leader].get("positive_examples") or [None])[0]})
    summary = (f"{own} leads on {', '.join(pretty(x['aspect']) for x in adv) or 'no themes'}; "
               f"competitors lead on {', '.join(pretty(x['aspect']) for x in gaps) or 'no themes'}. "
               f"Shared pain points: {', '.join(pretty(x['aspect']) for x in shared) or 'none'}.")
    rec = ("Close the largest gap first: " + pretty(gaps[0]["aspect"]) + f" (leader: {gaps[0]['leader']}). " if gaps else "") + \
          ("Use " + pretty(adv[0]["aspect"]) + " as a marketing differentiator." if adv else "")
    return {"summary": summary, "advantages": adv, "gaps": gaps, "shared_pain_points": shared, "recommendation": rec.strip()}


OFFLINE_WRITERS = {"theme_analysis": offline_theme_analysis, "competitor_comparison": offline_competitor}


# ------------------------------------------------------------------ validation
def validate_analysis(result: dict, themes: dict) -> tuple[dict, dict]:
    """Ground the LLM output against computed data. Returns (clean_result, checks)."""
    checks = {"unknown_aspects": [], "status_overrides": [], "unverified_quotes": 0, "quotes_checked": 0}
    if not isinstance(result, dict):
        result = {}
    # coerce shapes: lists of dicts / lists of strings / strings (LLMs occasionally return other types)
    for key in ("top_issues", "resolved", "strengths"):
        v = result.get(key)
        result[key] = [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []
    for key in ("emerging_risks", "questions_for_team"):
        v = result.get(key)
        result[key] = [str(x) for x in v if isinstance(x, (str, int, float))] if isinstance(v, list) else ([v] if isinstance(v, str) and v else [])
    if not isinstance(result.get("executive_summary"), str):
        result["executive_summary"] = str(result.get("executive_summary") or "")
    for key in ("top_issues", "resolved", "strengths"):
        for item in result[key]:
            for f in ("evidence", "customer_voice", "recommendation", "severity"):
                if f in item and item[f] is not None and not isinstance(item[f], str):
                    item[f] = str(item[f])
    all_quotes = {q for t in themes.values() for q in t.get("negative_examples", []) + t.get("positive_examples", [])}
    for key in ("top_issues", "resolved", "strengths"):
        clean = []
        for item in result.get(key, []) or []:
            a = item.get("aspect")
            if a not in themes:
                checks["unknown_aspects"].append(a)
                continue
            if "status" in item and item["status"] != themes[a]["status"]:
                checks["status_overrides"].append({"aspect": a, "llm": item["status"], "computed": themes[a]["status"]})
                item["status"] = themes[a]["status"]
            q = item.get("customer_voice")
            if q:
                checks["quotes_checked"] += 1
                if not any(q.strip(' "') in s or s in q for s in all_quotes):
                    checks["unverified_quotes"] += 1
                    item["customer_voice_verified"] = False
            clean.append(item)
        result[key] = clean
    n_items = sum(len(result.get(k, [])) for k in ("top_issues", "resolved", "strengths")) + len(checks["unknown_aspects"])
    checks["grounding_score"] = round(1 - (len(checks["unknown_aspects"]) + checks["unverified_quotes"]) / max(n_items + checks["quotes_checked"], 1), 4)
    for k in ("executive_summary", "top_issues", "strengths", "emerging_risks"):
        result.setdefault(k, [] if k != "executive_summary" else "")
    return result, checks


# ------------------------------------------------------------------ engine
class FeedbackIntelligenceEngine:
    def __init__(self, memory: FeedbackMemory | None = None, llm=None):
        self.cfg = get_settings()
        self.tcfg = TrendConfig.from_dict(self.cfg.section("trends"))
        self.memory = memory or FeedbackMemory.from_settings()
        self.llm = llm or get_llm(self.cfg.section("llm"), OFFLINE_WRITERS)
        self.system = _prompt("system.md")
        competitors = [p for p in self.cfg.product_names if p != self.cfg.our_product]
        self.memory.register_products(self.cfg.our_product, competitors)

    def _ask(self, template: str, task: str, payload: dict, **fmt) -> tuple[dict, str]:
        payload = {"task": task, **payload}
        user = _prompt(template).format(data=json.dumps(payload, indent=1, default=str), **fmt)
        try:
            return self.llm.complete_json(self.system, user), self.llm.name
        except LLMError as exc:
            log.warning("LLM failed (%s); using offline writer", exc)
            return OFFLINE_WRITERS[task](payload), "offline-template (fallback)"

    def build_themes(self, reviews, mentions, product, period) -> dict:
        stats = theme_stats(reviews, mentions, product, period, self.tcfg)
        for aspect in self.memory.known_aspects(product):  # themes in memory but silent now
            if aspect not in stats:
                stats[aspect] = {"mentions": 0, "mention_rate": 0.0, "neg_mentions": 0, "neg_share": 0.0, "pos_share": 0.0,
                                 "neg_rate": 0.0, "avg_sentiment": 0.0, "is_issue": False, "negative_examples": [], "positive_examples": []}
        first_run = not self.memory.previous_analyses(product, period, limit=1)
        for aspect, s in stats.items():
            hist = self.memory.theme_history(product, aspect, before_period=period)
            s["status"], s["rationale"] = classify(s, hist, self.tcfg, first_run=first_run)
            s["history"] = [{k: h.get(k) for k in ("period", "mentions", "neg_share", "neg_rate", "status")} for h in hist[-4:]]
            s["related_decisions"] = self.memory.decisions(product, aspect)
        return stats

    def analyze_period(self, reviews: pd.DataFrame, mentions: pd.DataFrame, product: str, period: str,
                       topics: dict | None = None, persist: bool = True) -> dict:
        themes = self.build_themes(reviews, mentions, product, period)
        cur = reviews[(reviews["product"] == product) & (reviews["period"] == period)]
        periods = sorted(reviews.loc[reviews["product"] == product, "period"].unique())
        prev_p = periods[periods.index(period) - 1] if period in periods and periods.index(period) > 0 else None
        prev = reviews[(reviews["product"] == product) & (reviews["period"] == prev_p)] if prev_p else cur.iloc[0:0]
        overview = {
            "n_reviews": int(len(cur)),
            "avg_rating": round(float(cur["rating"].mean()), 3) if len(cur) and cur["rating"].notna().any() else None,
            "avg_sentiment": round(float(cur["sentiment"].mean()), 4) if len(cur) else 0.0,
            "negative_share": round(float((cur["sentiment_label"] == "negative").mean()), 4) if len(cur) else 0.0,
            "previous_period": prev_p,
            "prev_avg_rating": round(float(prev["rating"].mean()), 3) if len(prev) else None,
            "sentiment_change": round(float(cur["sentiment"].mean() - prev["sentiment"].mean()), 4) if len(prev) and len(cur) else None,
        }
        payload = {"product": product, "period": period, "overview": overview, "themes": themes,
                   "decisions": self.memory.decisions(product),
                   "previous_summaries": [{"period": a["period"], "summary": a.get("executive_summary")}
                                          for a in self.memory.previous_analyses(product, period)],
                   "discovered_topics": topics or {}}
        result, provider = self._ask("theme_analysis.md", "theme_analysis", payload, product=product, period=period)
        result, checks = validate_analysis(result, themes)
        report = {"product": product, "period": period, "provider": provider, "overview": overview, "themes": themes,
                  **result, "validation": checks}
        if persist:
            for aspect, s in themes.items():
                snap = {k: s[k] for k in ("mentions", "mention_rate", "neg_share", "pos_share", "neg_rate", "avg_sentiment", "is_issue", "status")}
                self.memory.record_theme_snapshot(product, period, aspect, snap)
            self.memory.record_analysis(product, period, report)
        return report

    def compare_competitors(self, reviews, mentions, period: str) -> dict:
        products = {p: theme_stats(reviews, mentions, p, period, self.tcfg) for p in self.cfg.product_names}
        slim = {p: {a: {k: v for k, v in s.items() if k != "negative_examples"} for a, s in st.items()} for p, st in products.items()}
        result, provider = self._ask("competitor_comparison.md", "competitor_comparison",
                                     {"product": self.cfg.our_product, "period": period, "products": slim},
                                     product=self.cfg.our_product, period=period)
        return {"period": period, "provider": provider, **result}


def run_analysis(processed_dir: Path = PROCESSED_DIR, reports_dir: Path = REPORTS_DIR, reset_memory: bool = False,
                 periods: list[str] | None = None) -> dict:
    from ..nlp.pipeline import load_processed

    reviews, mentions = load_processed(processed_dir)
    topics_path = processed_dir / "topics.json"
    topics = json.loads(topics_path.read_text()) if topics_path.exists() else {}
    engine = FeedbackIntelligenceEngine()
    if reset_memory and hasattr(engine.memory.b, "reset"):
        engine.memory.b.reset()
        engine.memory.register_products(engine.cfg.our_product, [p for p in engine.cfg.product_names if p != engine.cfg.our_product])
    if "is_synthetic" in reviews and reviews["is_synthetic"].astype(str).str.lower().eq("true").all():
        seed_decisions(engine.memory)  # demo scenario only - never injected into real data
    all_periods = periods or sorted(reviews["period"].unique())
    reports_dir.mkdir(parents=True, exist_ok=True)
    index = {"periods": all_periods, "products": engine.cfg.product_names, "reports": []}
    for period in all_periods:  # chronological so memory accumulates like real weekly/monthly runs
        for product in engine.cfg.product_names:
            if not ((reviews["product"] == product) & (reviews["period"] == period)).any():
                continue
            rep = engine.analyze_period(reviews, mentions, product, period, topics.get(product))
            fname = f"analysis_{product.lower().replace(' ', '_')}_{period}.json"
            (reports_dir / fname).write_text(json.dumps(rep, indent=2, default=str))
            index["reports"].append({"product": product, "period": period, "file": fname, "provider": rep["provider"]})
    latest = all_periods[-1]
    comp = engine.compare_competitors(reviews, mentions, latest)
    (reports_dir / "competitor_comparison.json").write_text(json.dumps(comp, indent=2, default=str))
    index["memory"] = engine.memory.graph_summary()
    (reports_dir / "index.json").write_text(json.dumps(index, indent=2))
    return index


def seed_decisions(memory: FeedbackMemory) -> None:
    """Product decisions the team logged (demo scenario). Real teams add these via CLI/dashboard."""
    own = get_settings().our_product
    memory.record_decision(own, "connectivity", "Firmware 2.1 released with Bluetooth stack fix for dropouts", "2026-09-20", "Firmware team")
    memory.record_decision(own, "app_software", "Companion app v3.0 redesign shipped to all users", "2026-10-02", "Mobile team")
    memory.record_decision(own, "battery_life", "Battery optimisation moved to Q1 2027 roadmap", "2026-10-15", "Hardware PM")
