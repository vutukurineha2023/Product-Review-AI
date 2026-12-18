"""Evaluation suite for every stage of ProductReview AI.

Produces ``reports/evaluation.json`` and ``reports/evaluation.md``:

1. Sentiment     - ML held-out metrics; hybrid vs rating weak labels; hand-labelled set
2. Aspects       - precision / recall / F1 vs generator labels and vs a hand-labelled set
3. Aspect polarity accuracy
4. Trend detection accuracy vs the scenario ground truth
5. LLM output    - grounding score, status overrides, figure citation rate
6. Memento       - write/read round-trip correctness and retrieval latency
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import GOLD_DIR, PROCESSED_DIR, REPORTS_DIR, get_settings
from ..nlp.aspects import AspectExtractor
from ..nlp.cleaning import normalize_for_nlp
from ..nlp.sentiment import LexiconSentiment


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "support": tp + fn}


def _aspect_scores(pred: list[set], gold: list[set], aspects: list[str]) -> dict:
    per = {}
    TP = FP = FN = 0
    for a in aspects:
        tp = sum(1 for p, g in zip(pred, gold) if a in p and a in g)
        fp = sum(1 for p, g in zip(pred, gold) if a in p and a not in g)
        fn = sum(1 for p, g in zip(pred, gold) if a not in p and a in g)
        per[a] = _prf(tp, fp, fn)
        TP, FP, FN = TP + tp, FP + fp, FN + fn
    return {"micro": _prf(TP, FP, FN), "per_aspect": per}


def _cls_metrics(y_true: list[str], y_pred: list[str]) -> dict:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    labels = sorted(set(y_true) | set(y_pred))
    return {"n": len(y_true), "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
            "labels": labels, "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist()}


def _hybrid_scorer(processed_dir: Path):
    lex = LexiconSentiment()
    model_path = processed_dir / "sentiment_model.joblib"
    model = None
    if model_path.exists():
        import joblib

        model = joblib.load(model_path)

    def score(texts: list[str]) -> np.ndarray:
        norm = [normalize_for_nlp(t) for t in texts]
        l = np.array([lex.score(t) for t in norm])
        if model is None:
            return l
        return 0.5 * l + 0.5 * (model.predict_proba(norm)[:, 1] * 2 - 1)

    return score


def evaluate_sentiment(reviews: pd.DataFrame, processed_dir: Path) -> dict:
    out: dict = {}
    pr = json.loads((processed_dir / "pipeline_report.json").read_text())
    out["ml_model_holdout"] = pr.get("ml_sentiment_model")
    rated = reviews.dropna(subset=["rating"])
    rated = rated[rated["rating"] != 3]
    y = ["negative" if r <= 2 else "positive" for r in rated["rating"]]
    for col in ("sent_lexicon", "sentiment"):
        pred = ["negative" if s < 0 else "positive" for s in rated[col]]
        out[f"{'lexicon' if col == 'sent_lexicon' else 'hybrid'}_vs_ratings"] = _cls_metrics(y, pred)
    hand = pd.read_csv(GOLD_DIR / "hand_labeled.csv").fillna("")
    scores = _hybrid_scorer(processed_dir)(hand["text"].tolist())
    lex = LexiconSentiment()
    pred3 = [lex.label(s, -0.15, 0.15) for s in scores]
    out["hand_labeled_3class"] = _cls_metrics(hand["sentiment"].tolist(), pred3)
    pol = hand[hand["sentiment"] != "neutral"]
    sp = _hybrid_scorer(processed_dir)(pol["text"].tolist())
    out["hand_labeled_polar"] = _cls_metrics(pol["sentiment"].tolist(), ["negative" if s < 0 else "positive" for s in sp])
    return out


def evaluate_aspects(reviews: pd.DataFrame, mentions: pd.DataFrame) -> dict:
    cfg = get_settings()
    aspects = list(cfg.categories)
    out: dict = {}
    gold_path = GOLD_DIR / "generator_labels.jsonl"
    if gold_path.exists():
        gold = {json.loads(l)["review_id"]: json.loads(l)["gold_aspects"] for l in open(gold_path)}
        ids = [rid for rid in reviews["review_id"] if rid in gold]
        pred_map = mentions.groupby("review_id")["aspect"].apply(set).to_dict()
        out["vs_generator_labels"] = _aspect_scores([pred_map.get(i, set()) for i in ids], [set(gold[i]) for i in ids], aspects)
        # polarity: per (review, aspect) found in both
        agg = mentions.groupby(["review_id", "aspect"])["sentiment"].mean()
        correct = total = 0
        for (rid, a), s in agg.items():
            g = gold.get(rid, {}).get(a)
            if g:
                total += 1
                correct += int((s < 0) == (g == "neg"))
        out["aspect_polarity_accuracy_generator"] = {"n": total, "accuracy": round(correct / max(total, 1), 4)}
    hand = pd.read_csv(GOLD_DIR / "hand_labeled.csv").fillna("")
    ex = AspectExtractor(cfg.categories)
    gold_sets, pred_sets, pol_ok, pol_n = [], [], 0, 0
    score = _hybrid_scorer(PROCESSED_DIR)
    for text, lab in zip(hand["text"], hand["aspects"]):
        g = dict(x.split(":") for x in lab.split("|") if x)
        ms = ex.extract(text)
        pred_sets.append({m.aspect for m in ms})
        gold_sets.append(set(g))
        if ms:
            sent_scores = dict(zip([m.sentence for m in ms], score([m.sentence for m in ms])))
            for m in ms:
                if m.aspect in g:
                    pol_n += 1
                    pol_ok += int((sent_scores[m.sentence] < 0) == (g[m.aspect] == "neg"))
    out["vs_hand_labels"] = _aspect_scores(pred_sets, gold_sets, aspects)
    out["aspect_polarity_accuracy_hand"] = {"n": pol_n, "accuracy": round(pol_ok / max(pol_n, 1), 4),
                                            "note": "clause-level polarity in mixed sentences is a known limitation"}
    return out


def evaluate_trends(reports_dir: Path) -> dict:
    from ..collection.sample_data import EXPECTED_TRENDS_BY_PERIOD

    rows, correct = [], 0
    for (product, period), expected in EXPECTED_TRENDS_BY_PERIOD.items():
        f = reports_dir / f"analysis_{product.lower().replace(' ', '_')}_{period}.json"
        if not f.exists():
            continue
        themes = json.loads(f.read_text())["themes"]
        for aspect, ok in expected.items():
            got = themes.get(aspect, {}).get("status", "missing")
            hit = got in ok
            correct += hit
            rows.append({"product": product, "period": period, "aspect": aspect, "expected": "/".join(sorted(ok)), "predicted": got, "correct": hit})
    return {"n": len(rows), "accuracy": round(correct / max(len(rows), 1), 4), "cases": rows}


def evaluate_llm_outputs(reports_dir: Path) -> dict:
    files = sorted(reports_dir.glob("analysis_*.json"))
    grounding, overrides, unknown, cited, items, providers = [], 0, 0, 0, 0, defaultdict(int)
    for f in files:
        r = json.loads(f.read_text())
        v = r.get("validation", {})
        grounding.append(v.get("grounding_score", 0))
        overrides += len(v.get("status_overrides", []))
        unknown += len(v.get("unknown_aspects", []))
        providers[r.get("provider", "?")] += 1
        for it in r.get("top_issues", []) + r.get("resolved", []) + r.get("strengths", []):
            items += 1
            cited += int(any(ch.isdigit() for ch in it.get("evidence", "")))
    return {"reports": len(files), "providers": dict(providers), "mean_grounding_score": round(float(np.mean(grounding)) if grounding else 0, 4),
            "status_overrides": overrides, "hallucinated_aspects": unknown,
            "evidence_with_figures_rate": round(cited / max(items, 1), 4), "insight_items": items}


def evaluate_memory() -> dict:
    from ..memory.memento import FeedbackMemory, SQLiteMementoBackend

    import tempfile

    with tempfile.TemporaryDirectory() as d:
        mem = FeedbackMemory(SQLiteMementoBackend(Path(d) / "m.db"))
        mem.register_products("P", ["C"])
        written = []
        t0 = time.perf_counter()
        for i, period in enumerate(["2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06"]):
            for a in ["battery_life", "connectivity", "sound_quality", "app_software"]:
                snap = {"mentions": 10 + i, "neg_rate": round(0.05 * i, 3), "is_issue": i % 2 == 0, "status": "persistent"}
                mem.record_theme_snapshot("P", period, a, snap)
                written.append((a, period, snap))
        write_ms = (time.perf_counter() - t0) * 1000 / len(written)
        mem.record_decision("P", "connectivity", "Ship firmware fix", "2026-03-10")
        t0 = time.perf_counter()
        ok = 0
        for a, period, snap in written:
            hist = {h["period"]: h for h in mem.theme_history("P", a)}
            ok += int(all(hist[period][k] == v for k, v in snap.items()))
        read_ms = (time.perf_counter() - t0) * 1000 / len(written)
        before = mem.theme_history("P", "battery_life", before_period="2026-04")
        dec = mem.decisions("P", "connectivity")
        return {"snapshots_written": len(written), "roundtrip_accuracy": round(ok / len(written), 4),
                "temporal_filter_correct": [h["period"] for h in before] == ["2026-01", "2026-02", "2026-03"],
                "decision_retrieval_correct": len(dec) == 1 and dec[0]["decision"] == "Ship firmware fix",
                "avg_write_ms": round(write_ms, 2), "avg_history_read_ms": round(read_ms, 2),
                "known_aspects": mem.known_aspects("P")}


def run_evaluation(processed_dir: Path = PROCESSED_DIR, reports_dir: Path = REPORTS_DIR) -> dict:
    from ..nlp.pipeline import load_processed

    reviews, mentions = load_processed(processed_dir)
    res = {"sentiment": evaluate_sentiment(reviews, processed_dir), "aspects": evaluate_aspects(reviews, mentions),
           "trends": evaluate_trends(reports_dir), "llm_outputs": evaluate_llm_outputs(reports_dir), "memory": evaluate_memory(),
           "pipeline": json.loads((processed_dir / "pipeline_report.json").read_text())}
    (reports_dir / "evaluation.json").write_text(json.dumps(res, indent=2, default=str))
    (reports_dir / "evaluation.md").write_text(to_markdown(res))
    return res


def to_markdown(res: dict) -> str:
    s, a, t, l, m, p = res["sentiment"], res["aspects"], res["trends"], res["llm_outputs"], res["memory"], res["pipeline"]
    lines = ["# ProductReview AI - Evaluation Results", "",
             "> Computed on the synthetic demo corpus (see `collection/sample_data.py`) and a 40-review hand-labelled set (`data/gold/hand_labeled.csv`).", "",
             "## 1. Data pipeline", "", "| Stage | Count |", "|---|---|",
             f"| Raw records | {p['input_records']} |", f"| Duplicates removed | {p['removed_duplicates']} |",
             f"| Too short removed | {p['removed_too_short']} |", f"| Non-English removed | {p['removed_non_english']} |",
             f"| Clean reviews | {p['output_reviews']} |", f"| Aspect mentions | {p['aspect_mentions']} |",
             f"| Reviews with >=1 aspect | {p['reviews_with_aspect']:.1%} |", "",
             "## 2. Sentiment", "", "| Evaluation | n | Accuracy | Macro-F1 |", "|---|---|---|---|"]
    ml = s["ml_model_holdout"] or {}
    if ml.get("trained"):
        lines.append(f"| TF-IDF + LogReg, held-out 20% (rating labels) | {ml['n_test']} | {ml['accuracy']:.3f} | {ml['macro_f1']:.3f} |")
    for k, name in [("lexicon_vs_ratings", "Lexicon only vs ratings"), ("hybrid_vs_ratings", "Hybrid vs ratings (in-sample)"),
                    ("hand_labeled_polar", "Hybrid, hand-labelled (pos/neg)"), ("hand_labeled_3class", "Hybrid, hand-labelled (3-class)")]:
        v = s[k]
        lines.append(f"| {name} | {v['n']} | {v['accuracy']:.3f} | {v['macro_f1']:.3f} |")
    lines += ["", "## 3. Aspect extraction", "", "| Gold set | Precision | Recall | F1 |", "|---|---|---|---|"]
    for k, name in [("vs_generator_labels", "Generator labels"), ("vs_hand_labels", "Hand-labelled (40)")]:
        if k in a:
            v = a[k]["micro"]
            lines.append(f"| {name} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} |")
    lines += ["", "Per-aspect F1 (hand-labelled): " + ", ".join(f"{k} {v['f1']:.2f}" for k, v in a["vs_hand_labels"]["per_aspect"].items()), ""]
    if "aspect_polarity_accuracy_generator" in a:
        lines.append(f"Aspect polarity accuracy: generator {a['aspect_polarity_accuracy_generator']['accuracy']:.1%} "
                     f"(n={a['aspect_polarity_accuracy_generator']['n']}), hand-labelled {a['aspect_polarity_accuracy_hand']['accuracy']:.1%} "
                     f"(n={a['aspect_polarity_accuracy_hand']['n']}).")
    lines += ["", "## 4. Trend detection (persistent / resolved / emerging)", "",
              f"Accuracy **{t['accuracy']:.1%}** on {t['n']} scenario checkpoints.", "",
              "| Product | Period | Theme | Expected | Predicted | OK |", "|---|---|---|---|---|---|"]
    lines += [f"| {c['product']} | {c['period']} | {c['aspect']} | {c['expected']} | {c['predicted']} | {'yes' if c['correct'] else 'no'} |" for c in t["cases"]]
    lines += ["", "## 5. LLM insight quality (automatic checks)", "", f"- Reports checked: {l['reports']} (providers: {l['providers']})",
              f"- Mean grounding score: {l['mean_grounding_score']:.3f}", f"- Hallucinated aspects removed: {l['hallucinated_aspects']}",
              f"- Status overrides (LLM disagreed with classifier): {l['status_overrides']}",
              f"- Insight items citing figures: {l['evidence_with_figures_rate']:.1%} of {l['insight_items']}", "",
              "## 6. Memento memory", "", f"- Snapshot round-trip accuracy: {m['roundtrip_accuracy']:.0%} ({m['snapshots_written']} snapshots)",
              f"- Temporal filtering correct: {m['temporal_filter_correct']}", f"- Decision retrieval correct: {m['decision_retrieval_correct']}",
              f"- Avg write: {m['avg_write_ms']} ms, avg history read: {m['avg_history_read_ms']} ms", ""]
    return "\n".join(lines)
