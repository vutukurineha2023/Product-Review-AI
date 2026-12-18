"""Command-line interface.

    prai collect [--sample | --live] [--no-search]
    prai process
    prai analyze [--reset-memory]
    prai evaluate
    prai decision --product "AuraBuds Pro" --aspect connectivity --text "Shipped fix" --date 2026-09-20
    prai memory                     # show knowledge-graph summary
    prai dashboard                  # build static HTML dashboard (reports/dashboard.html)
    prai web                        # build the product website (web/index.html)
    prai demo                       # everything above on the synthetic dataset
"""
from __future__ import annotations

import argparse
import json
import logging
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="prai", description="ProductReview AI - product feedback intelligence")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="collect reviews (Firecrawl or synthetic sample)")
    g = c.add_mutually_exclusive_group()
    g.add_argument("--live", action="store_true", help="use Firecrawl (needs FIRECRAWL_API_KEY)")
    g.add_argument("--sample", action="store_true", help="generate the synthetic demo corpus (default)")
    c.add_argument("--no-search", action="store_true", help="only scrape configured URLs, skip Firecrawl search")
    sub.add_parser("process", help="run NLP pipeline")
    a = sub.add_parser("analyze", help="run trend + LLM analysis, update Memento memory")
    a.add_argument("--reset-memory", action="store_true")
    a.add_argument("--period", action="append", help="limit to period(s) YYYY-MM")
    sub.add_parser("evaluate", help="compute evaluation metrics")
    d = sub.add_parser("decision", help="log a product decision into memory")
    d.add_argument("--product", required=True)
    d.add_argument("--aspect", required=True)
    d.add_argument("--text", required=True)
    d.add_argument("--date", required=True)
    d.add_argument("--owner", default="")
    sub.add_parser("memory", help="print memory graph summary")
    sub.add_parser("dashboard", help="build static HTML dashboard")
    sub.add_parser("web", help="build the product website (web/index.html)")
    sub.add_parser("demo", help="run the full pipeline on synthetic data")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    if args.cmd in ("collect", "demo"):
        from .collection.collect import collect_live, collect_sample

        path = collect_live(use_search=not args.no_search) if getattr(args, "live", False) else collect_sample()
        print(f"[collect] raw reviews -> {path}")
    if args.cmd in ("process", "demo"):
        from .nlp.pipeline import run_pipeline

        r = run_pipeline()
        print(f"[process] {r['input_records']} raw -> {r['output_reviews']} clean reviews, {r['aspect_mentions']} aspect mentions")
    if args.cmd in ("analyze", "demo"):
        from .intelligence.analyzer import run_analysis

        idx = run_analysis(reset_memory=getattr(args, "reset_memory", False) or args.cmd == "demo", periods=getattr(args, "period", None))
        print(f"[analyze] {len(idx['reports'])} reports (provider: {idx['reports'][-1]['provider'] if idx['reports'] else '-'}); memory: {idx['memory']}")
    if args.cmd in ("evaluate", "demo"):
        from .evaluation.evaluate import run_evaluation

        res = run_evaluation()
        print(f"[evaluate] trend accuracy {res['trends']['accuracy']:.1%}, aspect F1 (hand) {res['aspects']['vs_hand_labels']['micro']['f1']:.3f}, "
              f"sentiment acc (hand, polar) {res['sentiment']['hand_labeled_polar']['accuracy']:.1%} -> reports/evaluation.md")
    if args.cmd in ("dashboard", "demo"):
        from .config import get_settings
        from .dashboard.static_report import build_dashboard, write_markdown_report

        print(f"[dashboard] -> {build_dashboard()}")
        import json as _j
        from .config import REPORTS_DIR
        idx = _j.loads((REPORTS_DIR / "index.json").read_text())
        print(f"[report] -> {write_markdown_report(get_settings().our_product, idx['periods'][-1])}")
    if args.cmd in ("web", "demo"):
        from .web.build import build_site

        print(f"[web] -> {build_site()}  (run `python web/server.py` for the live app)")
    if args.cmd == "decision":
        from .memory.memento import FeedbackMemory

        name = FeedbackMemory.from_settings().record_decision(args.product, args.aspect, args.text, args.date, args.owner)
        print(f"[decision] stored {name}")
    if args.cmd == "memory":
        from .memory.memento import FeedbackMemory

        print(json.dumps(FeedbackMemory.from_settings().graph_summary(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
