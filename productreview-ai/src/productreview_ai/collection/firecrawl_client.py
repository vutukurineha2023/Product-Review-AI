"""Firecrawl-based collection of public product reviews.

Uses the Firecrawl v2 REST API directly (https://api.firecrawl.dev/v2) so the
project does not depend on a particular SDK version:

* ``/v2/search``  - discover public review pages for a product query
* ``/v2/scrape``  - fetch a page as markdown, and ask Firecrawl's JSON format
                    (LLM extraction with a schema) to return structured reviews

Set ``FIRECRAWL_API_KEY`` in your environment / ``.env``.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Iterable
from urllib.parse import urlparse

import requests

from .review_parser import parse_reviews_from_markdown
from .schema import Review

log = logging.getLogger(__name__)

API_BASE = os.getenv("FIRECRAWL_API_URL", "https://api.firecrawl.dev/v2")

REVIEW_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "product_name": {"type": "string"},
        "reviews": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "author": {"type": "string"},
                    "rating": {"type": "number", "description": "star rating 1-5 if shown"},
                    "title": {"type": "string"},
                    "text": {"type": "string", "description": "full review body"},
                    "date": {"type": "string", "description": "review date, ISO format if possible"},
                },
                "required": ["text"],
            },
        },
    },
    "required": ["reviews"],
}

EXTRACT_PROMPT = (
    "Extract every individual customer or user review of the product on this page: retailer reviews, ratings with "
    "comments, and forum or community posts/comments written by people who own or used the product. "
    "Copy each review's text VERBATIM from the page - never summarise, merge or invent reviews. "
    "Include the star rating (1-5), title, author display name and the review date (YYYY-MM-DD) when shown. "
    "Ignore advertisements, product descriptions, specifications, seller text and questions without an opinion. "
    "If the page has no user reviews, return an empty reviews list."
)

# Where public opinions about a product usually live; used to build search queries and label sources.
RETAILERS = ("amazon.", "flipkart.", "bestbuy.", "walmart.", "target.com", "croma.", "reliancedigital.", "ebay.",
             "myntra.", "ajio.", "nykaa.", "tatacliq.", "newegg.", "argos.", "currys.", "jbhifi.", "trustpilot.")
FORUMS = ("reddit.", "quora.", "forum", "community.", "xda-developers.", "head-fi.", "stackexchange.", "discussions.")
SKIP_DOMAINS = ("youtube.", "youtu.be", "facebook.", "instagram.", "tiktok.", "x.com", "twitter.", "pinterest.",
                "wikipedia.", "linkedin.")
_WORD = re.compile(r"[a-z0-9]+")


def classify_source(url: str) -> str:
    host = urlparse(url).netloc.lower()
    if any(r in host for r in RETAILERS):
        return "retailer"
    if any(f in host for f in FORUMS):
        return "forum"
    return "tech_blog"


def _tokens(text: str) -> list[str]:
    return _WORD.findall((text or "").lower())


def grounded(review_text: str, page_tokens: set[str], min_overlap: float = 0.8) -> bool:
    """True when the review's words really occur on the scraped page (guards against invented extractions)."""
    words = [w for w in _tokens(review_text) if len(w) > 2]
    if len(words) < 4:
        return False
    return sum(w in page_tokens for w in words) / len(words) >= min_overlap


def mentions_product(product: str, page_text: str) -> bool:
    """The page must name the product: at least half of the product name's significant words appear on it."""
    words = [w for w in _tokens(product) if len(w) > 1 and w not in {"the", "and", "with", "for", "pro", "new"}]
    if not words:
        return True
    toks = set(_tokens(page_text))
    return sum(w in toks for w in words) / len(words) >= 0.5


class FirecrawlError(RuntimeError):
    pass


class _Fatal(Exception):
    pass


def _describe(resp) -> str:
    try:
        detail = resp.json().get("error") or resp.text[:200]
    except ValueError:
        detail = resp.text[:200]
    hint = {401: "the Firecrawl API key is invalid", 402: "the Firecrawl account is out of credits",
            403: "Firecrawl is not allowed to scrape this site"}.get(resp.status_code, "")
    return f"HTTP {resp.status_code}" + (f" ({hint})" if hint else "") + (f": {detail}" if detail else "")


class FirecrawlCollector:
    def __init__(self, api_key: str | None = None, timeout: int = 90, max_retries: int = 3):
        self.api_key = api_key or os.getenv("FIRECRAWL_API_KEY", "")
        self.timeout = timeout
        self.max_retries = max_retries
        if not self.api_key:
            raise FirecrawlError("FIRECRAWL_API_KEY is not set - add it to .env or use --sample mode")
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})

    # ------------------------------------------------------------------ HTTP
    def _post(self, endpoint: str, payload: dict) -> dict:
        url = f"{API_BASE}/{endpoint.lstrip('/')}"
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.session.post(url, data=json.dumps(payload), timeout=self.timeout)
                if resp.status_code == 429 or resp.status_code >= 500:
                    raise FirecrawlError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                if resp.status_code >= 400:  # client errors (bad key, no credits, blocked page) will not fix themselves
                    raise _Fatal(_describe(resp))
                body = resp.json()
                if not body.get("success", True):
                    raise FirecrawlError(body.get("error", "unknown Firecrawl error"))
                return body
            except _Fatal as exc:
                raise FirecrawlError(str(exc)) from None
            except (requests.RequestException, FirecrawlError) as exc:
                if attempt == self.max_retries:
                    raise FirecrawlError(f"{endpoint} failed after {attempt} attempts: {exc}") from exc
                wait = 2 ** attempt
                log.warning("Firecrawl %s failed (%s); retrying in %ss", endpoint, exc, wait)
                time.sleep(wait)
        raise FirecrawlError("unreachable")

    # --------------------------------------------------------------- search
    def search(self, query: str, limit: int = 5) -> list[dict]:
        """Return a list of {url, title, description} for public pages matching ``query``."""
        body = self._post("search", {"query": query, "limit": limit})
        data = body.get("data", [])
        if isinstance(data, dict):  # v2 groups results by type
            data = data.get("web", [])
        return [{"url": d.get("url"), "title": d.get("title", ""), "description": d.get("description", "")} for d in data if d.get("url")]

    # --------------------------------------------------------------- scrape
    def scrape(self, url: str, structured: bool = True) -> dict:
        formats: list[Any] = ["markdown"]
        if structured:
            formats.append({"type": "json", "schema": REVIEW_SCHEMA, "prompt": EXTRACT_PROMPT})
        body = self._post("scrape", {"url": url, "formats": formats, "onlyMainContent": False,
                                     "timeout": 60000})
        return body.get("data", {})

    def collect_page(self, product: str, url: str, source: str = "web") -> tuple[list[Review], dict]:
        """Scrape one page; return reviews that are verifiably on the page plus a log entry for the page."""
        data = self.scrape(url)
        meta = data.get("metadata") or {}
        markdown = data.get("markdown") or ""
        image = meta.get("ogImage") or meta.get("og:image")
        if isinstance(image, list):
            image = image[0] if image else None
        info = {"url": url, "source": source, "title": (meta.get("title") or meta.get("ogTitle") or "")[:140],
                "image": image, "found": 0, "kept": 0, "dropped": 0, "status": "ok", "note": ""}
        status_code = meta.get("statusCode")
        if isinstance(status_code, int) and status_code >= 400:
            info.update(status="error", note=f"The page returned HTTP {status_code}.")
            return [], info
        if not mentions_product(product, f"{info['title']} {markdown}"):
            info.update(status="skipped", note="The page does not mention this product.")
            return [], info
        page_tokens = set(_tokens(markdown))
        reviews: list[Review] = []
        extracted = data.get("json") or {}
        items = extracted.get("reviews", []) if isinstance(extracted, dict) else []
        for item in items or []:
            if not isinstance(item, dict):
                continue
            text = (item.get("text") or "").strip()
            if not text:
                continue
            info["found"] += 1
            if markdown and not grounded(text, page_tokens):
                info["dropped"] += 1
                continue
            reviews.append(Review(product=product, text=text, title=item.get("title") or "", author=item.get("author") or "",
                                  rating=_to_float(item.get("rating")), review_date=str(item.get("date") or "")[:40],
                                  source=source, source_url=url))
        if not items and markdown:
            reviews = parse_reviews_from_markdown(markdown, product=product, source=source, url=url)
            info["found"] = len(reviews)
        info["kept"] = len(reviews)
        if not reviews:
            info.update(status="empty", note="No customer reviews were found on this page." if not info["dropped"] else
                        f"{info['dropped']} extracted review(s) were discarded because their text is not on the page.")
        log.info("Collected %d reviews for %s from %s (%d discarded)", len(reviews), product, url, info["dropped"])
        return reviews, info

    def collect_reviews(self, product: str, url: str, source: str = "web") -> list[Review]:
        return self.collect_page(product, url, source)[0]

    def discover(self, product: str, max_pages: int = 12) -> list[dict]:
        """Find public pages likely to hold customer opinions about ``product`` (retailers, forums, review sites)."""
        queries = [f"{product} customer reviews", f"{product} user reviews ratings", f"{product} review reddit",
                   f"{product} amazon reviews", f"{product} flipkart ratings and reviews", f"{product} problems complaints owners"]
        found: list[dict] = []
        errors: list[str] = []
        for q in queries:
            try:
                found += self.search(q, limit=6)
            except FirecrawlError as exc:
                errors.append(str(exc))
                if "401" in str(exc) or "402" in str(exc) or "Unauthorized" in str(exc):
                    raise
        if not found and errors:
            raise FirecrawlError(errors[-1])
        seen, out = set(), []
        for r in found:
            url = (r.get("url") or "").split("#")[0]
            host = urlparse(url).netloc.lower()
            if not url.startswith("http") or url in seen or any(d in host for d in SKIP_DOMAINS) or url.lower().endswith(".pdf"):
                continue
            seen.add(url)
            out.append({**r, "url": url, "source": classify_source(url)})
        rank = {"retailer": 0, "forum": 1, "tech_blog": 2}
        out.sort(key=lambda r: rank[r["source"]])
        # interleave source types so one site does not use up the whole budget
        buckets: dict[str, list[dict]] = {}
        for r in out:
            buckets.setdefault(r["source"], []).append(r)
        mixed: list[dict] = []
        while any(buckets.values()) and len(mixed) < max_pages:
            for k in ("retailer", "forum", "tech_blog"):
                if buckets.get(k):
                    mixed.append(buckets[k].pop(0))
        return mixed[:max_pages]

    def collect_product(self, product_cfg: dict, use_search: bool = True, search_limit: int = 3) -> list[Review]:
        name = product_cfg["name"]
        targets: list[tuple[str, str]] = [(s["url"], s.get("source", "web")) for s in product_cfg.get("sources", [])]
        if use_search:
            for q in product_cfg.get("search_queries", []):
                try:
                    targets += [(r["url"], "search") for r in self.search(q, limit=search_limit)]
                except FirecrawlError as exc:
                    log.warning("search failed for %r: %s", q, exc)
        out: list[Review] = []
        for url, source in _dedupe(targets):
            try:
                out.extend(self.collect_reviews(name, url, source))
            except FirecrawlError as exc:
                log.warning("skipping %s: %s", url, exc)
        return out


def _dedupe(pairs: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    seen, out = set(), []
    for url, src in pairs:
        if url and url not in seen:
            seen.add(url)
            out.append((url, src))
    return out


def _to_float(v: Any) -> float | None:
    try:
        f = float(v)
        return f if 0 < f <= 5 else None
    except (TypeError, ValueError):
        return None
