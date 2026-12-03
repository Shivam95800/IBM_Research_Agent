"""
tools/semantic_scholar.py – Semantic Scholar API search tool.

Uses the public Semantic Scholar Graph API v1 (no key required for basic use).
Docs: https://api.semanticscholar.org/graph/v1
"""

from __future__ import annotations

import logging
import time

import requests

from config import API_REQUEST_TIMEOUT_S
from tools.arxiv_search import Paper

logger = logging.getLogger(__name__)

SS_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
FIELDS = (
    "paperId,title,authors,year,abstract,externalIds,"
    "venue,citationCount,openAccessPdf,url"
)


def search_semantic_scholar(
    query: str,
    max_results: int = 10,
    year_start: int = 2000,
    year_end: int = 2026,
) -> list[Paper]:
    """
    Search Semantic Scholar and return Paper objects.

    Parameters
    ----------
    query       : Free-text search string.
    max_results : Max papers to return (capped at 50).
    year_start  : Earliest year filter.
    year_end    : Latest year filter.
    """
    max_results = min(max_results, 50)
    params: dict = {
        "query": query,
        "fields": FIELDS,
        "limit": min(max_results * 2, 100),
        "openAccessPdf": "",  # prefer open-access
    }
    if year_start or year_end:
        params["year"] = f"{year_start}-{year_end}"

    logger.info("Semantic Scholar search: %s", query)
    try:
        resp = requests.get(
            SS_SEARCH_URL,
            params=params,
            timeout=API_REQUEST_TIMEOUT_S,
            headers={"User-Agent": "ResearchMate/1.0"},
        )
        resp.raise_for_status()
    except requests.RequestException as exc:
        logger.error("Semantic Scholar API error: %s", exc)
        return []

    time.sleep(1)

    data = resp.json().get("data", [])
    papers: list[Paper] = []

    for item in data:
        try:
            paper = _parse_item(item)
        except Exception as exc:  # noqa: BLE001
            logger.warning("SS parse error: %s", exc)
            continue
        if paper.year and not (year_start <= paper.year <= year_end):
            continue
        papers.append(paper)
        if len(papers) >= max_results:
            break

    logger.info("Semantic Scholar returned %d papers", len(papers))
    return papers


def _parse_item(item: dict) -> Paper:
    """Convert a Semantic Scholar API result dict to a Paper."""
    ext = item.get("externalIds") or {}
    doi = ext.get("DOI", "")
    arxiv_id = ext.get("ArXiv", "")

    # Prefer open-access PDF URL
    oap = item.get("openAccessPdf") or {}
    url = oap.get("url") or item.get("url") or ""
    if arxiv_id and not url:
        url = f"https://arxiv.org/abs/{arxiv_id}"

    authors = [a.get("name", "") for a in (item.get("authors") or [])]
    year_raw = item.get("year")
    year = int(year_raw) if year_raw else 0

    return Paper(
        title=(item.get("title") or "").strip(),
        authors=authors,
        year=year,
        abstract=(item.get("abstract") or "").strip(),
        doi=doi,
        arxiv_id=arxiv_id,
        url=url,
        source="Semantic Scholar",
        venue=(item.get("venue") or "").strip(),
        citation_count=int(item.get("citationCount") or 0),
    )
