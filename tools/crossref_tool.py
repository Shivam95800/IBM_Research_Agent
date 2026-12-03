"""
tools/crossref_tool.py – CrossRef API tool for DOI validation and metadata.

CrossRef REST API: https://api.crossref.org/
No authentication required; uses polite pool via mailto header.
"""

from __future__ import annotations

import logging
import time

import requests

from config import API_REQUEST_TIMEOUT_S
from tools.arxiv_search import Paper

logger = logging.getLogger(__name__)

CR_BASE = "https://api.crossref.org"


def validate_doi(doi: str) -> dict | None:
    """
    Look up a DOI on CrossRef and return normalized metadata dict.

    Returns None if the DOI is not found or invalid.
    """
    if not doi:
        return None
    doi = doi.strip().lstrip("https://doi.org/")
    url = f"{CR_BASE}/works/{doi}"
    try:
        resp = requests.get(
            url,
            timeout=API_REQUEST_TIMEOUT_S,
            headers={"User-Agent": "ResearchMate/1.0 (mailto:research@example.com)"},
        )
        if resp.status_code == 404:
            return None
        resp.raise_for_status()
    except requests.RequestException as exc:
        logger.warning("CrossRef DOI lookup failed for %s: %s", doi, exc)
        return None

    time.sleep(0.5)
    data = resp.json().get("message", {})
    return _extract_metadata(data)


def search_crossref(
    query: str,
    max_results: int = 10,
    year_start: int = 2000,
    year_end: int = 2026,
) -> list[Paper]:
    """
    Free-text search on CrossRef.

    Parameters
    ----------
    query       : Free-text query.
    max_results : Max papers (capped at 50).
    year_start  : Earliest year.
    year_end    : Latest year.
    """
    max_results = min(max_results, 50)
    params = {
        "query": query,
        "rows": min(max_results * 2, 100),
        "filter": f"from-pub-date:{year_start},until-pub-date:{year_end}",
        "select": "DOI,title,author,published,abstract,container-title,"
                  "URL,is-referenced-by-count",
    }
    logger.info("CrossRef search: %s", query)
    try:
        resp = requests.get(
            f"{CR_BASE}/works",
            params=params,
            timeout=API_REQUEST_TIMEOUT_S,
            headers={"User-Agent": "ResearchMate/1.0 (mailto:research@example.com)"},
        )
        resp.raise_for_status()
    except requests.RequestException as exc:
        logger.error("CrossRef search error: %s", exc)
        return []

    time.sleep(1)
    items = resp.json().get("message", {}).get("items", [])
    papers: list[Paper] = []
    for item in items:
        try:
            meta = _extract_metadata(item)
            if not meta:
                continue
            year = meta.get("year", 0)
            if year and not (year_start <= year <= year_end):
                continue
            papers.append(
                Paper(
                    title=meta.get("title", ""),
                    authors=meta.get("authors", []),
                    year=meta.get("year", 0),
                    abstract=meta.get("abstract", ""),
                    doi=meta.get("doi", ""),
                    url=meta.get("url", ""),
                    source="CrossRef",
                    venue=meta.get("venue", ""),
                    citation_count=meta.get("citation_count", 0),
                )
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("CrossRef parse error: %s", exc)
        if len(papers) >= max_results:
            break

    logger.info("CrossRef returned %d papers", len(papers))
    return papers


def _extract_metadata(data: dict) -> dict | None:
    """Normalize a CrossRef works item into a flat dict."""
    if not data:
        return None
    title_list = data.get("title") or []
    title = title_list[0] if title_list else ""

    authors: list[str] = []
    for auth in data.get("author") or []:
        given = auth.get("given", "")
        family = auth.get("family", "")
        name = f"{given} {family}".strip()
        if name:
            authors.append(name)

    published = data.get("published") or data.get("published-print") or {}
    dp = published.get("date-parts", [[]])[0]
    year = dp[0] if dp else 0

    doi = data.get("DOI", "")
    url = data.get("URL", "")
    if doi and not url:
        url = f"https://doi.org/{doi}"

    abstract_raw = data.get("abstract", "")
    # Strip JATS XML tags if present
    import re
    abstract = re.sub(r"<[^>]+>", " ", abstract_raw).strip()

    venue_list = data.get("container-title") or []
    venue = venue_list[0] if venue_list else ""

    return {
        "title": title,
        "authors": authors,
        "year": year,
        "doi": doi,
        "url": url,
        "abstract": abstract,
        "venue": venue,
        "citation_count": int(data.get("is-referenced-by-count") or 0),
    }
