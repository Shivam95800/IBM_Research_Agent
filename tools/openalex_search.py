"""
tools/openalex_search.py – OpenAlex API search tool.

OpenAlex is a fully open catalog of scholarly papers.
API docs: https://docs.openalex.org/
No authentication required (email in user-agent is recommended as polite pool).
"""

from __future__ import annotations

import logging
import time
import urllib.parse

import requests

from config import API_REQUEST_TIMEOUT_S
from tools.arxiv_search import Paper

logger = logging.getLogger(__name__)

OA_WORKS_URL = "https://api.openalex.org/works"


def search_openalex(
    query: str,
    max_results: int = 10,
    year_start: int = 2000,
    year_end: int = 2026,
) -> list[Paper]:
    """
    Search OpenAlex and return Paper objects.

    Parameters
    ----------
    query       : Full-text search string.
    max_results : Max papers (capped at 50).
    year_start  : Earliest publication year.
    year_end    : Latest publication year.
    """
    max_results = min(max_results, 50)
    filter_parts = [f"publication_year:{year_start}-{year_end}"]
    params = {
        "search": query,
        "filter": ",".join(filter_parts),
        "per-page": min(max_results * 2, 100),
        "sort": "relevance_score:desc",
        "select": (
            "id,doi,title,authorships,publication_year,"
            "abstract_inverted_index,primary_location,"
            "cited_by_count,open_access"
        ),
    }

    logger.info("OpenAlex search: %s", query)
    try:
        resp = requests.get(
            OA_WORKS_URL,
            params=params,
            timeout=API_REQUEST_TIMEOUT_S,
            headers={
                "User-Agent": "ResearchMate/1.0 (mailto:research@example.com)"
            },
        )
        resp.raise_for_status()
    except requests.RequestException as exc:
        logger.error("OpenAlex API error: %s", exc)
        return []

    time.sleep(1)

    results = resp.json().get("results", [])
    papers: list[Paper] = []

    for item in results:
        try:
            paper = _parse_item(item)
        except Exception as exc:  # noqa: BLE001
            logger.warning("OpenAlex parse error: %s", exc)
            continue
        if paper.year and not (year_start <= paper.year <= year_end):
            continue
        papers.append(paper)
        if len(papers) >= max_results:
            break

    logger.info("OpenAlex returned %d papers", len(papers))
    return papers


def _reconstruct_abstract(inverted_index: dict | None) -> str:
    """Reconstruct abstract from OpenAlex inverted index format."""
    if not inverted_index:
        return ""
    # inverted_index = {"word": [pos, pos, ...], ...}
    pairs: list[tuple[int, str]] = []
    for word, positions in inverted_index.items():
        for pos in positions:
            pairs.append((pos, word))
    pairs.sort()
    return " ".join(w for _, w in pairs)


def _parse_item(item: dict) -> Paper:
    """Convert an OpenAlex work dict to a Paper."""
    doi_raw = item.get("doi") or ""
    doi = doi_raw.replace("https://doi.org/", "").strip()

    title = (item.get("title") or "").strip()
    year_raw = item.get("publication_year")
    year = int(year_raw) if year_raw else 0

    authors: list[str] = []
    for auth in item.get("authorships") or []:
        name = (auth.get("author") or {}).get("display_name", "")
        if name:
            authors.append(name)

    abstract = _reconstruct_abstract(item.get("abstract_inverted_index"))

    # Prefer open-access URL
    oa = item.get("open_access") or {}
    url = oa.get("oa_url") or ""
    if not url:
        loc = item.get("primary_location") or {}
        src = loc.get("source") or {}
        url = loc.get("landing_page_url") or src.get("homepage_url") or ""

    venue = ""
    loc = item.get("primary_location") or {}
    src = loc.get("source") or {}
    venue = src.get("display_name", "")

    citation_count = int(item.get("cited_by_count") or 0)

    return Paper(
        title=title,
        authors=authors,
        year=year,
        abstract=abstract,
        doi=doi,
        url=url,
        source="OpenAlex",
        venue=venue,
        citation_count=citation_count,
    )
