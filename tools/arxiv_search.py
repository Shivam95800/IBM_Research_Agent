"""
tools/arxiv_search.py – arXiv API search tool.

Uses the public arXiv REST API (export.arxiv.org/api/query).
No authentication required; respects a 3-second politeness delay.
"""

from __future__ import annotations

import logging
import time
import urllib.parse
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Optional

import requests

from config import API_REQUEST_TIMEOUT_S

logger = logging.getLogger(__name__)

ARXIV_API_BASE = "https://export.arxiv.org/api/query"
NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
}


@dataclass
class Paper:
    """Lightweight representation of a retrieved academic paper."""

    title: str = ""
    authors: list[str] = field(default_factory=list)
    year: int = 0
    abstract: str = ""
    doi: str = ""
    arxiv_id: str = ""
    url: str = ""
    source: str = ""
    venue: str = ""
    citation_count: int = 0
    # Filled in by the reader agent
    summary: dict = field(default_factory=dict)
    verified: bool = False


def search_arxiv(
    query: str,
    max_results: int = 10,
    year_start: int = 2000,
    year_end: int = 2026,
) -> list[Paper]:
    """
    Query the arXiv API and return a list of Paper objects.

    Parameters
    ----------
    query       : Free-text search string.
    max_results : Maximum papers to retrieve (capped at 50).
    year_start  : Earliest publication year to include.
    year_end    : Latest publication year to include.

    Returns
    -------
    List of Paper dataclass instances.
    """
    max_results = min(max_results, 50)
    params = {
        "search_query": f"all:{urllib.parse.quote_plus(query)}",
        "start": 0,
        "max_results": max_results * 2,  # over-fetch to allow year filtering
        "sortBy": "relevance",
        "sortOrder": "descending",
    }

    logger.info("arXiv search: %s (max=%d)", query, max_results)
    try:
        resp = requests.get(
            ARXIV_API_BASE,
            params=params,
            timeout=API_REQUEST_TIMEOUT_S,
            headers={"User-Agent": "ResearchMate/1.0 (academic research tool)"},
        )
        resp.raise_for_status()
    except requests.RequestException as exc:
        logger.error("arXiv API error: %s", exc)
        return []

    time.sleep(3)  # politeness delay

    root = ET.fromstring(resp.text)
    papers: list[Paper] = []

    for entry in root.findall("atom:entry", NS):
        try:
            paper = _parse_entry(entry)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to parse arXiv entry: %s", exc)
            continue

        if paper.year and not (year_start <= paper.year <= year_end):
            continue

        papers.append(paper)
        if len(papers) >= max_results:
            break

    logger.info("arXiv returned %d papers", len(papers))
    return papers


def _parse_entry(entry: ET.Element) -> Paper:
    """Parse a single arXiv Atom entry into a Paper."""

    def text(tag: str, ns_key: str = "atom") -> str:
        el = entry.find(f"{ns_key}:{tag}", NS)
        return (el.text or "").strip() if el is not None else ""

    title = text("title").replace("\n", " ")
    abstract = text("summary").replace("\n", " ")
    published = text("published")  # e.g. 2023-07-14T17:59:12Z
    year = int(published[:4]) if published else 0

    authors = [
        (a.find("atom:name", NS).text or "").strip()
        for a in entry.findall("atom:author", NS)
        if a.find("atom:name", NS) is not None
    ]

    arxiv_id = ""
    url = ""
    doi = ""
    for link in entry.findall("atom:link", NS):
        rel = link.get("rel", "")
        href = link.get("href", "")
        title_attr = link.get("title", "")
        if rel == "alternate" or title_attr == "pdf":
            url = href
        if title_attr == "doi":
            doi = href.replace("https://doi.org/", "")

    id_el = entry.find("atom:id", NS)
    if id_el is not None and id_el.text:
        arxiv_id = id_el.text.split("/abs/")[-1]
        if not url:
            url = id_el.text

    doi_el = entry.find("arxiv:doi", NS)
    if doi_el is not None and doi_el.text:
        doi = doi_el.text.strip()

    return Paper(
        title=title,
        authors=authors,
        year=year,
        abstract=abstract,
        doi=doi,
        arxiv_id=arxiv_id,
        url=url,
        source="arXiv",
    )
