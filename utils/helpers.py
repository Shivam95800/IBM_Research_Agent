"""
utils/helpers.py – General helper utilities for ResearchMate.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import asdict
from typing import Any

from tools.arxiv_search import Paper

logger = logging.getLogger(__name__)


def deduplicate_papers(papers: list[Paper]) -> list[Paper]:
    """
    Remove duplicate papers from a mixed-source list.

    Deduplication order:
    1. Exact DOI match (case-insensitive).
    2. Title+year fingerprint (normalized).

    Parameters
    ----------
    papers : Combined list from multiple search sources.

    Returns
    -------
    Deduplicated list preserving first occurrence.
    """
    seen_dois: set[str] = set()
    seen_fingerprints: set[str] = set()
    unique: list[Paper] = []

    for p in papers:
        # DOI-based dedup
        doi = (p.doi or "").strip().lower()
        if doi and doi in seen_dois:
            logger.debug("Dedup (DOI): %s", p.title[:60])
            continue
        # Title+year fingerprint dedup
        fp = _title_fingerprint(p.title, p.year)
        if fp in seen_fingerprints:
            logger.debug("Dedup (title): %s", p.title[:60])
            continue

        if doi:
            seen_dois.add(doi)
        seen_fingerprints.add(fp)
        unique.append(p)

    logger.info("Dedup: %d → %d papers", len(papers), len(unique))
    return unique


def rank_papers(
    papers: list[Paper],
    query: str,
    year_start: int = 2000,
    year_end: int = 2026,
    max_papers: int = 20,
) -> list[Paper]:
    """
    Score and rank papers by relevance and recency.

    Scoring (additive):
    - Keyword match in title (3 pts each, max 15)
    - Keyword match in abstract (1 pt each, max 10)
    - Recency bonus (papers ≥ 2020 get +5)
    - Citation count bonus (log scale, max 10)
    - Has DOI (+2)
    - Has abstract (+2)

    Parameters
    ----------
    papers     : Deduplicated paper list.
    query      : Original research question for keyword extraction.
    year_start : Exclude papers before this year.
    year_end   : Exclude papers after this year.
    max_papers : Return at most this many papers.

    Returns
    -------
    Top-ranked papers, sorted best-first.
    """
    import math

    # Extract keywords from query (words > 4 chars)
    keywords = [
        w.lower() for w in re.findall(r"\b[a-zA-Z]{4,}\b", query)
    ]

    scored: list[tuple[float, Paper]] = []
    for p in papers:
        # Year filter
        if p.year and not (year_start <= p.year <= year_end):
            continue

        score = 0.0
        title_l = (p.title or "").lower()
        abstract_l = (p.abstract or "").lower()

        for kw in keywords:
            if kw in title_l:
                score += 3
            if kw in abstract_l:
                score += 1

        # Cap keyword contributions
        score = min(score, 25)

        # Recency
        if p.year and p.year >= 2020:
            score += 5
        elif p.year and p.year >= 2015:
            score += 2

        # Citation count (log scale)
        if p.citation_count > 0:
            score += min(math.log10(p.citation_count + 1) * 3, 10)

        # Quality signals
        if p.doi:
            score += 2
        if p.abstract:
            score += 2

        scored.append((score, p))

    scored.sort(key=lambda x: x[0], reverse=True)
    result = [p for _, p in scored[:max_papers]]
    logger.info("Ranked %d → %d papers", len(papers), len(result))
    return result


def paper_to_dict(paper: Paper) -> dict:
    """Convert a Paper dataclass to a plain dict (for JSON serialization)."""
    return asdict(paper)


def truncate(text: str, max_chars: int = 300, suffix: str = "…") -> str:
    """Truncate text to max_chars with a suffix."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars - len(suffix)] + suffix


def _title_fingerprint(title: str, year: int) -> str:
    """Create a stable fingerprint from normalized title + year."""
    normalized = re.sub(r"[^a-z0-9]", "", (title or "").lower())
    raw = f"{normalized}:{year}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]
