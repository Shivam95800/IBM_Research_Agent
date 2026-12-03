"""
tools/reference_manager.py – Reference deduplication, storage, and export.

Supports BibTeX, APA 7th, and IEEE citation format export.
"""

from __future__ import annotations

import hashlib
import logging
import re
from copy import deepcopy
from typing import Literal

from tools.arxiv_search import Paper

logger = logging.getLogger(__name__)

CitationFormat = Literal["bibtex", "apa", "ieee"]


class ReferenceManager:
    """
    Manages a deduplicated collection of Paper references and exports them.

    Deduplication is performed by DOI (preferred) or title+year fingerprint.
    """

    def __init__(self) -> None:
        self._papers: dict[str, Paper] = {}  # key → Paper

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def add(self, paper: Paper) -> str:
        """Add a paper; return its stable key."""
        key = self._make_key(paper)
        if key not in self._papers:
            self._papers[key] = deepcopy(paper)
            logger.debug("Reference added: %s", paper.title[:60])
        return key

    def add_many(self, papers: list[Paper]) -> None:
        """Add multiple papers at once."""
        for p in papers:
            self.add(p)

    def remove(self, key: str) -> None:
        self._papers.pop(key, None)

    def clear(self) -> None:
        self._papers.clear()

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    @property
    def papers(self) -> list[Paper]:
        return list(self._papers.values())

    def __len__(self) -> int:
        return len(self._papers)

    def get_by_key(self, key: str) -> Paper | None:
        return self._papers.get(key)

    def find_by_title(self, title: str) -> Paper | None:
        """Case-insensitive title search."""
        tl = title.strip().lower()
        for p in self._papers.values():
            if p.title.strip().lower() == tl:
                return p
        return None

    def contains_doi(self, doi: str) -> bool:
        doi = (doi or "").strip().lower()
        return any(
            (p.doi or "").strip().lower() == doi
            for p in self._papers.values()
            if doi
        )

    # ------------------------------------------------------------------
    # Export helpers
    # ------------------------------------------------------------------

    def export(self, fmt: CitationFormat = "apa") -> str:
        """Export all references in the requested format."""
        if fmt == "bibtex":
            return self._export_bibtex()
        if fmt == "ieee":
            return self._export_ieee()
        return self._export_apa()

    def _export_apa(self) -> str:
        lines: list[str] = []
        for i, p in enumerate(sorted(self._papers.values(), key=lambda x: x.year or 0, reverse=True), 1):
            authors_str = _apa_authors(p.authors)
            doi_part = f" https://doi.org/{p.doi}" if p.doi else (f" {p.url}" if p.url else "")
            venue_part = f" *{p.venue}*." if p.venue else ""
            lines.append(
                f"{i}. {authors_str} ({p.year or 'n.d.'}). {p.title}.{venue_part}{doi_part}"
            )
        return "\n\n".join(lines)

    def _export_ieee(self) -> str:
        lines: list[str] = []
        for i, p in enumerate(sorted(self._papers.values(), key=lambda x: x.year or 0, reverse=True), 1):
            authors_str = ", ".join(p.authors[:6])
            if len(p.authors) > 6:
                authors_str += " et al."
            venue_part = f" in *{p.venue}*," if p.venue else ","
            doi_part = f" doi: {p.doi}." if p.doi else (f" {p.url}." if p.url else ".")
            lines.append(
                f"[{i}] {authors_str}, \"{p.title},{venue_part} {p.year or 'n.d.'}.{doi_part}"
            )
        return "\n\n".join(lines)

    def _export_bibtex(self) -> str:
        entries: list[str] = []
        for p in self._papers.values():
            key = _bibtex_key(p)
            authors_bib = " and ".join(p.authors) if p.authors else "Unknown"
            venue_field = f"  journal = {{{p.venue}}},\n" if p.venue else ""
            doi_field = f"  doi = {{{p.doi}}},\n" if p.doi else ""
            url_field = f"  url = {{{p.url}}},\n" if p.url else ""
            abstract_field = f"  abstract = {{{p.abstract[:300]}}},\n" if p.abstract else ""
            entries.append(
                f"@article{{{key},\n"
                f"  title = {{{p.title}}},\n"
                f"  author = {{{authors_bib}}},\n"
                f"  year = {{{p.year or 'n.d.'}}},\n"
                f"{venue_field}"
                f"{doi_field}"
                f"{url_field}"
                f"{abstract_field}"
                f"}}"
            )
        return "\n\n".join(entries)

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    @staticmethod
    def _make_key(paper: Paper) -> str:
        if paper.doi:
            return f"doi:{paper.doi.strip().lower()}"
        fp = f"{paper.title.strip().lower()}:{paper.year}"
        return "hash:" + hashlib.md5(fp.encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def _apa_authors(authors: list[str]) -> str:
    if not authors:
        return "Unknown"
    formatted: list[str] = []
    for name in authors[:7]:
        parts = name.rsplit(" ", 1)
        if len(parts) == 2:
            formatted.append(f"{parts[1]}, {parts[0][0]}.")
        else:
            formatted.append(name)
    if len(authors) > 7:
        formatted.append("... " + _apa_authors([authors[-1]]))
    if len(formatted) > 1:
        return ", ".join(formatted[:-1]) + f", & {formatted[-1]}"
    return formatted[0]


def _bibtex_key(paper: Paper) -> str:
    first_author = paper.authors[0].split()[-1] if paper.authors else "Unknown"
    # Remove non-ASCII
    first_author = re.sub(r"[^a-zA-Z]", "", first_author)
    first_word = re.sub(r"[^a-zA-Z]", "", paper.title.split()[0]) if paper.title else "Untitled"
    return f"{first_author}{paper.year or 'nd'}{first_word}"
