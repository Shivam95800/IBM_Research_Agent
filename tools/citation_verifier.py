"""
tools/citation_verifier.py – Verifies that every citation in generated output
exists in the retrieved paper set.

Every claim in the generated text should link to a real paper from the
retrieved set. This module parses citation markers (e.g., [1], [Author, Year],
or bare DOIs) and cross-checks them against the reference manager.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from tools.arxiv_search import Paper

logger = logging.getLogger(__name__)


@dataclass
class VerificationResult:
    """Outcome of verifying citations in a text block."""

    text_with_badges: str = ""          # original text with [✓] / [?] markers
    verified_keys: list[str] = field(default_factory=list)
    unverified_keys: list[str] = field(default_factory=list)
    all_verified: bool = False


def verify_citations(
    text: str,
    papers: list[Paper],
) -> VerificationResult:
    """
    Scan *text* for citation markers and check each against *papers*.

    Supported citation patterns:
      - Numeric:  [1], [2,3], [1-3]
      - Author-year: (Smith et al., 2023), (Jones, 2021)
      - DOI inline: doi:10.xxx/yyy

    Parameters
    ----------
    text   : Generated text to verify.
    papers : Retrieved papers (the ground-truth set).

    Returns
    -------
    VerificationResult with annotated text and lists of keys.
    """
    result = VerificationResult(text_with_badges=text)
    if not papers:
        return result

    # Build lookup structures
    doi_set: set[str] = {p.doi.strip().lower() for p in papers if p.doi}
    # Map numeric index to paper (1-based, as typically output by LLMs)
    index_map: dict[int, Paper] = {i + 1: p for i, p in enumerate(papers)}

    # Build author-year set
    author_year_set: set[str] = set()
    for p in papers:
        if p.authors and p.year:
            last = p.authors[0].rsplit(" ", 1)[-1].lower()
            author_year_set.add(f"{last},{p.year}")

    verified_keys: list[str] = []
    unverified_keys: list[str] = []

    def _check_numeric(m: re.Match) -> str:
        inner = m.group(1)
        # expand ranges like 1-3
        indices: list[int] = []
        for part in re.split(r",\s*", inner):
            rng = re.match(r"(\d+)\s*-\s*(\d+)", part)
            if rng:
                indices.extend(range(int(rng.group(1)), int(rng.group(2)) + 1))
            elif part.strip().isdigit():
                indices.append(int(part.strip()))
        badges: list[str] = []
        for idx in indices:
            if idx in index_map:
                key = f"num:{idx}"
                verified_keys.append(key)
                badges.append(f"[{idx}]✓")
            else:
                key = f"num:{idx}"
                unverified_keys.append(key)
                badges.append(f"[{idx}]?")
        return "".join(badges) if badges else m.group(0)

    def _check_author_year(m: re.Match) -> str:
        author = m.group(1).strip().split()[0].lower()
        year_str = m.group(2).strip()
        key = f"{author},{year_str}"
        full_match = m.group(0)
        if key in author_year_set:
            verified_keys.append(key)
            return full_match + "✓"
        unverified_keys.append(key)
        return full_match + "?"

    def _check_doi(m: re.Match) -> str:
        doi = m.group(1).strip().lower()
        full_match = m.group(0)
        if doi in doi_set:
            verified_keys.append(doi)
            return full_match + "✓"
        unverified_keys.append(doi)
        return full_match + "?"

    annotated = text
    # DOI pattern first (most specific)
    annotated = re.sub(
        r"doi:\s*(10\.\S+)", _check_doi, annotated, flags=re.IGNORECASE
    )
    # Numeric citations [1], [1,2], [1-3]
    annotated = re.sub(r"\[(\d[\d,\s\-]*)\]", _check_numeric, annotated)
    # Author-year  (Smith et al., 2023)  or  (Jones, 2021)
    annotated = re.sub(
        r"\(([A-Z][a-zA-Z\s]+(?:et al\.)?),\s*(\d{4})\)",
        _check_author_year,
        annotated,
    )

    result.text_with_badges = annotated
    result.verified_keys = list(dict.fromkeys(verified_keys))
    result.unverified_keys = list(dict.fromkeys(unverified_keys))
    result.all_verified = len(unverified_keys) == 0 and len(verified_keys) > 0
    return result


def remove_unverified_citations(text: str, papers: list[Paper]) -> str:
    """
    Return text with unverified citation markers replaced by [UNVERIFIED].
    Use this as a hard guardrail before displaying output.
    """
    result = verify_citations(text, papers)
    # Replace ? markers with [UNVERIFIED]
    cleaned = result.text_with_badges.replace("?", "[UNVERIFIED]")
    # Clean up ✓ → nothing (or keep as is)
    return cleaned
