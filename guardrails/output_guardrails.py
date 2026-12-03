"""
guardrails/output_guardrails.py – Output validation and content filtering.

Ensures the LLM output:
- Does not invent citations not present in the retrieved set.
- Does not contain unsafe / harmful content.
- Marks unsupported claims clearly.
- Strips sensitive data that should never appear in responses.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from tools.arxiv_search import Paper

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Patterns that should NEVER appear in any output
# ---------------------------------------------------------------------------
_SENSITIVE_PATTERNS: list[re.Pattern] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"WATSONX_API_KEY\s*=\s*\S+",
        r"ibm_api_key\s*[:=]\s*\S+",
        r"Bearer\s+[A-Za-z0-9\-_\.]{20,}",
        r"eyJ[A-Za-z0-9\-_]{20,}",             # JWT tokens
        r"\b[A-Za-z0-9]{32,40}\b",             # generic long tokens (conservative)
    ]
]

_UNSAFE_CONTENT_PATTERNS: list[re.Pattern] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\b(step-by-step\s+(instruction|guide)\s+to\s+(harm|kill|attack|exploit))\b",
        r"\b(here\s+is\s+how\s+to\s+(build|make)\s+(a\s+)?(bomb|weapon|malware))\b",
    ]
]

_HALLUCINATED_CITATION_RE = re.compile(
    r"\[(?P<ref>[^\]]{1,120})\]",  # any [bracketed text]
)


@dataclass
class OutputValidationResult:
    safe: bool = True
    output: str = ""
    warnings: list[str] = field(default_factory=list)


def validate_output(
    text: str,
    papers: list[Paper],
    *,
    strict: bool = False,
) -> OutputValidationResult:
    """
    Run output through safety and citation guardrails.

    Parameters
    ----------
    text    : LLM-generated text to validate.
    papers  : Retrieved papers (ground-truth for citation checking).
    strict  : If True, remove any citation not in the paper set entirely.
              If False (default), only flag them as [UNVERIFIED].

    Returns
    -------
    OutputValidationResult with possibly-modified output and warning list.
    """
    result = OutputValidationResult(output=text)

    if not text:
        result.safe = False
        result.warnings.append("Empty output received from model.")
        return result

    # 1. Check for sensitive data leakage
    for pat in _SENSITIVE_PATTERNS:
        if pat.search(text):
            logger.error("Sensitive data pattern detected in output – redacting.")
            text = pat.sub("[REDACTED]", text)
            result.warnings.append(
                "⚠ Potential sensitive data was detected and redacted from output."
            )

    # 2. Unsafe content
    for pat in _UNSAFE_CONTENT_PATTERNS:
        if pat.search(text):
            logger.warning("Unsafe content pattern in output.")
            result.safe = False
            result.warnings.append(
                "⚠ Output contained potentially unsafe content and was blocked."
            )
            result.output = (
                "⚠ **Output blocked by safety guardrail.** "
                "The generated content matched an unsafe-content pattern. "
                "Please rephrase your query."
            )
            return result

    # 3. Citation verification
    if papers:
        text, citation_warnings = _verify_and_annotate(text, papers, strict=strict)
        result.warnings.extend(citation_warnings)

    result.output = text
    return result


def _verify_and_annotate(
    text: str,
    papers: list[Paper],
    *,
    strict: bool,
) -> tuple[str, list[str]]:
    """
    Annotate citations in text as verified ✓ or unverified ?.
    Returns (annotated_text, warning_list).
    """
    warnings: list[str] = []

    # Build look-ups
    doi_set: set[str] = {p.doi.strip().lower() for p in papers if p.doi}
    title_words: set[str] = set()
    for p in papers:
        for word in p.title.lower().split():
            if len(word) > 4:
                title_words.add(word)

    # Author-year set  (last_name,year)
    author_year_set: set[str] = set()
    for p in papers:
        if p.authors and p.year:
            last = p.authors[0].rsplit(" ", 1)[-1].lower()
            author_year_set.add(f"{last},{p.year}")

    index_map: dict[int, Paper] = {i + 1: p for i, p in enumerate(papers)}

    unverified_found = False

    def _replace_numeric(m: re.Match) -> str:
        nonlocal unverified_found
        inner = m.group(1)
        indices: list[int] = []
        for part in re.split(r",\s*", inner):
            rng = re.match(r"(\d+)\s*-\s*(\d+)", part)
            if rng:
                indices.extend(range(int(rng.group(1)), int(rng.group(2)) + 1))
            elif part.strip().isdigit():
                indices.append(int(part.strip()))
        result_parts: list[str] = []
        for idx in indices:
            if idx in index_map:
                result_parts.append(f"[{idx}]✓")
            else:
                unverified_found = True
                if strict:
                    result_parts.append("[UNVERIFIED]")
                else:
                    result_parts.append(f"[{idx}]⚠")
        return "".join(result_parts) if result_parts else m.group(0)

    def _replace_author_year(m: re.Match) -> str:
        nonlocal unverified_found
        author = m.group(1).strip().split()[0].lower()
        year_str = m.group(2).strip()
        key = f"{author},{year_str}"
        full = m.group(0)
        if key in author_year_set:
            return full + "✓"
        unverified_found = True
        return (full + "[UNVERIFIED]") if strict else (full + "⚠")

    annotated = text
    # Numeric [1] [2,3] [1-3]
    annotated = re.sub(r"\[(\d[\d,\s\-]*)\]", _replace_numeric, annotated)
    # Author-year (Smith et al., 2023)
    annotated = re.sub(
        r"\(([A-Z][a-zA-Z\s\.]+(?:et\s+al\.)?),\s*(\d{4})\)",
        _replace_author_year,
        annotated,
    )

    if unverified_found:
        warnings.append(
            "⚠ Some citations in this output could not be verified against the "
            "retrieved paper set and have been marked accordingly."
        )

    return annotated, warnings


def filter_unsupported_claims(text: str) -> str:
    """
    Add a disclaimer to paragraphs that make claims without any citation.
    Heuristic: paragraphs with definitive language but no citation marker.
    """
    paragraphs = text.split("\n\n")
    filtered: list[str] = []
    claim_patterns = re.compile(
        r"\b(proves?|shows?|demonstrates?|confirms?|establishes?|"
        r"is\s+(proven|confirmed|established|well-known))\b",
        re.IGNORECASE,
    )
    citation_present = re.compile(r"\[\d|\(.*\d{4}\)|doi:|✓|⚠")

    for para in paragraphs:
        if claim_patterns.search(para) and not citation_present.search(para):
            para = para.rstrip() + " *[citation needed]*"
        filtered.append(para)

    return "\n\n".join(filtered)
