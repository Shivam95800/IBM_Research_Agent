"""
agent/planner.py – Research Planner.

Breaks a broad research question into focused sub-questions and
generates specific search queries for each academic source.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from agent.watsonx_client import get_client

logger = logging.getLogger(__name__)


@dataclass
class ResearchPlan:
    """Output of the planner stage."""

    original_question: str = ""
    sub_questions: list[str] = field(default_factory=list)
    search_queries: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    rationale: str = ""


_PLAN_PROMPT = """\
You are ResearchMate, an expert academic research assistant.

Research question: {question}

Plan a comprehensive literature search using EXACTLY this format. Do not add any text before or after. Use UPPERCASE section headers exactly as shown:

SUB-QUESTIONS:
1. [first focused sub-question that decomposes the main question]
2. [second focused sub-question]
3. [third focused sub-question]
4. [fourth focused sub-question]
5. [fifth focused sub-question]

SEARCH QUERIES:
1. [short academic search query for arXiv/Semantic Scholar]
2. [second search query using different key terms]
3. [third search query focusing on methods]
4. [fourth search query focusing on applications or datasets]

KEYWORDS:
[8-12 comma-separated technical terms from the domain]

RATIONALE:
[Two sentences describing the search strategy and why these queries cover the topic well]
"""


def plan_research(question: str) -> ResearchPlan:
    """
    Use the LLM to decompose a research question into a structured plan.

    Parameters
    ----------
    question : The researcher's input question.

    Returns
    -------
    ResearchPlan with sub_questions, search_queries, keywords, and rationale.
    """
    client = get_client()
    prompt = _PLAN_PROMPT.format(question=question)

    logger.info("Planner: generating research plan for question (%.80s…)", question)
    try:
        raw = client.generate(prompt, max_new_tokens=1024, temperature=0.3)
    except Exception as exc:
        logger.error("Planner LLM call failed: %s", exc)
        return _fallback_plan(question)

    return _parse_plan(raw, question)


# Flexible section-header patterns for Granite model output variations
import re as _re

_SECTION_PATTERNS = {
    "sub": _re.compile(
        r"^[*#\s]*sub[\s\-_]?questions?\s*:?\s*$", _re.IGNORECASE
    ),
    "queries": _re.compile(
        r"^[*#\s]*search[\s\-_]?queries?\s*:?\s*$", _re.IGNORECASE
    ),
    "keywords": _re.compile(
        r"^[*#\s]*keywords?\s*:?\s*$", _re.IGNORECASE
    ),
    "rationale": _re.compile(
        r"^[*#\s]*rationale\s*:?\s*$", _re.IGNORECASE
    ),
}

# Inline header pattern  e.g. "SUB-QUESTIONS: 1. What..."  or  "**Keywords:** term1, term2"
_INLINE_SECTION_RE = _re.compile(
    r"^[*#\s]*(sub[\s\-_]?questions?|search[\s\-_]?queries?|keywords?|rationale)\s*:\s*(.+)",
    _re.IGNORECASE,
)


def _detect_section(text: str) -> str | None:
    """Return section key if text matches a known section header, else None."""
    for key, pat in _SECTION_PATTERNS.items():
        if pat.match(text.strip()):
            return key
    return None


def _parse_plan(raw: str, question: str) -> ResearchPlan:
    """Parse structured LLM response into a ResearchPlan.

    Handles both clean uppercase headers and Granite's tendency to output
    markdown bold headers, mixed-case, or inline content after the header.
    """
    plan = ResearchPlan(original_question=question)

    lines = raw.strip().split("\n")
    section: str | None = None

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue

        # Remove markdown bold/italic wrappers for matching  ** or __
        clean = _re.sub(r"[*_]{1,2}", "", stripped).strip()

        # 1. Pure section header on its own line?
        detected = _detect_section(clean)
        if detected:
            section = detected
            continue

        # 2. Inline header + content on same line?  e.g. "Keywords: a, b, c"
        m = _INLINE_SECTION_RE.match(clean)
        if m:
            label_raw = m.group(1).lower().replace(" ", "").replace("-", "").replace("_", "")
            rest = m.group(2).strip()
            if "subquestion" in label_raw:
                section = "sub"
                text = _strip_numbering(rest)
                if text:
                    plan.sub_questions.append(text)
                continue
            elif "searchquer" in label_raw:
                section = "queries"
                text = _strip_numbering(rest)
                if text:
                    plan.search_queries.append(text)
                continue
            elif "keyword" in label_raw:
                section = "keywords"
                kws = [k.strip() for k in rest.split(",") if k.strip()]
                plan.keywords.extend(kws)
                continue
            elif "rationale" in label_raw:
                section = "rationale"
                plan.rationale = rest
                continue

        # 3. Content line — route to current section
        if section == "sub":
            text = _strip_numbering(clean)
            if text:
                plan.sub_questions.append(text)
        elif section == "queries":
            text = _strip_numbering(clean)
            if text:
                plan.search_queries.append(text)
        elif section == "keywords":
            kws = [k.strip() for k in clean.split(",") if k.strip()]
            plan.keywords.extend(kws)
        elif section == "rationale":
            plan.rationale += (" " + clean) if plan.rationale else clean

    # ── Fallbacks ──────────────────────────────────────────────────────────
    if not plan.sub_questions:
        # Try to extract any numbered lines from the raw output as sub-questions
        numbered = _re.findall(r"^\d+[\.\)]\s+(.+)$", raw, _re.MULTILINE)
        if numbered:
            plan.sub_questions = [n.strip() for n in numbered[:5]]
        else:
            plan.sub_questions = [question]

    if not plan.search_queries:
        # Use first two sub-questions as search queries
        plan.search_queries = plan.sub_questions[:2] + [question]

    if not plan.keywords:
        # Extract longer words from the question as fallback keywords
        plan.keywords = [w for w in _re.findall(r"\b[a-zA-Z]{5,}\b", question)][:10]

    # Deduplicate and cap
    plan.sub_questions = list(dict.fromkeys(plan.sub_questions))[:6]
    plan.search_queries = list(dict.fromkeys(plan.search_queries))[:5]
    plan.keywords = list(dict.fromkeys(plan.keywords))[:12]

    logger.info(
        "Plan: %d sub-questions, %d queries, %d keywords",
        len(plan.sub_questions),
        len(plan.search_queries),
        len(plan.keywords),
    )
    return plan


def _strip_numbering(text: str) -> str:
    """Remove leading '1. ', '2. ', '- ' etc."""
    import re
    return re.sub(r"^[\d]+[\.\)]\s*|^[-•]\s*", "", text).strip()


def _fallback_plan(question: str) -> ResearchPlan:
    """Return a minimal plan when the LLM call fails."""
    words = question.split()
    keywords = [w for w in words if len(w) > 4][:8]
    return ResearchPlan(
        original_question=question,
        sub_questions=[question],
        search_queries=[question, " ".join(keywords[:4])],
        keywords=keywords,
        rationale="Fallback plan: using the original question as the primary search query.",
    )
