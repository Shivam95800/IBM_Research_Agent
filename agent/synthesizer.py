"""
agent/synthesizer.py – Synthesis agent.

Generates literature reviews, comparison tables, research gap analysis,
testable hypotheses, and section drafts from the summarized paper set.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Literal

from agent.watsonx_client import get_client
from tools.arxiv_search import Paper

logger = logging.getLogger(__name__)

OutputType = Literal[
    "literature_review", "summary_table", "hypotheses", "abstract", "related_work"
]


@dataclass
class SynthesisResult:
    """Full synthesis output for a research session."""

    literature_review: str = ""
    summary_table: str = ""       # Markdown table
    research_gaps: str = ""
    hypotheses: str = ""
    section_draft: str = ""       # abstract / introduction / related work
    section_type: str = ""
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_LIT_REVIEW_PROMPT = """\
You are ResearchMate, an expert academic writing assistant.

Research question: "{question}"

The following {n} papers have been retrieved. Each paper is assigned a number.
You MUST cite papers using their number in square brackets, like [1] or [2,3].
Never use author-year style. Never invent papers not listed below.

{paper_summaries}

Write a coherent literature review (400-600 words) covering:
1. Overview of the research landscape
2. Key themes and findings across papers (cite each with [N])
3. Methodological approaches used (cite with [N])
4. Points of agreement and disagreement (cite with [N])
5. Relation to the research question

Format:
- Start with the heading: ## Literature Review
- Use formal academic prose
- Every sentence making a factual claim MUST end with a citation like [1] or [2,3]
- Use only the paper numbers shown above (1 through {n})
"""

_GAPS_HYPOTHESES_PROMPT = """\
You are ResearchMate, an expert academic research assistant.

Research question: "{question}"

Retrieved papers (use these numbers for citations like [1], [2,3]):
{paper_summaries}

Based ONLY on the papers above, write the following two sections:

## Research Gaps
List 3-5 specific gaps or open problems found in this literature.
- Each gap must end with a citation, e.g. [1] or [2,3].
- 2-3 sentences per gap.
- Use only numbers 1 through {n}.

## Testable Hypotheses
Propose 3 original, falsifiable hypotheses to address these gaps.
- Format: "H1: ..." then cite the supporting paper(s) with [N].
- Each hypothesis must cite at least one paper.
- Do not invent papers or results not listed above.
"""

_SECTION_DRAFT_PROMPT = """\
You are ResearchMate, an expert academic writing assistant.

Research question: "{question}"

Retrieved papers (cite using numbers like [1], [2,3] — never author-year):
{paper_summaries}

Write a draft {section_type} section for a research paper on this topic.

Requirements:
- Length: 200-350 words for abstract; 350-500 words for introduction or related work.
- Start with the heading: ## {section_heading}
- Use formal academic language.
- Every factual claim must cite at least one paper using [N] notation.
- Use only paper numbers 1 through {n}. Do NOT invent papers.
"""

_TABLE_PROMPT = """\
You are ResearchMate, an expert academic research assistant.

Research question: "{question}"

Papers (numbered):
{paper_list}

Create a Markdown comparison table with these columns:
| # | Title (short) | Authors | Year | Method | Dataset | Key Result | Limitations |

Rules:
- Use ONLY information from the paper summaries provided.
- Keep each cell concise (max 10 words).
- If information is not available, write "N/A".
- Output ONLY the markdown table, nothing else.
"""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def synthesize(
    papers: list[Paper],
    research_question: str,
    output_types: list[OutputType],
    section_type: str = "abstract",
) -> SynthesisResult:
    """
    Run the synthesis pipeline for the requested output types.

    Parameters
    ----------
    papers            : Summarized Paper objects.
    research_question : The original research question.
    output_types      : Which synthesis outputs to generate.
    section_type      : "abstract" | "introduction" | "related_work"
                        (only used when "abstract" or "related_work" in output_types).

    Returns
    -------
    SynthesisResult with all requested fields populated.
    """
    result = SynthesisResult()
    client = get_client()

    # Build the shared paper summaries block (once, reused across prompts)
    paper_summaries = _build_summary_block(papers)
    paper_list = _build_paper_list(papers)

    if "literature_review" in output_types:
        logger.info("Synthesizer: generating literature review (%d papers)", len(papers))
        prompt = _LIT_REVIEW_PROMPT.format(
            question=research_question,
            n=len(papers),
            paper_summaries=paper_summaries,
        )
        try:
            result.literature_review = client.generate(prompt, max_new_tokens=1500, temperature=0.4)
        except Exception as exc:
            logger.error("Literature review generation failed: %s", exc)
            result.warnings.append(f"Literature review generation failed: {exc}")

    if "summary_table" in output_types or True:  # always generate table
        logger.info("Synthesizer: generating comparison table")
        prompt = _TABLE_PROMPT.format(
            question=research_question,
            paper_list=paper_list,
        )
        try:
            result.summary_table = client.generate(prompt, max_new_tokens=1200, temperature=0.2)
        except Exception as exc:
            logger.error("Table generation failed: %s", exc)
            result.warnings.append(f"Comparison table generation failed: {exc}")

    if "hypotheses" in output_types:
        logger.info("Synthesizer: generating gaps & hypotheses")
        prompt = _GAPS_HYPOTHESES_PROMPT.format(
            question=research_question,
            n=len(papers),
            paper_summaries=paper_summaries,
        )
        try:
            combined = client.generate(prompt, max_new_tokens=1200, temperature=0.5)
            # Split at "## Testable Hypotheses" (case-insensitive search)
            import re as _re
            split_m = _re.search(r"##\s*Testable Hypotheses", combined, _re.IGNORECASE)
            if split_m:
                result.research_gaps = combined[:split_m.start()].strip()
                result.hypotheses = combined[split_m.start():].strip()
            elif _re.search(r"##\s*Research Gaps", combined, _re.IGNORECASE):
                result.research_gaps = combined
            else:
                result.hypotheses = combined
        except Exception as exc:
            logger.error("Gaps/hypotheses generation failed: %s", exc)
            result.warnings.append(f"Gaps & hypotheses generation failed: {exc}")

    if "abstract" in output_types or "related_work" in output_types:
        sec = section_type or ("abstract" if "abstract" in output_types else "related_work")
        headings = {
            "abstract": "Abstract",
            "introduction": "Introduction",
            "related_work": "Related Work",
        }
        heading = headings.get(sec, sec.replace("_", " ").title())
        logger.info("Synthesizer: drafting %s section", sec)
        prompt = _SECTION_DRAFT_PROMPT.format(
            question=research_question,
            n=len(papers),
            paper_summaries=paper_summaries,
            section_type=sec,
            section_heading=heading,
        )
        try:
            result.section_draft = client.generate(prompt, max_new_tokens=800, temperature=0.4)
            result.section_type = sec
        except Exception as exc:
            logger.error("Section draft generation failed: %s", exc)
            result.warnings.append(f"Section draft generation failed: {exc}")

    return result


def answer_pdf_question(
    question: str,
    context: str,
    papers: list[Paper] | None = None,
) -> str:
    """
    Answer a question about an uploaded PDF using retrieved context.

    Parameters
    ----------
    question : User's question.
    context  : Relevant text chunks from the PDF.
    papers   : Optional retrieved papers for cross-referencing.

    Returns
    -------
    Answer string grounded in the provided context.
    """
    client = get_client()
    papers_note = ""
    if papers:
        papers_note = (
            f"\n\nAdditionally, {len(papers)} related papers have been retrieved. "
            "You may reference them by number if relevant."
        )

    prompt = (
        f"You are ResearchMate, an AI research assistant answering questions about an uploaded paper.\n\n"
        f"RELEVANT CONTEXT FROM THE PAPER:\n{context[:4000]}\n\n"
        f"{papers_note}\n\n"
        f"QUESTION: {question}\n\n"
        f"Answer the question based ONLY on the context provided. "
        f"If the answer is not in the context, say so explicitly. "
        f"Keep your answer concise and accurate.\n\nANSWER:"
    )
    try:
        return client.generate(prompt, max_new_tokens=600, temperature=0.3)
    except Exception as exc:
        logger.error("PDF Q&A generation failed: %s", exc)
        return f"Error generating answer: {exc}"


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _build_summary_block(papers: list[Paper]) -> str:
    """Format paper summaries as a numbered block for LLM prompts."""
    lines: list[str] = []
    for i, p in enumerate(papers, 1):
        s = p.summary or {}
        lines.append(
            f"[{i}] **{p.title}** ({p.year or 'n.d.'})\n"
            f"    Authors: {', '.join(p.authors[:3]) or 'Unknown'}\n"
            f"    Problem: {s.get('problem', 'N/A')}\n"
            f"    Method: {s.get('method', 'N/A')}\n"
            f"    Results: {s.get('results', 'N/A')}\n"
            f"    Limitations: {s.get('limitations', 'N/A')}\n"
        )
    return "\n".join(lines)


def _build_paper_list(papers: list[Paper]) -> str:
    """Compact numbered list for table prompt."""
    lines: list[str] = []
    for i, p in enumerate(papers, 1):
        s = p.summary or {}
        lines.append(
            f"{i}. \"{p.title[:60]}\" ({', '.join(p.authors[:2]) or 'Unknown'}, {p.year or 'n.d.'}) | "
            f"Method: {s.get('method', 'N/A')[:60]} | "
            f"Dataset: {s.get('dataset', 'N/A')[:40]} | "
            f"Results: {s.get('results', 'N/A')[:60]} | "
            f"Limitations: {s.get('limitations', 'N/A')[:50]}"
        )
    return "\n".join(lines)
