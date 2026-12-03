"""
agent/reader.py – Paper Reader agent.

Summarizes each retrieved paper individually (problem, method,
dataset, results, limitations) to stay within model context limits.
"""

from __future__ import annotations

import logging
from typing import Optional

from agent.watsonx_client import get_client
from tools.arxiv_search import Paper

logger = logging.getLogger(__name__)

_SUMMARY_PROMPT = """\
You are ResearchMate, an expert academic research assistant.

Paper:
Title: {title}
Authors: {authors}
Year: {year}
Abstract: {abstract}

Using ONLY the abstract above, write a structured summary with these six sections.
Use the UPPERCASE labels exactly as shown below, each on its own line followed by a colon.

PROBLEM:
[1-2 sentences: what problem does this paper address?]

METHOD:
[2-3 sentences: what approach, model, or technique is used?]

DATASET:
[1 sentence: what dataset(s) are used? If unknown write: Not specified in abstract.]

RESULTS:
[2 sentences: what are the key quantitative or qualitative findings?]

LIMITATIONS:
[1-2 sentences: what limitations or future work are mentioned? If unknown write: Not specified in abstract.]

RELEVANCE:
[1 sentence: why is this paper relevant to "{question}"?]

Do not add any other sections or commentary. Base everything only on the abstract provided.
"""


def summarize_paper(paper: Paper, research_question: str) -> dict:
    """
    Summarize a single paper using the LLM.

    Parameters
    ----------
    paper             : Paper to summarize.
    research_question : The original research question (for relevance framing).

    Returns
    -------
    Dict with keys: problem, method, dataset, results, limitations, relevance.
    """
    if not paper.abstract:
        logger.debug("No abstract for '%s'; skipping LLM summary.", paper.title[:60])
        return {
            "problem": "Abstract not available.",
            "method": "Abstract not available.",
            "dataset": "Not specified.",
            "results": "Abstract not available.",
            "limitations": "Not specified.",
            "relevance": "Cannot determine without abstract.",
        }

    client = get_client()
    prompt = _SUMMARY_PROMPT.format(
        title=paper.title,
        authors=", ".join(paper.authors[:5]),
        year=paper.year or "Unknown",
        venue=paper.venue or "Unknown",
        abstract=paper.abstract[:2000],
        question=research_question[:300],
    )

    logger.info("Reading paper: %s", paper.title[:70])
    try:
        raw = client.generate(prompt, max_new_tokens=600, temperature=0.2)
    except Exception as exc:
        logger.error("Reader LLM error for '%s': %s", paper.title[:40], exc)
        return _error_summary(str(exc))

    return _parse_summary(raw)


def summarize_papers_batch(
    papers: list[Paper],
    research_question: str,
    progress_callback=None,
) -> list[Paper]:
    """
    Summarize a list of papers in-place (sets paper.summary on each).

    Parameters
    ----------
    papers             : List of Paper objects to summarize.
    research_question  : The original research question.
    progress_callback  : Optional callable(current, total, paper_title) for UI updates.

    Returns
    -------
    Same list with paper.summary populated.
    """
    total = len(papers)
    for i, paper in enumerate(papers):
        if progress_callback:
            progress_callback(i, total, paper.title)
        paper.summary = summarize_paper(paper, research_question)
    return papers


def summarize_pdf_chunks(
    chunks: list[str],
    filename: str,
    research_question: str,
) -> str:
    """
    Summarize a PDF provided as text chunks (for uploaded papers).

    Each chunk is summarized individually, then a final combined summary
    is generated from the per-chunk summaries.

    Parameters
    ----------
    chunks            : List of text chunks from pdf_parser.chunk_text().
    filename          : Original filename for context.
    research_question : User's question or "Summarize this paper."

    Returns
    -------
    Combined summary string.
    """
    client = get_client()
    chunk_summaries: list[str] = []

    for i, chunk in enumerate(chunks[:8]):  # cap at 8 chunks to manage tokens
        prompt = (
            f"You are summarizing chunk {i+1}/{min(len(chunks), 8)} of a paper titled '{filename}'.\n"
            f"Provide a 2-3 sentence factual summary of the content below.\n"
            f"Do not add information not present in the text.\n\n"
            f"TEXT:\n{chunk}\n\nSUMMARY:"
        )
        try:
            summary = client.generate(prompt, max_new_tokens=250, temperature=0.2)
            chunk_summaries.append(summary.strip())
        except Exception as exc:
            logger.warning("Chunk %d summary failed: %s", i, exc)

    if not chunk_summaries:
        return "Could not generate summary (LLM unavailable)."

    # Combine chunk summaries
    combined_input = "\n\n".join(f"[Chunk {i+1}] {s}" for i, s in enumerate(chunk_summaries))
    combine_prompt = (
        f"You have chunk-level summaries of the paper '{filename}'.\n"
        f"The researcher's question is: \"{research_question}\"\n\n"
        f"Chunk summaries:\n{combined_input}\n\n"
        f"Write a coherent 4-6 sentence overall summary of the paper, "
        f"addressing the researcher's question where possible. "
        f"Base your answer only on the chunk summaries provided.\n\nOVERALL SUMMARY:"
    )
    try:
        final = client.generate(combine_prompt, max_new_tokens=500, temperature=0.3)
        return final.strip()
    except Exception as exc:
        logger.error("Combine summary failed: %s", exc)
        return "\n\n".join(chunk_summaries)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

import re as _reader_re

# Maps all label variants Granite might produce → canonical key
_LABEL_MAP: dict[str, str] = {
    "problem": "problem",
    "method": "method",
    "methodology": "method",
    "approach": "method",
    "dataset": "dataset",
    "data": "dataset",
    "results": "results",
    "findings": "results",
    "result": "results",
    "limitations": "limitations",
    "limitation": "limitations",
    "future work": "limitations",
    "relevance": "relevance",
    "relevancy": "relevance",
}

# Pattern: optional **, optional #, label word(s), optional **, colon, optional content
_HEADER_RE = _reader_re.compile(
    r"^[*#\s]*([a-zA-Z][a-zA-Z\s/]{1,20}?)[*#\s]*:\s*(.*)?$"
)


def _parse_summary(raw: str) -> dict:
    """Parse structured LLM summary output into a dict.

    Handles Granite's tendency to use **PROBLEM:** or ## Problem: style headers.
    """
    sections: dict[str, str] = {
        "problem": "", "method": "", "dataset": "",
        "results": "", "limitations": "", "relevance": "",
    }

    current_key: Optional[str] = None

    for line in raw.strip().split("\n"):
        stripped = line.strip()
        if not stripped:
            continue

        # Remove markdown bold/italic wrappers
        clean = _reader_re.sub(r"[*_]{1,2}", "", stripped).strip()

        m = _HEADER_RE.match(clean)
        if m:
            label_raw = m.group(1).strip().lower()
            rest = (m.group(2) or "").strip()
            # Match label to canonical key
            matched_key: Optional[str] = None
            for label, key in _LABEL_MAP.items():
                if label_raw == label or label_raw.startswith(label):
                    matched_key = key
                    break
            if matched_key:
                current_key = matched_key
                if rest:
                    sections[current_key] = rest
                continue

        # Continuation line
        if current_key:
            sections[current_key] = (
                (sections[current_key] + " " + clean).strip()
                if sections[current_key]
                else clean
            )

    # Fallback: if any section is still empty, fill with defaults
    for k in sections:
        if not sections[k]:
            sections[k] = "Not specified in abstract."

    return sections


def _error_summary(error_msg: str) -> dict:
    return {
        "problem": f"Error generating summary: {error_msg[:100]}",
        "method": "Not available.",
        "dataset": "Not available.",
        "results": "Not available.",
        "limitations": "Not available.",
        "relevance": "Not available.",
    }
