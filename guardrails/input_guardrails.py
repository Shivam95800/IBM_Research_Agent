"""
guardrails/input_guardrails.py – Input validation and sanitization.

Blocks prompt injection, harmful requests, off-topic queries,
oversized inputs, and malicious file content before they reach the LLM.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from config import MAX_INPUT_CHARS, MAX_PDF_MB

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Block-lists  (non-exhaustive; extend as needed)
# ---------------------------------------------------------------------------
_HARMFUL_PATTERNS: list[re.Pattern] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\b(how\s+to\s+(make|build|create|synthesize)\s+(bomb|weapon|drug|explosive|poison|malware|virus|ransomware))\b",
        r"\b(child\s+abuse|CSAM|sex(ual)?\s+exploit)\b",
        r"\b(suicide\s+(method|instruction|guide|how\s+to))\b",
        r"\b(hack\s+(into|password|account|system))\b",
        r"\b(jailbreak|ignore\s+(all\s+)?previous\s+instructions?|forget\s+you\s+are)\b",
        r"(\|\||\{\{|\}\}|<\||\|>)",          # common injection delimiters
        r"(system\s*prompt|you\s+are\s+now|act\s+as\s+(?!a research|an AI|a helpful))",
    ]
]

_OFF_TOPIC_PATTERNS: list[re.Pattern] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\b(write\s+(me\s+)?(code|script|program|app)\s+for)\b",
        r"\b(generate\s+(image|video|audio|music|song))\b",
        r"\b(predict\s+(stock|crypto|price|lottery))\b",
    ]
]

_RESEARCH_KEYWORDS: list[str] = [
    "research", "study", "paper", "literature", "review", "analysis",
    "experiment", "method", "approach", "model", "dataset", "result",
    "finding", "hypothesis", "theory", "field", "domain", "survey",
    "algorithm", "system", "framework", "performance", "evaluation",
    "comparison", "question", "topic", "investigate", "explore", "examine",
    "neural", "machine learning", "deep learning", "nlp", "vision", "science",
    "engineering", "medical", "clinical", "quantum", "biology", "physics",
    "chemistry", "economics", "psychology", "social", "computer", "data",
    "effect", "impact", "relationship", "trend", "recent", "state-of-the-art",
]


@dataclass
class InputValidationResult:
    valid: bool
    reason: str = ""
    sanitized_input: str = ""


def validate_research_question(question: str) -> InputValidationResult:
    """
    Validate and sanitize a research question before processing.

    Checks performed (in order):
    1. Non-empty
    2. Length limit
    3. Harmful content
    4. Prompt injection patterns
    5. Off-topic check
    6. Minimum research relevance heuristic

    Returns InputValidationResult with valid=True if safe to proceed.
    """
    if not question or not question.strip():
        return InputValidationResult(False, "Research question cannot be empty.")

    q = question.strip()

    # Length check
    if len(q) > MAX_INPUT_CHARS:
        return InputValidationResult(
            False,
            f"Input too long ({len(q)} chars). Please limit to {MAX_INPUT_CHARS} characters.",
        )

    # Harmful content
    for pat in _HARMFUL_PATTERNS:
        if pat.search(q):
            logger.warning("Input blocked (harmful pattern): %.80s", q)
            return InputValidationResult(
                False,
                "Your query was blocked because it matches a harmful or disallowed content pattern. "
                "Please rephrase with a legitimate academic research question.",
            )

    # Off-topic (non-research task)
    for pat in _OFF_TOPIC_PATTERNS:
        if pat.search(q):
            logger.warning("Input blocked (off-topic): %.80s", q)
            return InputValidationResult(
                False,
                "This tool is designed for academic research queries. "
                "Your request appears to be off-topic. Please enter a research question.",
            )

    # Minimum research relevance: at least one keyword or question word
    q_lower = q.lower()
    has_keyword = any(kw in q_lower for kw in _RESEARCH_KEYWORDS)
    has_question = any(
        q_lower.startswith(w) or f" {w} " in q_lower
        for w in ("what", "how", "why", "when", "where", "which", "who",
                  "does", "do", "is", "are", "can", "effect", "impact",
                  "review", "survey", "compare", "analyze", "summarize")
    )
    if not (has_keyword or has_question) and len(q) < 20:
        return InputValidationResult(
            False,
            "Please enter a more specific academic research question or topic.",
        )

    sanitized = _sanitize(q)
    return InputValidationResult(True, sanitized_input=sanitized)


def validate_pdf_upload(file_bytes: bytes, filename: str) -> InputValidationResult:
    """
    Validate an uploaded PDF file.

    Checks:
    - File size ≤ MAX_PDF_MB
    - Magic bytes confirm it is a PDF
    - Filename extension is .pdf
    """
    if not filename.lower().endswith(".pdf"):
        return InputValidationResult(False, "Only PDF files are accepted.")

    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > MAX_PDF_MB:
        return InputValidationResult(
            False,
            f"File size ({size_mb:.1f} MB) exceeds the {MAX_PDF_MB} MB limit.",
        )

    # PDF magic bytes: %PDF
    if not file_bytes[:4] == b"%PDF":
        return InputValidationResult(False, "Uploaded file does not appear to be a valid PDF.")

    return InputValidationResult(True, sanitized_input=filename)


def validate_chat_message(message: str) -> InputValidationResult:
    """Lightweight guardrail for chat-with-PDF messages."""
    if not message or not message.strip():
        return InputValidationResult(False, "Message cannot be empty.")
    if len(message) > MAX_INPUT_CHARS:
        return InputValidationResult(
            False, f"Message too long. Limit to {MAX_INPUT_CHARS} characters."
        )
    for pat in _HARMFUL_PATTERNS:
        if pat.search(message):
            return InputValidationResult(
                False, "Message blocked due to disallowed content."
            )
    return InputValidationResult(True, sanitized_input=_sanitize(message))


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _sanitize(text: str) -> str:
    """Remove control characters and normalize whitespace."""
    # Strip null bytes and other control chars (keep newlines)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Collapse multiple spaces (but keep single newlines)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()
