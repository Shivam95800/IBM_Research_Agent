"""
tools/pdf_parser.py – PDF/text parser using PyMuPDF (fitz).

Extracts text from uploaded PDF files with page-level metadata.
Applies basic sanitization before returning content to the agent.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

logger = logging.getLogger(__name__)

try:
    import fitz  # PyMuPDF
    _FITZ_AVAILABLE = True
except ImportError:
    _FITZ_AVAILABLE = False
    logger.warning("PyMuPDF (fitz) not installed – PDF parsing unavailable.")


@dataclass
class ParsedPDF:
    """Result of parsing a PDF file."""

    filename: str = ""
    num_pages: int = 0
    full_text: str = ""
    pages: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    error: str = ""


def parse_pdf(source: Union[str, Path, bytes]) -> ParsedPDF:
    """
    Parse a PDF file or bytes buffer and return a ParsedPDF.

    Parameters
    ----------
    source : Path to a PDF file OR raw bytes of a PDF.

    Returns
    -------
    ParsedPDF with extracted text and metadata.
    """
    if not _FITZ_AVAILABLE:
        return ParsedPDF(error="PyMuPDF is not installed. Run: pip install PyMuPDF")

    result = ParsedPDF()

    try:
        if isinstance(source, (str, Path)):
            doc = fitz.open(str(source))
            result.filename = Path(source).name
        else:
            doc = fitz.open(stream=source, filetype="pdf")
            result.filename = "uploaded.pdf"
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to open PDF: %s", exc)
        return ParsedPDF(error=f"Could not open PDF: {exc}")

    result.num_pages = len(doc)
    meta = doc.metadata or {}
    result.metadata = {
        "title": meta.get("title", ""),
        "author": meta.get("author", ""),
        "subject": meta.get("subject", ""),
        "creator": meta.get("creator", ""),
        "producer": meta.get("producer", ""),
        "creation_date": meta.get("creationDate", ""),
    }

    pages: list[str] = []
    for page in doc:
        text = page.get_text("text")
        # Basic sanitization: normalize whitespace
        text = re.sub(r"\s+", " ", text).strip()
        pages.append(text)

    doc.close()

    result.pages = pages
    result.full_text = "\n\n".join(pages)
    return result


def chunk_text(text: str, chunk_size: int = 3000, overlap: int = 200) -> list[str]:
    """
    Split long text into overlapping chunks suitable for LLM context windows.

    Parameters
    ----------
    text       : Full document text.
    chunk_size : Max characters per chunk.
    overlap    : Character overlap between consecutive chunks.

    Returns
    -------
    List of text chunks.
    """
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks
