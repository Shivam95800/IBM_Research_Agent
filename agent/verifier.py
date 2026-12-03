"""
agent/verifier.py – Citation Verifier agent.

Wraps tools/citation_verifier.py and provides the final
"verify loop" step: post-processes all synthesis outputs to ensure
every citation is grounded in the retrieved paper set.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from agent.synthesizer import SynthesisResult
from tools.arxiv_search import Paper
from tools.citation_verifier import verify_citations, VerificationResult
from guardrails.output_guardrails import validate_output

logger = logging.getLogger(__name__)


@dataclass
class VerifiedOutput:
    """Synthesis output after the verification pass."""

    literature_review: str = ""
    summary_table: str = ""
    research_gaps: str = ""
    hypotheses: str = ""
    section_draft: str = ""
    section_type: str = ""
    # Verification metadata
    lit_review_verification: VerificationResult | None = None
    gaps_verification: VerificationResult | None = None
    hypotheses_verification: VerificationResult | None = None
    draft_verification: VerificationResult | None = None
    all_warnings: list[str] = field(default_factory=list)
    governance_log: list[str] = field(default_factory=list)


def verify_synthesis(
    synthesis: SynthesisResult,
    papers: list[Paper],
) -> VerifiedOutput:
    """
    Run the citation-verification and output-safety pass over all synthesis outputs.

    For each section:
    1. Run output guardrails (safety, sensitive-data).
    2. Run citation verifier (annotate ✓ / ⚠).
    3. Log governance events.

    Parameters
    ----------
    synthesis : Raw SynthesisResult from the synthesizer.
    papers    : Retrieved paper set (ground truth for citation checking).

    Returns
    -------
    VerifiedOutput with annotated text and verification metadata.
    """
    verified = VerifiedOutput(
        section_type=synthesis.section_type,
    )
    verified.all_warnings.extend(synthesis.warnings)

    def _process(text: str, label: str) -> tuple[str, VerificationResult]:
        if not text:
            return text, VerificationResult()
        # Step 1: output guardrails
        gr = validate_output(text, papers, strict=False)
        if not gr.safe:
            verified.all_warnings.extend(gr.warnings)
            verified.governance_log.append(
                f"[GOVERNANCE] {label}: blocked by output guardrail."
            )
            return gr.output, VerificationResult()
        if gr.warnings:
            verified.all_warnings.extend(gr.warnings)

        # Step 2: citation verification
        vr = verify_citations(gr.output, papers)
        verified.governance_log.append(
            f"[GOVERNANCE] {label}: "
            f"{len(vr.verified_keys)} verified, "
            f"{len(vr.unverified_keys)} unverified citations."
        )
        return vr.text_with_badges, vr

    verified.literature_review, verified.lit_review_verification = _process(
        synthesis.literature_review, "Literature Review"
    )
    verified.summary_table = synthesis.summary_table  # table: no inline citations
    verified.research_gaps, verified.gaps_verification = _process(
        synthesis.research_gaps, "Research Gaps"
    )
    verified.hypotheses, verified.hypotheses_verification = _process(
        synthesis.hypotheses, "Hypotheses"
    )
    verified.section_draft, verified.draft_verification = _process(
        synthesis.section_draft, "Section Draft"
    )

    # Log overall governance summary
    total_verified = sum(
        len(v.verified_keys)
        for v in [
            verified.lit_review_verification,
            verified.gaps_verification,
            verified.hypotheses_verification,
            verified.draft_verification,
        ]
        if v
    )
    total_unverified = sum(
        len(v.unverified_keys)
        for v in [
            verified.lit_review_verification,
            verified.gaps_verification,
            verified.hypotheses_verification,
            verified.draft_verification,
        ]
        if v
    )
    verified.governance_log.append(
        f"[GOVERNANCE] Final verification: "
        f"{total_verified} total verified citations, "
        f"{total_unverified} total unverified citations across all sections."
    )

    logger.info(
        "Verifier complete: %d verified, %d unverified citations.",
        total_verified,
        total_unverified,
    )
    return verified
