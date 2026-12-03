"""
app.py – ResearchMate: AI Research Agent
Main Streamlit application entry point.

Run with: streamlit run app.py
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import streamlit as st

# ── Project imports ──────────────────────────────────────────────────────────
import config  # noqa: F401 – ensures .env is loaded first
from agent.planner import ResearchPlan, plan_research
from agent.reader import summarize_papers_batch, summarize_pdf_chunks
from agent.synthesizer import SynthesisResult, synthesize, answer_pdf_question
from agent.verifier import VerifiedOutput, verify_synthesis
from agent.watsonx_client import get_client
from guardrails.input_guardrails import (
    validate_research_question,
    validate_pdf_upload,
    validate_chat_message,
)
from tools.arxiv_search import Paper, search_arxiv
from tools.semantic_scholar import search_semantic_scholar
from tools.openalex_search import search_openalex
from tools.crossref_tool import search_crossref, validate_doi
from tools.pdf_parser import parse_pdf, chunk_text
from tools.reference_manager import ReferenceManager
from utils.cache import cache_get, cache_set, cache_clear_all
from utils.helpers import deduplicate_papers, rank_papers
from utils.export import get_markdown_bytes, get_bibtex_bytes, get_docx_bytes

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════
# Page config (MUST be first Streamlit call)
# ═══════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="ResearchMate – AI Research Agent",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": "https://www.ibm.com/products/watsonx-ai",
        "Report a bug": None,
        "About": (
            "ResearchMate is an autonomous AI research assistant powered by "
            "IBM watsonx.ai and IBM Granite models. It searches open-access "
            "academic sources, summarizes papers, manages references, and drafts "
            "literature reviews — using only verified, retrieved sources."
        ),
    },
)

# ═══════════════════════════════════════════════════════════════════════════
# CSS – Modern, responsive, light/dark aware
# ═══════════════════════════════════════════════════════════════════════════
CUSTOM_CSS = """
<style>
/* ── Variables ─────────────────────────────────────────────── */
:root {
    --primary:   #0f62fe;
    --success:   #198038;
    --warning:   #f1c21b;
    --danger:    #da1e28;
    --muted:     #6f6f6f;
    --surface:   #f4f4f4;
    --border:    #e0e0e0;
    --radius:    8px;
    --font:      'IBM Plex Sans', 'Segoe UI', system-ui, sans-serif;
}
[data-theme="dark"] {
    --surface:   #161616;
    --border:    #393939;
    --muted:     #a8a8a8;
}

/* ── Global ─────────────────────────────────────────────────── */
html, body, [class*="css"]  { font-family: var(--font); }
.block-container { max-width: 1200px; padding-top: 1.5rem; }

/* ── Header banner ───────────────────────────────────────────── */
.rm-header {
    background: linear-gradient(135deg, #0043ce 0%, #0f62fe 60%, #4589ff 100%);
    color: #fff;
    padding: 1.5rem 2rem;
    border-radius: var(--radius);
    margin-bottom: 1.2rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.75rem;
}
.rm-header h1 { margin: 0; font-size: 1.75rem; font-weight: 700; }
.rm-header p  { margin: 0.25rem 0 0; font-size: 0.95rem; opacity: 0.88; }
.rm-badge {
    background: rgba(255,255,255,0.18);
    border: 1px solid rgba(255,255,255,0.35);
    border-radius: 20px;
    padding: 0.3rem 0.9rem;
    font-size: 0.78rem;
    font-weight: 600;
    white-space: nowrap;
}

/* ── Progress steps ──────────────────────────────────────────── */
.rm-steps { display: flex; gap: 0.5rem; flex-wrap: wrap; margin: 0.75rem 0; }
.rm-step {
    padding: 0.3rem 0.9rem;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 600;
    border: 2px solid var(--border);
    color: var(--muted);
    background: var(--surface);
    transition: all .25s;
}
.rm-step.active  { border-color: var(--primary); color: var(--primary); background: #eaf1ff; }
.rm-step.done    { border-color: var(--success); color: #fff; background: var(--success); }
.rm-step.error   { border-color: var(--danger);  color: #fff; background: var(--danger);  }

/* ── Citation badges ─────────────────────────────────────────── */
.badge-verified   { color: #198038; font-weight: 700; font-size: 0.85em; }
.badge-unverified { color: #da1e28; font-weight: 700; font-size: 0.85em; }

/* ── Paper card ──────────────────────────────────────────────── */
.paper-card {
    border: 1px solid var(--border);
    border-left: 4px solid var(--primary);
    border-radius: var(--radius);
    padding: 0.9rem 1rem;
    margin-bottom: 0.6rem;
    background: var(--surface);
}
.paper-card h4 { margin: 0 0 0.3rem; font-size: 0.95rem; }
.paper-card p  { margin: 0; font-size: 0.82rem; color: var(--muted); }

/* ── Warning / disclaimer box ────────────────────────────────── */
.rm-disclaimer {
    border: 1px solid var(--warning);
    border-radius: var(--radius);
    background: #fdf6dd;
    padding: 0.75rem 1rem;
    font-size: 0.82rem;
    color: #4d3800;
    margin-top: 0.5rem;
}
[data-theme="dark"] .rm-disclaimer { background: #2a2000; color: #f1c21b; }

/* ── Footer ──────────────────────────────────────────────────── */
.rm-footer {
    text-align: center;
    color: var(--muted);
    font-size: 0.78rem;
    border-top: 1px solid var(--border);
    padding-top: 0.75rem;
    margin-top: 2rem;
}

/* ── Tabs ────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab"] { font-weight: 600; }

/* ── Sidebar ─────────────────────────────────────────────────── */
section[data-testid="stSidebar"] .block-container { padding-top: 1rem; }

/* ── Responsive ──────────────────────────────────────────────── */
@media (max-width: 768px) {
    .rm-header { flex-direction: column; }
    .rm-header h1 { font-size: 1.3rem; }
    .block-container { padding: 0.5rem; }
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════
# Session state helpers
# ═══════════════════════════════════════════════════════════════════════════
@dataclass
class SessionData:
    """All mutable state for one research session."""
    papers: list[Paper] = field(default_factory=list)
    plan: Optional[ResearchPlan] = None
    synthesis: Optional[SynthesisResult] = None
    verified: Optional[VerifiedOutput] = None
    ref_manager: ReferenceManager = field(default_factory=ReferenceManager)
    history: list[dict] = field(default_factory=list)
    pdf_text: str = ""
    pdf_filename: str = ""
    chat_messages: list[dict] = field(default_factory=list)
    governance_log: list[str] = field(default_factory=list)
    is_running: bool = False
    last_question: str = ""


def init_session() -> None:
    if "session" not in st.session_state:
        st.session_state.session = SessionData()


def get_session() -> SessionData:
    return st.session_state.session  # type: ignore[return-value]


# ═══════════════════════════════════════════════════════════════════════════
# Header
# ═══════════════════════════════════════════════════════════════════════════
def render_header() -> None:
    st.markdown(
        """
        <div class="rm-header">
          <div>
            <h1>🔬 ResearchMate</h1>
            <p>Autonomous AI Research Assistant — plan, search, read, synthesize, verify</p>
          </div>
          <div class="rm-badge">⚡ Powered by IBM watsonx.ai &amp; Granite</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Sidebar
# ═══════════════════════════════════════════════════════════════════════════
def render_sidebar() -> dict:
    """Render sidebar controls; return settings dict."""
    s = get_session()

    with st.sidebar:
        st.markdown("## ⚙️ Settings")

        # Theme note
        st.caption("💡 Use Streamlit's Settings (☰) to toggle Dark Mode.")

        st.divider()

        # --- Search settings ---
        st.markdown("### 📚 Search")
        num_papers = st.slider("Papers per source", 3, 20, 8)
        year_start = st.number_input("Year from", min_value=1990, max_value=2026, value=2018)
        year_end   = st.number_input("Year to",   min_value=1990, max_value=2026, value=2026)

        sources = st.multiselect(
            "Sources to search",
            ["arXiv", "Semantic Scholar", "OpenAlex", "CrossRef"],
            default=["arXiv", "Semantic Scholar", "OpenAlex"],
        )

        st.divider()

        # --- Output settings ---
        st.markdown("### 📄 Output")
        output_types = st.multiselect(
            "Generate",
            ["literature_review", "summary_table", "hypotheses", "abstract", "related_work"],
            default=["literature_review", "summary_table", "hypotheses"],
            format_func=lambda x: x.replace("_", " ").title(),
        )
        section_type = "abstract"
        if "abstract" in output_types or "related_work" in output_types:
            section_type = st.selectbox(
                "Section to draft",
                ["abstract", "introduction", "related_work"],
                format_func=lambda x: x.replace("_", " ").title(),
            )

        citation_format = st.selectbox("Citation format", ["apa", "ieee", "bibtex"])

        st.divider()

        # --- PDF upload ---
        st.markdown("### 📎 Upload Paper (PDF)")
        uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"], label_visibility="collapsed")
        if uploaded_file:
            pdf_bytes = uploaded_file.read()
            val = validate_pdf_upload(pdf_bytes, uploaded_file.name)
            if not val.valid:
                st.error(val.reason)
            else:
                parsed = parse_pdf(pdf_bytes)
                if parsed.error:
                    st.error(f"PDF parse error: {parsed.error}")
                else:
                    s.pdf_text = parsed.full_text
                    s.pdf_filename = uploaded_file.name
                    st.success(f"✅ Loaded: {uploaded_file.name} ({parsed.num_pages} pages)")

        st.divider()

        # --- Session history ---
        st.markdown("### 🕘 Session History")
        if s.history:
            for i, entry in enumerate(reversed(s.history[-5:])):
                with st.expander(f"🔍 {entry['question'][:40]}…", expanded=False):
                    st.caption(f"Papers: {entry['num_papers']} | {entry['timestamp']}")
        else:
            st.caption("No history yet.")

        if st.button("🗑️ Clear Session", use_container_width=True):
            st.session_state.session = SessionData()
            cache_clear_all()
            st.rerun()

        st.divider()

        # --- Credentials status ---
        st.markdown("### 🔑 Connection")
        ok, msg = config.validate_credentials()
        if ok:
            st.success("Credentials found ✓")
        else:
            st.error(msg)

    return {
        "num_papers": num_papers,
        "year_start": int(year_start),
        "year_end": int(year_end),
        "sources": sources,
        "output_types": output_types,
        "section_type": section_type,
        "citation_format": citation_format,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Progress indicator
# ═══════════════════════════════════════════════════════════════════════════
STEPS = ["Planning", "Searching", "Reading", "Synthesizing", "Verifying"]


def render_progress(active: str, done: list[str], error: str = "") -> None:
    badges = []
    for step in STEPS:
        if error and step == active:
            cls = "error"
        elif step in done:
            cls = "done"
        elif step == active:
            cls = "active"
        else:
            cls = ""
        label = ("✓ " if cls == "done" else ("⟳ " if cls == "active" else "")) + step
        badges.append(f'<span class="rm-step {cls}">{label}</span>')
    st.markdown(
        f'<div class="rm-steps">{"".join(badges)}</div>',
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Core pipeline
# ═══════════════════════════════════════════════════════════════════════════
def run_research_pipeline(
    question: str,
    settings: dict,
    progress_placeholder,
    status_placeholder,
) -> None:
    """
    Execute the full Plan → Search → Read → Synthesize → Verify pipeline.
    Updates session state in-place.
    """
    s = get_session()
    s.is_running = True
    done_steps: list[str] = []

    def _status(msg: str) -> None:
        status_placeholder.info(msg)

    def _update_progress(active: str) -> None:
        with progress_placeholder.container():
            render_progress(active, done_steps)

    # ── 1. PLANNING ──────────────────────────────────────────────────────
    _update_progress("Planning")
    _status("🧠 Planning research sub-questions and search queries…")

    try:
        client = get_client()
        ok, msg = client.initialize()
        if not ok:
            status_placeholder.error(f"❌ watsonx.ai connection failed: {msg}")
            return

        plan = plan_research(question)
        s.plan = plan
        s.governance_log.append(
            f"[PLANNER] Generated {len(plan.sub_questions)} sub-questions, "
            f"{len(plan.search_queries)} search queries."
        )
    except Exception as exc:
        status_placeholder.error(f"❌ Planning failed: {exc}")
        return

    done_steps.append("Planning")

    # ── 2. SEARCHING ─────────────────────────────────────────────────────
    _update_progress("Searching")
    _status("🔍 Searching academic sources…")

    all_papers: list[Paper] = []
    sources = settings["sources"]
    n = settings["num_papers"]
    ys, ye = settings["year_start"], settings["year_end"]

    for query in plan.search_queries[:3]:  # limit to 3 queries to manage tokens
        # Check cache first
        for source in sources:
            cache_ns = f"search_{source.lower().replace(' ', '_')}"
            cached = cache_get(cache_ns, query=query, n=n, ys=ys, ye=ye)
            if cached:
                logger.info("Cache hit for %s / %s", source, query[:40])
                # Reconstruct Paper objects from cached dicts
                from dataclasses import fields as dc_fields
                from tools.arxiv_search import Paper as PaperCls
                paper_fields = {f.name for f in dc_fields(PaperCls)}
                reconstructed = [
                    PaperCls(**{k: v for k, v in d.items() if k in paper_fields})
                    for d in cached
                ]
                all_papers.extend(reconstructed)
                continue

            results: list[Paper] = []
            try:
                if source == "arXiv":
                    results = search_arxiv(query, n, ys, ye)
                elif source == "Semantic Scholar":
                    results = search_semantic_scholar(query, n, ys, ye)
                elif source == "OpenAlex":
                    results = search_openalex(query, n, ys, ye)
                elif source == "CrossRef":
                    results = search_crossref(query, n, ys, ye)
            except Exception as exc:
                logger.warning("Search failed (%s / %s): %s", source, query[:40], exc)

            if results:
                from dataclasses import asdict
                cache_set(
                    [asdict(p) for p in results],
                    cache_ns,
                    query=query, n=n, ys=ys, ye=ye,
                )
                all_papers.extend(results)

    # Deduplicate and rank
    deduped = deduplicate_papers(all_papers)
    ranked = rank_papers(deduped, question, ys, ye, max_papers=settings["num_papers"] * 2)

    if not ranked:
        status_placeholder.warning(
            "⚠️ No papers found. Try broadening the year range, adding sources, "
            "or rephrasing the research question."
        )
        return

    s.papers = ranked
    s.ref_manager.clear()
    s.ref_manager.add_many(ranked)
    s.governance_log.append(
        f"[SEARCH] {len(all_papers)} raw → {len(deduped)} deduped → "
        f"{len(ranked)} ranked papers."
    )
    done_steps.append("Searching")

    # ── 3. READING ───────────────────────────────────────────────────────
    _update_progress("Reading")
    read_progress = status_placeholder.empty()

    def _read_cb(i: int, total: int, title: str) -> None:
        read_progress.info(f"📖 Reading paper {i+1}/{total}: {title[:60]}…")

    try:
        summarize_papers_batch(s.papers, question, progress_callback=_read_cb)
        s.governance_log.append(f"[READER] Summarized {len(s.papers)} papers.")
    except Exception as exc:
        status_placeholder.error(f"❌ Reading stage failed: {exc}")
        return

    done_steps.append("Reading")

    # ── 4. SYNTHESIZING ──────────────────────────────────────────────────
    _update_progress("Synthesizing")
    _status("✍️ Synthesizing literature review, table, gaps, and hypotheses…")

    try:
        output_types = settings["output_types"] or [
            "literature_review", "summary_table", "hypotheses"
        ]
        # Always include summary_table
        if "summary_table" not in output_types:
            output_types = list(output_types) + ["summary_table"]

        synthesis = synthesize(
            s.papers,
            question,
            output_types,
            section_type=settings.get("section_type", "abstract"),
        )
        s.synthesis = synthesis
        s.governance_log.append(f"[SYNTHESIZER] Generated: {', '.join(output_types)}")
    except Exception as exc:
        status_placeholder.error(f"❌ Synthesis failed: {exc}")
        return

    done_steps.append("Synthesizing")

    # ── 5. VERIFYING ─────────────────────────────────────────────────────
    _update_progress("Verifying")
    _status("🔎 Verifying citations against retrieved sources…")

    try:
        verified = verify_synthesis(s.synthesis, s.papers)
        s.verified = verified
        s.governance_log.extend(verified.governance_log)
    except Exception as exc:
        status_placeholder.error(f"❌ Verification failed: {exc}")
        return

    done_steps.append("Verifying")
    _update_progress("")  # all done

    # ── Save to history ───────────────────────────────────────────────────
    from datetime import datetime
    s.history.append({
        "question": question,
        "num_papers": len(s.papers),
        "timestamp": datetime.now().strftime("%H:%M"),
    })
    s.last_question = question
    s.is_running = False

    status_placeholder.success(
        f"✅ Done! Found {len(s.papers)} papers, generated report. "
        f"Switch to the **Papers**, **Report**, and **References** tabs."
    )


# ═══════════════════════════════════════════════════════════════════════════
# Tab: Research
# ═══════════════════════════════════════════════════════════════════════════
def tab_research(settings: dict) -> None:
    s = get_session()

    st.markdown("### 🔬 Research Question")
    st.markdown(
        '<div class="rm-disclaimer">'
        "⚠️ <strong>Disclaimer:</strong> ResearchMate uses only open-access sources. "
        "All outputs are AI-generated and must be verified by the researcher. "
        "They are not a substitute for expert academic review."
        "</div>",
        unsafe_allow_html=True,
    )

    st.write("")
    question = st.text_area(
        "Enter your research question",
        placeholder=(
            "e.g. What are the most effective transformer-based approaches "
            "for low-resource machine translation?"
        ),
        height=100,
        max_chars=config.MAX_INPUT_CHARS,
        label_visibility="collapsed",
    )

    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        run_btn = st.button(
            "🚀 Run Research Agent",
            type="primary",
            use_container_width=True,
            disabled=s.is_running,
        )
    with col2:
        if st.button("🗑️ Clear Results", use_container_width=True):
            s.papers = []
            s.plan = None
            s.synthesis = None
            s.verified = None
            st.rerun()
    with col3:
        if s.papers:
            st.caption(f"**{len(s.papers)}** papers loaded")

    # Plan display
    if s.plan:
        with st.expander("📋 Research Plan", expanded=False):
            st.markdown("**Sub-questions:**")
            for i, sq in enumerate(s.plan.sub_questions, 1):
                st.markdown(f"{i}. {sq}")
            st.markdown("**Search queries used:**")
            for q in s.plan.search_queries:
                st.caption(f"• {q}")
            if s.plan.keywords:
                st.markdown(f"**Keywords:** {', '.join(s.plan.keywords)}")
            if s.plan.rationale:
                st.info(s.plan.rationale)

    progress_placeholder = st.empty()
    status_placeholder = st.empty()

    if run_btn and question:
        # Input guardrail
        val = validate_research_question(question)
        if not val.valid:
            st.error(f"❌ {val.reason}")
            return
        # Run pipeline
        run_research_pipeline(
            val.sanitized_input,
            settings,
            progress_placeholder,
            status_placeholder,
        )
        st.rerun()

    elif run_btn and not question:
        st.warning("⚠️ Please enter a research question.")

    # Governance log
    if s.governance_log:
        with st.expander("📋 Governance & Agent Log", expanded=False):
            for entry in s.governance_log:
                st.code(entry, language=None)


# ═══════════════════════════════════════════════════════════════════════════
# Tab: Papers
# ═══════════════════════════════════════════════════════════════════════════
def tab_papers() -> None:
    s = get_session()

    if not s.papers:
        st.info("🔍 Run the Research Agent to retrieve papers.")
        return

    st.markdown(f"### 📄 Retrieved Papers ({len(s.papers)})")

    # Summary table
    import pandas as pd
    rows = []
    for i, p in enumerate(s.papers, 1):
        rows.append({
            "#": i,
            "Title": p.title[:70] + ("…" if len(p.title) > 70 else ""),
            "Authors": ", ".join(p.authors[:2]) + (" et al." if len(p.authors) > 2 else ""),
            "Year": p.year or "?",
            "Source": p.source,
            "Citations": p.citation_count or "–",
            "DOI": f"[🔗]({p.url})" if p.url else "–",
        })
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("### 📖 Per-Paper Summaries")

    for i, p in enumerate(s.papers, 1):
        verified_badge = "🟢 Verified" if p.verified else ""
        with st.expander(
            f"[{i}] {p.title[:80]} ({p.year or '?'}) — {p.source} {verified_badge}",
            expanded=False,
        ):
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"**Authors:** {', '.join(p.authors) or 'Unknown'}")
                if p.venue:
                    st.markdown(f"**Venue:** {p.venue}")
                if p.doi:
                    st.markdown(f"**DOI:** [{p.doi}](https://doi.org/{p.doi})")
                elif p.url:
                    st.markdown(f"**URL:** [{p.url}]({p.url})")
            with col2:
                if p.citation_count:
                    st.metric("Citations", p.citation_count)

            if p.abstract:
                with st.expander("Abstract", expanded=False):
                    st.write(p.abstract)

            if p.summary:
                s_data = p.summary
                st.markdown("**AI Summary:**")
                cols = st.columns(2)
                with cols[0]:
                    st.markdown(f"🎯 **Problem:** {s_data.get('problem', 'N/A')}")
                    st.markdown(f"⚙️ **Method:** {s_data.get('method', 'N/A')}")
                    st.markdown(f"📊 **Dataset:** {s_data.get('dataset', 'N/A')}")
                with cols[1]:
                    st.markdown(f"📈 **Results:** {s_data.get('results', 'N/A')}")
                    st.markdown(f"⚠️ **Limitations:** {s_data.get('limitations', 'N/A')}")
                    st.markdown(f"🔗 **Relevance:** {s_data.get('relevance', 'N/A')}")
            else:
                st.caption("Summary not yet generated.")


# ═══════════════════════════════════════════════════════════════════════════
# Tab: Report
# ═══════════════════════════════════════════════════════════════════════════
def tab_report(settings: dict) -> None:
    s = get_session()

    if not s.verified:
        st.info("🔬 Run the Research Agent first to generate a report.")
        return

    v = s.verified

    # Citation badge legend
    st.markdown(
        '<span class="badge-verified">✓ = Verified citation</span>'
        ' &nbsp;|&nbsp; '
        '<span class="badge-unverified">⚠ = Unverified — treat with caution</span>',
        unsafe_allow_html=True,
    )

    if v.all_warnings:
        for w in v.all_warnings:
            st.warning(w)

    # Literature Review
    if v.literature_review:
        st.markdown("---")
        st.markdown(v.literature_review)

    # Comparison Table
    if v.summary_table:
        st.markdown("---")
        st.markdown("## 📊 Comparison Table")
        st.markdown(v.summary_table)

    # Research Gaps
    if v.research_gaps:
        st.markdown("---")
        st.markdown(v.research_gaps)

    # Hypotheses
    if v.hypotheses:
        st.markdown("---")
        st.markdown(v.hypotheses)

    # Section draft
    if v.section_draft:
        st.markdown("---")
        st.markdown(v.section_draft)

    # Export buttons
    st.markdown("---")
    st.markdown("### 💾 Export Report")
    col1, col2, col3 = st.columns(3)

    with col1:
        md_bytes = get_markdown_bytes(
            v, s.papers, s.last_question, s.ref_manager, settings["citation_format"]
        )
        st.download_button(
            "📥 Download Markdown",
            data=md_bytes,
            file_name="researchmate_report.md",
            mime="text/markdown",
            use_container_width=True,
        )

    with col2:
        bib_bytes = get_bibtex_bytes(s.ref_manager)
        st.download_button(
            "📥 Download BibTeX",
            data=bib_bytes,
            file_name="researchmate_refs.bib",
            mime="text/plain",
            use_container_width=True,
        )

    with col3:
        docx_bytes = get_docx_bytes(
            v, s.papers, s.last_question, s.ref_manager, settings["citation_format"]
        )
        if docx_bytes:
            st.download_button(
                "📥 Download DOCX",
                data=docx_bytes,
                file_name="researchmate_report.docx",
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True,
            )
        else:
            st.caption("DOCX export requires python-docx: `pip install python-docx`")

    # Human-in-the-loop note
    st.markdown(
        '<div class="rm-disclaimer">'
        "🤝 <strong>Human-in-the-loop review required:</strong> Before using or sharing this "
        "report, please review all citations, verify claims against the original papers, "
        "and ensure the content meets academic standards."
        "</div>",
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Tab: References
# ═══════════════════════════════════════════════════════════════════════════
def tab_references(settings: dict) -> None:
    s = get_session()

    if not s.ref_manager.papers:
        st.info("📚 Run the Research Agent to populate references.")
        return

    st.markdown(f"### 📚 References ({len(s.ref_manager)} papers)")

    fmt = settings["citation_format"]
    refs = s.ref_manager.export(fmt=fmt)  # type: ignore[arg-type]

    # Display
    if fmt == "bibtex":
        st.code(refs, language="bibtex")
    else:
        st.markdown(refs)

    # Download
    st.download_button(
        f"📥 Download {fmt.upper()} References",
        data=refs.encode("utf-8"),
        file_name=f"researchmate_refs.{'bib' if fmt == 'bibtex' else 'txt'}",
        mime="text/plain",
        use_container_width=False,
    )

    # DOI validation note
    with st.expander("🔍 DOI Validation"):
        st.caption(
            "Each retrieved paper's DOI was validated against CrossRef. "
            "Papers marked 🟢 have confirmed DOIs. "
            "Papers with no DOI are shown as-is from their source API."
        )
        for p in s.ref_manager.papers:
            if p.doi:
                st.markdown(f"- [{p.title[:60]}](https://doi.org/{p.doi}) — `{p.doi}`")


# ═══════════════════════════════════════════════════════════════════════════
# Tab: Chat with PDF
# ═══════════════════════════════════════════════════════════════════════════
def tab_chat_pdf() -> None:
    s = get_session()

    st.markdown("### 💬 Chat with Uploaded Paper")

    if not s.pdf_text:
        st.info(
            "📎 Upload a PDF in the sidebar (under 'Upload Paper') to enable Q&A. "
            "You can ask questions about its content and get grounded answers."
        )
        return

    st.success(f"📄 Loaded: **{s.pdf_filename}**")

    # Display chat history
    for msg in s.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Input
    user_input = st.chat_input(
        "Ask a question about the uploaded paper…",
    )

    if user_input:
        # Guardrail
        val = validate_chat_message(user_input)
        if not val.valid:
            st.error(f"❌ {val.reason}")
            return

        s.chat_messages.append({"role": "user", "content": val.sanitized_input})
        with st.chat_message("user"):
            st.markdown(val.sanitized_input)

        # Retrieve relevant chunks
        from tools.pdf_parser import chunk_text as _chunk
        chunks = _chunk(s.pdf_text, chunk_size=3000, overlap=200)

        # Simple keyword-based chunk selection (top 3 most relevant)
        scored_chunks = []
        q_words = set(val.sanitized_input.lower().split())
        for chunk in chunks:
            score = sum(1 for w in q_words if w in chunk.lower())
            scored_chunks.append((score, chunk))
        scored_chunks.sort(reverse=True)
        context = "\n\n---\n\n".join(c for _, c in scored_chunks[:3])

        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    answer = answer_pdf_question(
                        val.sanitized_input,
                        context,
                        papers=s.papers if s.papers else None,
                    )
                except Exception as exc:
                    answer = f"❌ Error: {exc}"

            st.markdown(answer)
            st.caption(
                "_Answer based on the uploaded document only. "
                "Verify against the original paper._"
            )

        s.chat_messages.append({"role": "assistant", "content": answer})

    # Clear chat
    if s.chat_messages:
        if st.button("🗑️ Clear Chat"):
            s.chat_messages = []
            st.rerun()


# ═══════════════════════════════════════════════════════════════════════════
# Footer
# ═══════════════════════════════════════════════════════════════════════════
def render_footer() -> None:
    st.markdown(
        """
        <div class="rm-footer">
          <p>
            <strong>ResearchMate</strong> — AI Research Agent &nbsp;|&nbsp;
            Powered by <a href="https://www.ibm.com/products/watsonx-ai" target="_blank">IBM watsonx.ai</a>
            &amp; <a href="https://www.ibm.com/granite" target="_blank">IBM Granite</a>
            &nbsp;|&nbsp;
            Sources: arXiv · Semantic Scholar · OpenAlex · CrossRef
          </p>
          <p>
            ⚠️ <strong>AI Ethics &amp; Disclaimer:</strong>
            All outputs are AI-generated and must be independently verified.
            ResearchMate uses only open-access content, paraphrases to avoid plagiarism,
            and does not store personal data.
            Model: IBM Granite via watsonx.ai. Citations are verified against retrieved sources only.
          </p>
          <p style="font-size:0.72rem; color:#999;">
            APIs used: arXiv API · Semantic Scholar Graph API v1 · OpenAlex API · CrossRef REST API ·
            IBM watsonx.ai Python SDK · PyMuPDF · python-docx
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════
def main() -> None:
    init_session()
    render_header()
    settings = render_sidebar()

    tab_labels = [
        "🔬 Research",
        "📄 Papers",
        "📝 Report",
        "📚 References",
        "💬 Chat with PDF",
    ]
    tabs = st.tabs(tab_labels)

    with tabs[0]:
        tab_research(settings)
    with tabs[1]:
        tab_papers()
    with tabs[2]:
        tab_report(settings)
    with tabs[3]:
        tab_references(settings)
    with tabs[4]:
        tab_chat_pdf()

    render_footer()


if __name__ == "__main__":
    main()
