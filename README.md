# 🔬 ResearchMate – AI Research Agent

> An autonomous AI research assistant powered by **IBM watsonx.ai** and **IBM Granite** that searches open-access academic sources, reads and summarizes papers, manages references, detects research gaps, suggests hypotheses, and drafts literature reviews — using **only verified, retrieved sources**.

---

## ⚠️ Disclaimer

**All outputs are AI-generated and must be independently verified by the researcher. ResearchMate is not a substitute for expert academic review.** Citations are verified against retrieved sources only. ResearchMate uses open-access content, paraphrases to avoid plagiarism, and does not store personal data.

---

## 🏗️ Architecture

```
User Question
     │
     ▼
┌──────────────┐    ┌────────────────────────────────────────────────┐
│  Input        │    │  Agent Workflow (Plan → Search → Read →        │
│  Guardrails   │───▶│  Synthesize → Verify)                          │
└──────────────┘    └────────────┬───────────────────────────────────┘
                                 │
              ┌──────────────────┼──────────────────┐
              ▼                  ▼                   ▼
     ┌──────────────┐  ┌──────────────────┐  ┌────────────────┐
     │   Planner    │  │   Search Tools   │  │  Reader Agent  │
     │  (planner.py)│  │ arXiv / SS /     │  │  (reader.py)   │
     │              │  │ OpenAlex/CrossRef│  │                │
     └──────────────┘  └──────────────────┘  └────────────────┘
                                                      │
                              ┌───────────────────────┘
                              ▼
                    ┌──────────────────┐    ┌──────────────────┐
                    │  Synthesizer     │───▶│  Verifier Agent  │
                    │ (synthesizer.py) │    │  (verifier.py)   │
                    └──────────────────┘    └────────┬─────────┘
                                                     │
                              ┌──────────────────────┘
                              ▼
                    ┌──────────────────┐
                    │  Output          │
                    │  Guardrails      │
                    └────────┬─────────┘
                             │
                             ▼
              Literature Review · Comparison Table
              Research Gaps · Hypotheses · Section Drafts
              BibTeX / APA / IEEE References · DOCX / MD export
```

### IBM watsonx.ai Integration
- All LLM calls use `ibm-watsonx-ai` Python SDK → `ModelInference`
- Primary model: `ibm/granite-4-h-small` (configurable via `WATSONX_MODEL_ID`)
- Automatic fallback: `ibm/granite-3-8b-instruct` → `ibm/granite-3-2b-instruct` → `ibm/granite-13b-instruct-v2`
- Rate-limit retries with exponential back-off

---

## 📁 Project Structure

```
IBM_Research_Agent/
├── app.py                      # Main Streamlit application
├── config.py                   # Central configuration (reads .env)
├── test_watsonx.py             # Connection & credential test script
├── requirements.txt            # Pinned dependencies
├── .env                        # Secrets (NEVER commit — in .gitignore)
├── .gitignore
│
├── agent/
│   ├── __init__.py
│   ├── watsonx_client.py       # IBM watsonx.ai LLM client + fallback
│   ├── planner.py              # Decomposes question → sub-questions + queries
│   ├── reader.py               # Summarizes each paper individually
│   ├── synthesizer.py          # Literature review, table, gaps, hypotheses
│   └── verifier.py             # Citation verification pass
│
├── tools/
│   ├── __init__.py
│   ├── arxiv_search.py         # arXiv REST API
│   ├── semantic_scholar.py     # Semantic Scholar Graph API v1
│   ├── openalex_search.py      # OpenAlex API
│   ├── crossref_tool.py        # CrossRef API (DOI validation + search)
│   ├── pdf_parser.py           # PyMuPDF PDF text extraction + chunking
│   ├── reference_manager.py    # Dedup, BibTeX/APA/IEEE export
│   └── citation_verifier.py    # Annotates ✓/⚠ on each citation
│
├── guardrails/
│   ├── __init__.py
│   ├── input_guardrails.py     # Blocks injection, harmful, off-topic input
│   └── output_guardrails.py    # Safety, citation, sensitive-data checks
│
├── utils/
│   ├── __init__.py
│   ├── cache.py                # File-based JSON cache (6h TTL)
│   ├── helpers.py              # Dedup, rank, paper utilities
│   └── export.py               # Markdown, BibTeX, DOCX export
│
├── cache/                      # Runtime: cached API results (auto-created)
└── exports/                    # Runtime: saved report files (auto-created)
```

---

## 🚀 Setup & Usage

### Prerequisites
- Python 3.9 or later
- An [IBM Cloud](https://cloud.ibm.com/) account with **watsonx.ai** provisioned
- A **watsonx.ai Project ID**

### 1. Clone / open the project

```bash
cd IBM_Research_Agent
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure credentials

Edit `.env` and fill in your values:

```env
WATSONX_API_KEY=<your_ibm_cloud_api_key>
WATSONX_PROJECT_ID=<your_project_id>
WATSONX_URL=https://us-south.ml.cloud.ibm.com
WATSONX_MODEL_ID=ibm/granite-4-h-small
```

> **Region URLs:**
> - US South: `https://us-south.ml.cloud.ibm.com`
> - EU DE: `https://eu-de.ml.cloud.ibm.com`
> - EU GB: `https://eu-gb.ml.cloud.ibm.com`
> - JP Tok: `https://jp-tok.ml.cloud.ibm.com`
> - AU Syd: `https://au-syd.ml.cloud.ibm.com`

### 4. Test the connection

```bash
python test_watsonx.py
```

Expected output:
```
[✓] Environment variables present.
[✓] SDK installed: ibm-watsonx-ai 1.1.2
[✓] Model initialized: ibm/granite-4-h-small
[✓] Test prompt responded (23 words).
✅ All checks passed — ResearchMate is ready to run.
```

### 5. Run the application

```bash
streamlit run app.py
```

The app opens at **http://localhost:8501**.

---

## 🎯 Features

| Feature | Description |
|---|---|
| **5-step agent pipeline** | Plan → Search → Read → Synthesize → Verify |
| **4 academic sources** | arXiv, Semantic Scholar, OpenAlex, CrossRef |
| **Paper reading** | Per-paper LLM summaries: problem, method, dataset, results, limitations |
| **Literature review** | Full auto-drafted review with verified citations |
| **Comparison table** | Markdown table comparing all retrieved papers |
| **Research gaps & hypotheses** | AI-identified gaps + 3 testable hypotheses |
| **Section drafts** | Abstract, Introduction, or Related Work |
| **Citation verification** | ✓ = verified against retrieved set; ⚠ = unverified |
| **Reference export** | BibTeX, APA 7th, IEEE formats |
| **Report export** | Markdown, BibTeX, DOCX |
| **PDF upload & Q&A** | Chat over your own PDFs with grounded answers |
| **Session caching** | 6-hour file cache saves API quota |
| **Input guardrails** | Blocks injection, harmful, off-topic requests |
| **Output guardrails** | No invented citations, sensitive-data redaction |
| **Light/Dark theme** | Via Streamlit's built-in settings |

---

## 🛡️ Guardrails, Ethics & Governance

### Input Guardrails
- Blocks prompt injection patterns (`ignore all previous instructions`, etc.)
- Blocks harmful, illegal, or off-topic requests
- Enforces maximum input length (2 000 characters)
- Sanitizes uploaded PDF content (size limit, magic-byte check)

### Output Guardrails
- **No invented citations:** every citation marker is cross-checked against the retrieved paper set
- Unverified citations are annotated ⚠ or replaced with `[UNVERIFIED]`
- Sensitive data (API keys, tokens) is redacted if accidentally generated
- Unsafe content is blocked before display

### AI Ethics
| Principle | Implementation |
|---|---|
| **Transparency** | Model ID and sources displayed in UI; governance log available |
| **Fairness** | Multi-source search reduces single-source bias |
| **No plagiarism** | LLM paraphrases and cites; never copies verbatim |
| **Open access only** | Restricted to arXiv, Semantic Scholar, OpenAlex, CrossRef |
| **Privacy** | No personal data stored; .env secrets never logged or displayed |

### Governance
- Full agent step log (Governance & Agent Log expander in Research tab)
- Rate-limit retries with exponential back-off for watsonx calls
- Human-in-the-loop review required before export (shown in Report tab)
- File-based audit trail via `exports/` directory

---

## 🖼️ Screenshots

> _Add screenshots here after your first run._

| Tab | Description |
|---|---|
| **Research** | Question input, run button, live pipeline progress |
| **Papers** | Retrieved paper table + per-paper AI summaries |
| **Report** | Literature review, comparison table, gaps, hypotheses |
| **References** | BibTeX / APA / IEEE list with download |
| **Chat with PDF** | Q&A over uploaded paper with grounded answers |

---

## 📖 References & APIs

- [IBM watsonx.ai Python SDK](https://ibm.github.io/watsonx-ai-python-sdk/)
- [IBM Granite Models](https://www.ibm.com/granite)
- [watsonx.ai Documentation](https://www.ibm.com/docs/en/watsonx-as-a-service)
- [arXiv API](https://arxiv.org/help/api/index)
- [Semantic Scholar Graph API](https://api.semanticscholar.org/graph/v1)
- [OpenAlex API](https://docs.openalex.org/)
- [CrossRef REST API](https://api.crossref.org/)
- [PyMuPDF Documentation](https://pymupdf.readthedocs.io/)
- [Streamlit Documentation](https://docs.streamlit.io/)

---

## 📄 License

This project is provided for educational and research purposes. Use of IBM watsonx.ai services is subject to [IBM Cloud Terms of Service](https://www.ibm.com/terms/).
