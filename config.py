"""
config.py – Central configuration for ResearchMate.

All secrets are read exclusively from environment variables (via .env).
Nothing here is hard-coded or ever printed to the UI / logs.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Load .env (safe: does nothing if already set by the shell environment)
# ---------------------------------------------------------------------------
load_dotenv()

# ---------------------------------------------------------------------------
# Watsonx credentials  –  read-only, never exposed outside this module
# ---------------------------------------------------------------------------
WATSONX_API_KEY: str = os.environ.get("WATSONX_API_KEY", "")
WATSONX_PROJECT_ID: str = os.environ.get("WATSONX_PROJECT_ID", "")
WATSONX_URL: str = os.environ.get(
    "WATSONX_URL", "https://us-south.ml.cloud.ibm.com"
)
# Primary model; falls back through the list if the primary is unavailable.
WATSONX_MODEL_ID: str = os.environ.get(
    "WATSONX_MODEL_ID", "ibm/granite-4-h-small"
)
WATSONX_MODEL_FALLBACKS: list[str] = [
    "ibm/granite-3-8b-instruct",
    "ibm/granite-3-2b-instruct",
    "ibm/granite-13b-instruct-v2",
]

# ---------------------------------------------------------------------------
# LLM generation parameters
# ---------------------------------------------------------------------------
LLM_MAX_NEW_TOKENS: int = 2048
LLM_TEMPERATURE: float = 0.3
LLM_TOP_P: float = 0.9

# ---------------------------------------------------------------------------
# Agent limits
# ---------------------------------------------------------------------------
MAX_PAPERS: int = 50          # hard upper bound for a single run
DEFAULT_PAPERS: int = 10
MIN_YEAR: int = 1990
MAX_YEAR: int = 2026
MAX_INPUT_CHARS: int = 2000   # input guardrail: max research question length
MAX_PDF_MB: int = 20          # upload guardrail

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR: Path = Path(__file__).parent
CACHE_DIR: Path = ROOT_DIR / "cache"
EXPORT_DIR: Path = ROOT_DIR / "exports"
CACHE_DIR.mkdir(exist_ok=True)
EXPORT_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Rate-limiting / retry
# ---------------------------------------------------------------------------
WATSONX_RATE_LIMIT_RETRIES: int = 3
WATSONX_RETRY_DELAY_S: float = 5.0
API_REQUEST_TIMEOUT_S: int = 30

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL: str = os.environ.get("LOG_LEVEL", "INFO")

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger: logging.Logger = logging.getLogger("researchmate")


def validate_credentials() -> tuple[bool, str]:
    """Return (ok, message) after checking that required env vars are set."""
    missing = []
    for var in ("WATSONX_API_KEY", "WATSONX_PROJECT_ID", "WATSONX_URL"):
        if not os.environ.get(var):
            missing.append(var)
    if missing:
        return False, f"Missing required environment variables: {', '.join(missing)}"
    return True, "Credentials present."
