"""
agent/watsonx_client.py – Shared IBM watsonx.ai LLM client.

Handles authentication, model fallback, rate-limit retries,
and prompt formatting for the IBM Granite model family.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from config import (
    LLM_MAX_NEW_TOKENS,
    LLM_TEMPERATURE,
    LLM_TOP_P,
    WATSONX_API_KEY,
    WATSONX_MODEL_FALLBACKS,
    WATSONX_MODEL_ID,
    WATSONX_PROJECT_ID,
    WATSONX_RATE_LIMIT_RETRIES,
    WATSONX_RETRY_DELAY_S,
    WATSONX_URL,
    validate_credentials,
)

logger = logging.getLogger(__name__)

try:
    from ibm_watsonx_ai import APIClient, Credentials
    from ibm_watsonx_ai.foundation_models import ModelInference
    from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
    _SDK_AVAILABLE = True
except ImportError:
    _SDK_AVAILABLE = False
    logger.warning(
        "ibm-watsonx-ai SDK not installed. "
        "Install it with: pip install ibm-watsonx-ai"
    )


class WatsonxClient:
    """
    Thin wrapper around ibm-watsonx-ai ModelInference.

    Supports:
    - Automatic model fallback if the primary model is unavailable.
    - Exponential back-off on rate-limit (HTTP 429) errors.
    - Single generate() method for all agent modules.
    """

    def __init__(self) -> None:
        self._model: Optional[object] = None
        self._model_id: str = ""
        self._initialized: bool = False

    def initialize(self) -> tuple[bool, str]:
        """
        Lazy initialization of the watsonx.ai client.

        Returns (success, message).
        Called once per session; subsequent calls are no-ops.
        """
        if self._initialized:
            return True, f"Already initialized with model: {self._model_id}"

        if not _SDK_AVAILABLE:
            return False, (
                "ibm-watsonx-ai SDK is not installed. "
                "Run: pip install ibm-watsonx-ai"
            )

        ok, msg = validate_credentials()
        if not ok:
            return False, msg

        credentials = Credentials(url=WATSONX_URL, api_key=WATSONX_API_KEY)

        models_to_try = [WATSONX_MODEL_ID] + [
            m for m in WATSONX_MODEL_FALLBACKS if m != WATSONX_MODEL_ID
        ]

        for model_id in models_to_try:
            try:
                logger.info("Trying watsonx model: %s", model_id)
                self._model = ModelInference(
                    model_id=model_id,
                    credentials=credentials,
                    project_id=WATSONX_PROJECT_ID,
                    params={
                        GenParams.MAX_NEW_TOKENS: LLM_MAX_NEW_TOKENS,
                        GenParams.TEMPERATURE: LLM_TEMPERATURE,
                        GenParams.TOP_P: LLM_TOP_P,
                        GenParams.STOP_SEQUENCES: ["<|endoftext|>", "</s>"],
                    },
                )
                # Quick smoke-test – will raise if model unavailable
                self._model.generate_text("Hello")  # type: ignore[union-attr]
                self._model_id = model_id
                self._initialized = True
                logger.info("watsonx.ai initialized with model: %s", model_id)
                return True, f"Connected with model: {model_id}"
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Model %s unavailable (%s), trying next…", model_id, exc
                )

        return False, (
            "No watsonx model could be initialized. "
            "Check your credentials, project ID, and region URL."
        )

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = LLM_MAX_NEW_TOKENS,
        temperature: float = LLM_TEMPERATURE,
    ) -> str:
        """
        Generate text from a prompt with retry on rate-limit errors.

        Parameters
        ----------
        prompt         : Full prompt string sent to the model.
        max_new_tokens : Override max tokens for this call.
        temperature    : Override temperature for this call.

        Returns
        -------
        Generated text string (empty on failure).
        """
        if not self._initialized:
            ok, msg = self.initialize()
            if not ok:
                raise RuntimeError(f"watsonx.ai not initialized: {msg}")

        for attempt in range(WATSONX_RATE_LIMIT_RETRIES):
            try:
                # Build params using the enum if available, else fall back to string keys
                # (ibm-watsonx-ai SDK accepts both in recent versions)
                try:
                    call_params = {
                        GenParams.MAX_NEW_TOKENS: max_new_tokens,
                        GenParams.TEMPERATURE: temperature,
                        GenParams.TOP_P: LLM_TOP_P,
                    }
                except Exception:
                    call_params = {
                        "max_new_tokens": max_new_tokens,
                        "temperature": temperature,
                        "top_p": LLM_TOP_P,
                    }
                response = self._model.generate_text(  # type: ignore[union-attr]
                    prompt=prompt,
                    params=call_params,
                )
                # SDK returns a string directly
                if isinstance(response, str):
                    return response.strip()
                # Some SDK versions return a dict
                if isinstance(response, dict):
                    results = response.get("results", [{}])
                    return (results[0].get("generated_text", "") or "").strip()
                return str(response).strip()
            except Exception as exc:  # noqa: BLE001
                err_str = str(exc).lower()
                is_rate_limit = "429" in err_str or "rate limit" in err_str or "too many" in err_str
                if is_rate_limit and attempt < WATSONX_RATE_LIMIT_RETRIES - 1:
                    wait = WATSONX_RETRY_DELAY_S * (2 ** attempt)
                    logger.warning(
                        "watsonx rate limit hit; retrying in %.1fs (attempt %d/%d)",
                        wait, attempt + 1, WATSONX_RATE_LIMIT_RETRIES,
                    )
                    time.sleep(wait)
                else:
                    logger.error("watsonx generate error: %s", exc)
                    raise

        return ""

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def is_ready(self) -> bool:
        return self._initialized


# Module-level singleton
_client: WatsonxClient | None = None


def get_client() -> WatsonxClient:
    """Return (and lazily create) the module-level WatsonxClient singleton."""
    global _client
    if _client is None:
        _client = WatsonxClient()
    return _client
