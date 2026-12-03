"""
test_watsonx.py – Connection test script for ResearchMate.

Verifies:
1. Required environment variables are set.
2. ibm-watsonx-ai SDK is installed.
3. The configured model responds to a test prompt.

Usage:
    python test_watsonx.py

Expected output on success:
    [✓] Environment variables present.
    [✓] SDK installed: ibm-watsonx-ai x.y.z
    [✓] Model initialized: ibm/granite-4-h-small
    [✓] Test prompt responded (N tokens).
    All checks passed — ResearchMate is ready to run.
"""

from __future__ import annotations

import sys


def _check(label: str, ok: bool, detail: str = "") -> bool:
    icon = "[✓]" if ok else "[✗]"
    print(f"{icon} {label}" + (f": {detail}" if detail else ""))
    return ok


def main() -> None:
    all_ok = True

    # ── 1. Load .env ──────────────────────────────────────────────────────
    try:
        from dotenv import load_dotenv
        load_dotenv()
        print("[i] .env loaded (python-dotenv)")
    except ImportError:
        print("[!] python-dotenv not installed; relying on shell environment.")

    # ── 2. Check environment variables ───────────────────────────────────
    import os
    missing = []
    for var in ("WATSONX_API_KEY", "WATSONX_PROJECT_ID", "WATSONX_URL"):
        if not os.environ.get(var):
            missing.append(var)

    if missing:
        all_ok &= _check(
            "Environment variables",
            False,
            f"Missing: {', '.join(missing)} — set them in .env",
        )
    else:
        all_ok &= _check("Environment variables present", True)

    model_id = os.environ.get("WATSONX_MODEL_ID", "ibm/granite-4-h-small")
    print(f"[i] Model ID: {model_id}")

    if not all_ok:
        print("\n❌ Fix the missing environment variables before continuing.")
        sys.exit(1)

    # ── 3. SDK availability ───────────────────────────────────────────────
    try:
        import ibm_watsonx_ai
        sdk_version = getattr(ibm_watsonx_ai, "__version__", "unknown")
        all_ok &= _check("SDK installed", True, f"ibm-watsonx-ai {sdk_version}")
    except ImportError:
        all_ok &= _check(
            "SDK installed",
            False,
            "Run: pip install ibm-watsonx-ai",
        )
        print("\n❌ Install the SDK before continuing.")
        sys.exit(1)

    # ── 4. Initialize client ──────────────────────────────────────────────
    from agent.watsonx_client import get_client
    client = get_client()
    ok, msg = client.initialize()
    all_ok &= _check("Model initialized", ok, msg)

    if not ok:
        print(f"\n❌ {msg}")
        sys.exit(1)

    # ── 5. Test prompt ────────────────────────────────────────────────────
    test_prompt = (
        "You are ResearchMate. "
        "In one sentence, describe what a large language model is."
    )
    try:
        response = client.generate(test_prompt, max_new_tokens=80, temperature=0.1)
        if response and len(response) > 5:
            all_ok &= _check(
                "Test prompt responded",
                True,
                f"{len(response.split())} words",
            )
            print(f"\n[Response preview]: {response[:200]}")
        else:
            all_ok &= _check("Test prompt responded", False, "Empty or very short response")
    except Exception as exc:
        all_ok &= _check("Test prompt responded", False, str(exc))

    # ── 6. Summary ───────────────────────────────────────────────────────
    print()
    if all_ok:
        print("✅ All checks passed — ResearchMate is ready to run.")
        print("   Start the app with: streamlit run app.py")
    else:
        print("❌ Some checks failed — review the output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
