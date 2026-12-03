"""
utils/cache.py – Search result and summary caching.

Uses a simple file-based JSON cache keyed by (query, source, year_range)
to avoid redundant API calls and LLM token usage within a session.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Optional

from config import CACHE_DIR

logger = logging.getLogger(__name__)

_CACHE_TTL_SECONDS = 3600 * 6  # 6 hours


def _cache_key(namespace: str, **kwargs: Any) -> str:
    """Generate a stable cache key from a namespace and keyword args."""
    raw = json.dumps({**kwargs}, sort_keys=True)
    digest = hashlib.md5(raw.encode()).hexdigest()[:16]
    return f"{namespace}_{digest}"


def _cache_path(key: str) -> Path:
    return CACHE_DIR / f"{key}.json"


def cache_get(namespace: str, **kwargs: Any) -> Optional[Any]:
    """
    Retrieve a cached value.

    Returns None if the key does not exist or the entry has expired.
    """
    key = _cache_key(namespace, **kwargs)
    path = _cache_path(key)
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            entry = json.load(f)
        if time.time() - entry.get("ts", 0) > _CACHE_TTL_SECONDS:
            path.unlink(missing_ok=True)
            return None
        logger.debug("Cache HIT: %s", key)
        return entry.get("value")
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Cache read error (%s): %s", key, exc)
        return None


def cache_set(value: Any, namespace: str, **kwargs: Any) -> None:
    """Write a value to the cache."""
    key = _cache_key(namespace, **kwargs)
    path = _cache_path(key)
    try:
        with path.open("w", encoding="utf-8") as f:
            json.dump({"ts": time.time(), "value": value}, f, default=str)
        logger.debug("Cache SET: %s", key)
    except OSError as exc:
        logger.warning("Cache write error (%s): %s", key, exc)


def cache_clear_namespace(namespace: str) -> int:
    """Delete all cache entries for a given namespace. Returns count removed."""
    removed = 0
    for path in CACHE_DIR.glob(f"{namespace}_*.json"):
        try:
            path.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def cache_clear_all() -> int:
    """Delete all cache entries. Returns count removed."""
    removed = 0
    for path in CACHE_DIR.glob("*.json"):
        try:
            path.unlink()
            removed += 1
        except OSError:
            pass
    return removed
