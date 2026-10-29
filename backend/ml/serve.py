"""Lazy model loading for the API layer.

Models are trained by `backend/scripts/train_all.py` and saved as joblib
artefacts in backend/ml/models/. If an artefact is missing (fresh clone that
hasn't been trained), the services degrade gracefully and say so instead of
crashing.
"""

from __future__ import annotations

import json
import threading

from .config import (
    FRAUD_MODEL_PATH,
    MATCHER_PATH,
    METRICS_PATH,
    ROLE_MODEL_PATH,
)

_lock = threading.Lock()
_cache: dict = {}


def _load(path, key: str):
    import joblib

    if key in _cache:
        return _cache[key]
    if not path.exists():
        return None
    with _lock:
        if key in _cache:
            return _cache[key]
        _cache[key] = joblib.load(path)
    return _cache[key]


def get_fraud_model():
    return _load(FRAUD_MODEL_PATH, "fraud")


def get_role_model():
    return _load(ROLE_MODEL_PATH, "role")


def get_matcher():
    return _load(MATCHER_PATH, "matcher")


def get_metrics() -> dict:
    if not METRICS_PATH.exists():
        return {}
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def models_available() -> dict[str, bool]:
    return {
        "fraud_clf": FRAUD_MODEL_PATH.exists(),
        "role_clf": ROLE_MODEL_PATH.exists(),
        "matcher": MATCHER_PATH.exists(),
    }
