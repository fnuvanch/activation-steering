"""Process-wide engine singleton; picks the mock or the real (torch) engine."""

from __future__ import annotations

import threading

from config import is_mock
from engine_base import BaseEngine

_engine: BaseEngine | None = None
_engine_lock = threading.Lock()


def create_engine() -> BaseEngine:
    # Imported lazily on purpose: mock mode must work without torch / transformers
    # installed, so the heavy module may only be imported when it is actually needed.
    if is_mock():
        from mock_engine import MockEngine

        return MockEngine()
    from steering_engine import SteeringEngine

    return SteeringEngine()


def get_engine() -> BaseEngine:
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = create_engine()
        return _engine


def reset_engine() -> None:
    """Drop the singleton (shutting it down). Used by tests and mode switches."""
    global _engine
    with _engine_lock:
        if _engine is not None:
            _engine.shutdown()
        _engine = None
