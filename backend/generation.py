"""Generation lifecycle: single-flight control + the worker that feeds the SSE queue."""

from __future__ import annotations

import logging
import threading
from contextlib import closing
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from diagnostics import explain_error
from engine_base import BaseEngine
from steering_math import intensity

logger = logging.getLogger("steering.generation")

Event = dict[str, Any]
Emit = Callable[[Event | None], None]


class GenerationController:
    """Allows one generation at a time; each run owns its own stop event.

    A per-run event (instead of one shared flag) means a stale worker from a previous
    run can never be un-stopped by the next ``try_start``.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._current: threading.Event | None = None

    @property
    def active(self) -> bool:
        with self._lock:
            return self._current is not None

    def try_start(self) -> threading.Event | None:
        with self._lock:
            if self._current is not None:
                return None
            self._current = threading.Event()
            return self._current

    def finish(self, stop: threading.Event) -> None:
        with self._lock:
            if self._current is stop:
                self._current = None

    def request_stop(self) -> bool:
        """Signal the running generation (if any) to stop. Returns whether one was running."""
        with self._lock:
            if self._current is None:
                return False
            self._current.set()
            return True


@dataclass(frozen=True)
class GenerationParams:
    prompt: str
    max_new_tokens: int
    temperature: float
    top_p: float


def _snapshot(engine: BaseEngine) -> Event:
    alphas = engine.get_alphas()
    return {
        "alphas": alphas,
        "layer_readouts": engine.get_layer_readouts(),
        "intensity": intensity(alphas),
    }


def run_generation(
    engine: BaseEngine,
    controller: GenerationController,
    stop: threading.Event,
    params: GenerationParams,
    emit: Emit,
    hf_token_present: bool,
) -> None:
    """Worker body: stream tokens through ``emit`` and always finish with done|error + None."""
    count = 0
    try:
        if not engine.ready:
            emit({"type": "status", "message": "Loading model…", "done": False})
            engine.load(allow_missing_vectors=True)
            emit({"type": "status", "message": "Model ready", "done": False})

        pieces = engine.stream_tokens(
            params.prompt,
            params.max_new_tokens,
            params.temperature,
            params.top_p,
            stop,
        )
        with closing(pieces):
            for piece in pieces:
                if stop.is_set():
                    break
                count += 1
                emit(
                    {
                        "type": "token",
                        "token": piece,
                        "index": count - 1,
                        "done": False,
                        **_snapshot(engine),
                    }
                )

        emit(
            {
                "type": "done",
                "token": "",
                "done": True,
                "stopped": stop.is_set(),
                "tokens": count,
                **_snapshot(engine),
            }
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("generation failed")
        emit(
            {
                "type": "error",
                "message": explain_error(str(exc), hf_token_present, engine.model_id),
                "token": "",
                "done": True,
                "tokens": count,
                **_snapshot(engine),
            }
        )
    finally:
        controller.finish(stop)
        emit(None)
