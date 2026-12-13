"""Shared, thread-safe engine state (alphas + layer readouts) and the engine interface."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from config import CONCEPTS, DEVICE, DTYPE_NAME, MAX_ALPHA, VECTORS_DIR
from steering_math import clamp_alpha, layer_label, zero_alphas


class BaseEngine(ABC):
    """Holds live α values and per-layer readouts behind a re-entrant lock.

    Subclasses provide ``load``, ``shutdown`` and ``stream_tokens``.
    """

    mock: bool = False

    def __init__(self, model_id: str, vectors_dir: Path | None = None, device: str = DEVICE):
        self.model_id = model_id
        self.vectors_dir = Path(vectors_dir or VECTORS_DIR)
        self.device = device
        self._lock = threading.RLock()
        self._alphas: dict[str, float] = zero_alphas()
        self._layer_readouts: dict[int, float] = {}
        self._target_layer = 0
        self._layers: list[int] = []
        self._ready = False
        self._loading = False
        self._load_error: str | None = None
        self._vectors_missing: list[str] = []
        self._vectors_stub = False

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @abstractmethod
    def load(self, allow_missing_vectors: bool = True) -> None: ...

    @abstractmethod
    def shutdown(self) -> None: ...

    @abstractmethod
    def stream_tokens(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        stop: threading.Event,
    ) -> Iterator[str]:
        """Yield decoded text pieces until done or ``stop`` is set."""

    def set_alphas(self, alphas: dict[str, float]) -> dict[str, float]:
        """Update steering strengths (clamped to ±MAX_ALPHA); unknown keys ignored."""
        with self._lock:
            for concept in CONCEPTS:
                if concept in alphas:
                    self._alphas[concept] = clamp_alpha(alphas[concept], MAX_ALPHA)
            return dict(self._alphas)

    def reset_alphas(self) -> dict[str, float]:
        with self._lock:
            self._alphas = zero_alphas()
            self._layer_readouts = {i: 0.0 for i in self._layers}
            return dict(self._alphas)

    def get_alphas(self) -> dict[str, float]:
        with self._lock:
            return dict(self._alphas)

    def get_layer_readouts(self) -> dict[str, float]:
        """Readouts keyed by HUD label (``L08`` …)."""
        with self._lock:
            return {
                layer_label(idx): float(val)
                for idx, val in sorted(self._layer_readouts.items())
            }

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "ready": self._ready,
                "loading": self._loading,
                "model_id": self.model_id,
                "device": self.device,
                "dtype": DTYPE_NAME,
                "target_layer": self._target_layer,
                "layers": list(self._layers),
                "concepts": list(CONCEPTS),
                "alphas": dict(self._alphas),
                "layer_readouts": self.get_layer_readouts(),
                "max_alpha": MAX_ALPHA,
                "load_error": self._load_error,
                "vectors_dir": str(self.vectors_dir),
                "vectors_missing": list(self._vectors_missing),
                "vectors_stub": self._vectors_stub,
                "mock": self.mock,
            }
