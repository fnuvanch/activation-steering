"""Demo engine for ``STEERING_MOCK=1``: no torch, no weights, no network.

Streams plausible text whose content and per-layer readouts react live to the current α
values, so the whole HUD can be exercised (and screenshotted) without Gemma.
"""

from __future__ import annotations

import logging
import random
import re
import threading
import time
import zlib
from collections.abc import Iterator
from pathlib import Path

from config import (
    CONCEPTS,
    LAYER_SPREAD,
    MOCK_MODEL_ID,
    layer_window,
    mock_delay_seconds,
    resolve_target_layer,
)
from engine_base import BaseEngine
from mock_text import BANKS, NEUTRAL_SENTENCES, SLOTS, Pole
from steering_math import layer_weight

logger = logging.getLogger(__name__)

MOCK_NUM_LAYERS = 18  # matches gemma-3-270m-it
_TOKEN_RE = re.compile(r"\{\w+\}|[\w'-]+|[^\w\s]")
_SLOT_RE = re.compile(r"^\{(\w+)\}$")
# Below this |α| a concept does not influence word choice at all.
_DEAD_ZONE = 0.35


def mock_layer_coefficients(layers: list[int]) -> dict[str, dict[int, float]]:
    """Deterministic per-(concept, layer) readout gain in [-1, 1], like a projection onto v_{c,l}."""
    out: dict[str, dict[int, float]] = {}
    for ci, concept in enumerate(CONCEPTS):
        rng = random.Random(1000 + ci)
        sign = 1.0 if ci % 2 == 0 else -1.0
        out[concept] = {li: sign * (0.45 + 0.55 * rng.random()) for li in layers}
    return out


def mock_readouts(
    alphas: dict[str, float],
    layers: list[int],
    target: int,
    coeffs: dict[str, dict[int, float]],
    jitter: float = 0.0,
    rng: random.Random | None = None,
) -> dict[int, float]:
    """readout_l = w_l · Σ_c α_c · g_{c,l} · scale (+ optional small jitter)."""
    scale = 0.45
    out: dict[int, float] = {}
    for li in layers:
        w = layer_weight(li, target, LAYER_SPREAD)
        total = sum(alphas.get(c, 0.0) * coeffs[c][li] for c in CONCEPTS)
        noise = (rng.uniform(-jitter, jitter) * w) if (rng and jitter and total) else 0.0
        out[li] = w * total * scale + noise
    return out


class MockEngine(BaseEngine):
    mock = True

    def __init__(self, vectors_dir: Path | None = None) -> None:
        super().__init__(MOCK_MODEL_ID, vectors_dir, device="cpu (mock)")
        self._target_layer = resolve_target_layer(MOCK_NUM_LAYERS)
        self._layers = layer_window(MOCK_NUM_LAYERS, self._target_layer)
        self._layer_readouts = {i: 0.0 for i in self._layers}
        self._coeffs = mock_layer_coefficients(self._layers)
        self._ready = True

    def load(self, allow_missing_vectors: bool = True) -> None:
        self._ready = True

    def shutdown(self) -> None:
        pass

    # Live α changes also refresh the readouts immediately (like a forward pass would).
    def set_alphas(self, alphas: dict[str, float]) -> dict[str, float]:
        result = super().set_alphas(alphas)
        self._refresh_readouts()
        return result

    def _refresh_readouts(self, jitter: float = 0.0, rng: random.Random | None = None) -> None:
        with self._lock:
            self._layer_readouts = mock_readouts(
                self._alphas, self._layers, self._target_layer, self._coeffs, jitter, rng
            )

    # ------------------------------------------------------------------
    def _pick_pole(self, rng: random.Random) -> tuple[Pole | None, str | None]:
        """Pick a (concept pole) weighted by current |α|; None = neutral."""
        alphas = self.get_alphas()
        weights = [max(0.0, abs(alphas[c]) - _DEAD_ZONE) for c in CONCEPTS]
        total = sum(weights)
        # ~3 units of combined |α| make concept language near-certain.
        if total <= 0 or rng.random() > min(0.95, total / 3.0):
            return None, None
        r = rng.random() * total
        for concept, w in zip(CONCEPTS, weights, strict=True):
            if r < w:
                bank = BANKS[concept]
                return (bank.positive if alphas[concept] > 0 else bank.negative), concept
            r -= w
        return None, None

    def _resolve_slot(self, slot: str, pole: Pole, rng: random.Random) -> str:
        """Resolve at emission time: if α has since changed, the word follows the new α."""
        live_pole, _ = self._pick_pole(rng)
        chosen = live_pole or pole
        pool = {
            "adjective": chosen.adjectives,
            "adverb": chosen.adverbs,
            "verb": chosen.verbs,
            "noun": chosen.nouns,
        }.get(slot)
        return rng.choice(pool) if pool else slot

    def _next_sentence(self, rng: random.Random, neutral_idx: int) -> tuple[list[str], int, Pole | None]:
        pole, _ = self._pick_pole(rng)
        if pole is None:
            sentence = NEUTRAL_SENTENCES[neutral_idx % len(NEUTRAL_SENTENCES)]
            return _TOKEN_RE.findall(sentence), neutral_idx + 1, None
        return _TOKEN_RE.findall(rng.choice(pole.sentences)), neutral_idx, pole

    def stream_tokens(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        stop: threading.Event,
    ) -> Iterator[str]:
        seed = zlib.crc32(prompt.encode("utf-8"))
        rng = random.Random(seed)
        delay = mock_delay_seconds()
        emitted = 0
        neutral_idx = 0
        first = True

        # Short "TTFT" so the UI skeleton is visible but not annoying.
        if stop.wait(min(0.25, delay * 5)):
            return

        while emitted < max_new_tokens:
            tokens, neutral_idx, pole = self._next_sentence(rng, neutral_idx)
            for raw in tokens:
                if emitted >= max_new_tokens or stop.is_set():
                    return
                slot = _SLOT_RE.match(raw)
                text = self._resolve_slot(slot.group(1), pole, rng) if (slot and pole) else raw
                for piece in text.split(" "):
                    if emitted >= max_new_tokens:
                        return
                    is_punct = not piece[:1].isalnum()
                    out = piece if (is_punct or first) else f" {piece}"
                    if first and piece:
                        out = piece[:1].upper() + piece[1:]
                    first = False
                    self._refresh_readouts(jitter=0.6, rng=rng)
                    emitted += 1
                    yield out
                    if stop.wait(delay * (0.6 + 0.8 * rng.random())):
                        return
            if stop.wait(delay):
                return
