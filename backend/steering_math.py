"""Pure-Python steering math (no torch) shared by the real and mock engines."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

from config import CONCEPTS, MAX_ALPHA


def layer_label(layer_idx: int) -> str:
    """HUD label for a layer index, e.g. 8 -> "L08"."""
    return f"L{layer_idx:02d}"


def clamp_alpha(value: float, max_alpha: float = MAX_ALPHA) -> float:
    """Clamp to [-max_alpha, max_alpha]; NaN / inf collapse to 0."""
    value = float(value)
    if math.isnan(value) or math.isinf(value):
        return 0.0
    return max(-max_alpha, min(max_alpha, value))


def layer_sigma(spread: int) -> float:
    """Gaussian width derived from the layer window: sigma = spread / 2."""
    return spread / 2.0


def layer_weight(layer_idx: int, target: int, spread: int) -> float:
    """Gaussian kernel across layers, w_l = exp(-(l - target)^2 / (2 sigma^2)),
    sigma = spread / 2. Equals 1.0 at the target layer; layers beyond
    ``target ± spread`` (outside the hooked window) get 0."""
    if spread <= 0:
        return 1.0 if layer_idx == target else 0.0
    dist = abs(layer_idx - target)
    if dist > spread:
        return 0.0
    sigma = layer_sigma(spread)
    return math.exp(-(dist * dist) / (2.0 * sigma * sigma))


def layer_weights(layers: Iterable[int], target: int, spread: int) -> dict[int, float]:
    return {li: layer_weight(li, target, spread) for li in layers}


def intensity(alphas: Mapping[str, float], max_alpha: float = MAX_ALPHA) -> float:
    """Mean |alpha| across concepts, normalised to [0, 1]."""
    if not alphas:
        return 0.0
    total = sum(abs(v) for v in alphas.values())
    return float(min(1.0, total / len(alphas) / max_alpha))


def zero_alphas() -> dict[str, float]:
    return {c: 0.0 for c in CONCEPTS}
