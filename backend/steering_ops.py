"""Torch tensor ops for the steering hook (delta injection + signed readout)."""

from __future__ import annotations

from collections.abc import Mapping

import torch


def compute_delta(
    alphas: Mapping[str, float],
    vectors: Mapping[str, Mapping[int, torch.Tensor]],
    layer_idx: int,
    weight: float,
    like: torch.Tensor,
) -> torch.Tensor | None:
    """Δ_l = w_l · Σ_c α_c · v_{c,l}, shaped/typed like the hidden dim of ``like``.

    Returns ``None`` when nothing contributes (all α ≈ 0, zero weight or no vectors),
    so callers can skip cloning the residual stream.
    """
    if weight == 0.0:
        return None
    delta: torch.Tensor | None = None
    for concept, alpha in alphas.items():
        if abs(alpha) < 1e-8:
            continue
        vec = vectors.get(concept, {}).get(layer_idx)
        if vec is None:
            continue
        term = float(alpha) * vec.to(device=like.device, dtype=like.dtype)
        delta = term if delta is None else delta + term
    if delta is None:
        return None
    return weight * delta


def project_readout(hidden_last: torch.Tensor, delta: torch.Tensor | None) -> float:
    """Signed projection of the (batch-mean) last-token state onto the steering
    direction. 0.0 when there is no active steering direction."""
    if delta is None:
        return 0.0
    d = delta.detach().float()
    norm = torch.linalg.vector_norm(d)
    if float(norm) <= 1e-8:
        return 0.0
    last = hidden_last.detach().float()
    if last.dim() > 1:
        last = last.mean(dim=0)
    return float(torch.dot(last, d / norm).item())
