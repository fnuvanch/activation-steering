"""Central configuration for the activation-steering backend.

Swap MODEL_ID to try other small instruct models on CPU, e.g.:
  - google/gemma-3-270m-it   (default; needs HF license accept + HF_TOKEN)
  - google/gemma-3-1b-it
  - meta-llama/Llama-3.2-1B-Instruct
"""

from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
MODEL_ID: str = os.getenv("MODEL_ID", "google/gemma-3-270m-it")

# PyTorch device / dtype — Intel macOS / no-CUDA target
DEVICE: str = "cpu"
DTYPE_NAME: str = "float32"  # torch.float32; do not use bfloat16 or MPS half

# ---------------------------------------------------------------------------
# Steering layers
# ---------------------------------------------------------------------------
# Nominal mid-network layer. Clamped at load time to int(num_hidden_layers * 0.65).
TARGET_LAYER: int = 12
LAYER_SPREAD: int = 3

# Soft max |α| exposed to the UI / API
MAX_ALPHA: float = 12.0

# Concepts steered at inference time
CONCEPTS: tuple[str, ...] = ("tension", "surprise", "action", "mystery")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BACKEND_DIR: Path = Path(__file__).resolve().parent
VECTORS_DIR: Path = BACKEND_DIR / "vectors"
PROJECT_ROOT: Path = BACKEND_DIR.parent

# Generation defaults
DEFAULT_MAX_NEW_TOKENS: int = 128
DEFAULT_TEMPERATURE: float = 0.8
DEFAULT_TOP_P: float = 0.95


def resolve_target_layer(num_hidden_layers: int, requested: int | None = None) -> int:
    """Clamp TARGET_LAYER into a safe mid-network band for the loaded model."""
    if num_hidden_layers <= 0:
        raise ValueError("num_hidden_layers must be positive")
    cap = max(0, int(num_hidden_layers * 0.65))
    base = TARGET_LAYER if requested is None else requested
    return max(0, min(base, cap, num_hidden_layers - 1))


def layer_window(num_hidden_layers: int, target: int | None = None) -> list[int]:
    """Return sorted unique layer indices in [target ± LAYER_SPREAD], in-bounds."""
    t = resolve_target_layer(num_hidden_layers) if target is None else target
    lo = max(0, t - LAYER_SPREAD)
    hi = min(num_hidden_layers - 1, t + LAYER_SPREAD)
    return list(range(lo, hi + 1))
