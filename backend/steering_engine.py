"""Thread-safe real-time steering engine with residual-stream forward hooks."""

from __future__ import annotations

import logging
import math
import os
import threading
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import (
    CONCEPTS,
    DEVICE,
    DTYPE_NAME,
    LAYER_SPREAD,
    MAX_ALPHA,
    MODEL_ID,
    TARGET_LAYER,
    VECTORS_DIR,
    layer_window,
    resolve_target_layer,
)

logger = logging.getLogger(__name__)


def _torch_dtype() -> torch.dtype:
    if DTYPE_NAME != "float32":
        raise RuntimeError(
            f"Unsupported DTYPE_NAME={DTYPE_NAME!r}; this build requires float32 on CPU"
        )
    return torch.float32


def _get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate transformer decoder layers across common HF causal-LM layouts."""
    candidates = [
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("transformer", "h"),
        ("model", "decoder", "layers"),
    ]
    for parts in candidates:
        obj: Any = model
        ok = True
        for p in parts:
            if not hasattr(obj, p):
                ok = False
                break
            obj = getattr(obj, p)
        if ok and isinstance(obj, (nn.ModuleList, list)) and len(obj) > 0:
            return obj  # type: ignore[return-value]
    raise AttributeError(
        "Could not locate decoder layers on model "
        f"(tried {[ '.'.join(c) for c in candidates ]})"
    )


def _num_hidden_layers(model: nn.Module) -> int:
    cfg = getattr(model, "config", None)
    if cfg is not None:
        for key in ("num_hidden_layers", "n_layer", "num_layers"):
            val = getattr(cfg, key, None)
            if isinstance(val, int) and val > 0:
                return val
    return len(_get_decoder_layers(model))


def _hidden_size(model: nn.Module) -> int:
    cfg = getattr(model, "config", None)
    if cfg is not None:
        for key in ("hidden_size", "n_embd", "d_model"):
            val = getattr(cfg, key, None)
            if isinstance(val, int) and val > 0:
                return val
    layers = _get_decoder_layers(model)
    # Probe first linear in first block as last resort
    for mod in layers[0].modules():
        if isinstance(mod, nn.Linear):
            return int(mod.in_features)
    raise RuntimeError("Unable to determine hidden size")


def _layer_weight(layer_idx: int, target: int, spread: int) -> float:
    """Triangular / cosine falloff so TARGET_LAYER gets full weight."""
    if spread <= 0:
        return 1.0 if layer_idx == target else 0.0
    dist = abs(layer_idx - target)
    if dist > spread:
        return 0.0
    # Cosine window: 1 at center, 0 at edge+1
    return 0.5 * (1.0 + math.cos(math.pi * dist / (spread + 1e-8)))


class SteeringEngine:
    """Loads model + CAA vectors and injects Δ_l = w_l Σ_c α_c v_{c,l} live."""

    def __init__(
        self,
        model_id: str | None = None,
        vectors_dir: Path | None = None,
        device: str = DEVICE,
    ) -> None:
        self.model_id = model_id or MODEL_ID
        self.vectors_dir = Path(vectors_dir or VECTORS_DIR)
        self.device = device
        self.dtype = _torch_dtype()

        self._lock = threading.RLock()
        self._alphas: dict[str, float] = {c: 0.0 for c in CONCEPTS}
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._vectors: dict[str, dict[int, torch.Tensor]] = {}
        self._layer_readouts: dict[int, float] = {}
        self._target_layer = TARGET_LAYER
        self._layers: list[int] = []
        self._model: nn.Module | None = None
        self._tokenizer: Any = None
        self._ready = False
        self._load_error: str | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def load_error(self) -> str | None:
        return self._load_error

    @property
    def tokenizer(self) -> Any:
        if self._tokenizer is None:
            raise RuntimeError("Engine not loaded")
        return self._tokenizer

    @property
    def model(self) -> nn.Module:
        if self._model is None:
            raise RuntimeError("Engine not loaded")
        return self._model

    def load(self, allow_missing_vectors: bool = True) -> None:
        """Load tokenizer, model, vectors, and register forward hooks."""
        with self._lock:
            try:
                self._load_impl(allow_missing_vectors=allow_missing_vectors)
                self._ready = True
                self._load_error = None
            except Exception as exc:  # noqa: BLE001 — surface to API callers
                self._ready = False
                self._load_error = str(exc)
                logger.exception("SteeringEngine load failed")
                raise

    def _load_impl(self, allow_missing_vectors: bool) -> None:
        token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
        auth_kwargs: dict[str, Any] = {}
        if token:
            auth_kwargs["token"] = token

        logger.info("Loading tokenizer %s", self.model_id)
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_id, **auth_kwargs
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        logger.info("Loading model %s on %s / %s", self.model_id, self.device, self.dtype)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True,
            **auth_kwargs,
        )
        self._model.to(self.device)
        self._model.eval()

        n_layers = _num_hidden_layers(self._model)
        self._target_layer = resolve_target_layer(n_layers, TARGET_LAYER)
        self._layers = layer_window(n_layers, self._target_layer)
        self._layer_readouts = {i: 0.0 for i in self._layers}

        self._vectors = self._load_vectors(
            hidden_size=_hidden_size(self._model),
            allow_missing=allow_missing_vectors,
        )
        self._register_hooks()
        logger.info(
            "SteeringEngine ready: target_layer=%s layers=%s concepts=%s",
            self._target_layer,
            self._layers,
            list(self._vectors.keys()),
        )

    def _load_vectors(
        self, hidden_size: int, allow_missing: bool
    ) -> dict[str, dict[int, torch.Tensor]]:
        out: dict[str, dict[int, torch.Tensor]] = {}
        for concept in CONCEPTS:
            path = self.vectors_dir / f"{concept}.pt"
            if not path.exists():
                msg = f"Missing vector file: {path}"
                if not allow_missing:
                    raise FileNotFoundError(msg)
                logger.warning("%s — using zero stubs", msg)
                out[concept] = {
                    li: torch.zeros(hidden_size, dtype=self.dtype, device=self.device)
                    for li in self._layers
                }
                continue

            payload = torch.load(path, map_location="cpu", weights_only=True)
            layer_map: dict[int, torch.Tensor] = {}
            if isinstance(payload, dict) and "layers" in payload:
                raw = payload["layers"]
            elif isinstance(payload, dict):
                raw = payload
            else:
                raise ValueError(f"Unexpected vector format in {path}")

            for k, v in raw.items():
                li = int(k)
                if li not in self._layers:
                    continue
                t = v.detach().to(dtype=self.dtype, device=self.device).flatten()
                if t.numel() != hidden_size:
                    # Pad / truncate stub dims if model differs from extraction
                    fixed = torch.zeros(hidden_size, dtype=self.dtype, device=self.device)
                    n = min(hidden_size, t.numel())
                    fixed[:n] = t[:n]
                    t = fixed
                # Ensure unit L2 (stubs / reloads)
                norm = torch.linalg.vector_norm(t)
                if float(norm) > 1e-8:
                    t = t / norm
                layer_map[li] = t

            for li in self._layers:
                if li not in layer_map:
                    layer_map[li] = torch.zeros(
                        hidden_size, dtype=self.dtype, device=self.device
                    )
            out[concept] = layer_map
        return out

    def _register_hooks(self) -> None:
        self._clear_hooks()
        layers = _get_decoder_layers(self.model)
        for layer_idx in self._layers:
            if layer_idx >= len(layers):
                continue
            handle = layers[layer_idx].register_forward_hook(
                self._make_hook(layer_idx), with_kwargs=False
            )
            self._hooks.append(handle)

    def _clear_hooks(self) -> None:
        for h in self._hooks:
            try:
                h.remove()
            except Exception:  # noqa: BLE001
                pass
        self._hooks.clear()

    def _make_hook(self, layer_idx: int):
        def hook(_module: nn.Module, _inputs: Any, output: Any) -> Any:
            # HF decoder layers typically return Tensor or (Tensor, ...)
            if isinstance(output, tuple):
                hidden = output[0]
                rest = output[1:]
            else:
                hidden = output
                rest = None

            if not torch.is_tensor(hidden) or hidden.dim() < 2:
                return output

            with self._lock:
                alphas = dict(self._alphas)
                vectors = self._vectors

            delta = torch.zeros(
                hidden.shape[-1], dtype=hidden.dtype, device=hidden.device
            )
            w = _layer_weight(layer_idx, self._target_layer, LAYER_SPREAD)
            if w == 0.0:
                return output

            for concept, alpha in alphas.items():
                if abs(alpha) < 1e-8:
                    continue
                vmap = vectors.get(concept)
                if not vmap:
                    continue
                vec = vmap.get(layer_idx)
                if vec is None:
                    continue
                delta = delta + float(alpha) * vec.to(device=hidden.device, dtype=hidden.dtype)

            delta = w * delta
            # Inject into residual stream at the last token position
            hidden = hidden.clone()
            hidden[:, -1, :] = hidden[:, -1, :] + delta

            # Signed readout: projection of last-token state onto aggregate direction
            with torch.no_grad():
                last = hidden[:, -1, :].detach().float().mean(dim=0)
                if torch.linalg.vector_norm(delta.float()) > 1e-8:
                    direction = delta.detach().float()
                    direction = direction / (torch.linalg.vector_norm(direction) + 1e-8)
                    readout = float(torch.dot(last, direction).item())
                else:
                    readout = float(last.mean().item())
                with self._lock:
                    self._layer_readouts[layer_idx] = readout

            if rest is None:
                return hidden
            return (hidden, *rest)

        return hook

    # ------------------------------------------------------------------
    # Live controls
    # ------------------------------------------------------------------
    def set_alphas(self, alphas: dict[str, float]) -> dict[str, float]:
        """Update steering strengths. Values clamped to [-MAX_ALPHA, MAX_ALPHA]."""
        with self._lock:
            for concept in CONCEPTS:
                if concept in alphas:
                    val = float(alphas[concept])
                    if math.isnan(val) or math.isinf(val):
                        val = 0.0
                    self._alphas[concept] = max(-MAX_ALPHA, min(MAX_ALPHA, val))
            return dict(self._alphas)

    def reset_alphas(self) -> dict[str, float]:
        with self._lock:
            self._alphas = {c: 0.0 for c in CONCEPTS}
            self._layer_readouts = {i: 0.0 for i in self._layers}
            return dict(self._alphas)

    def get_alphas(self) -> dict[str, float]:
        with self._lock:
            return dict(self._alphas)

    def get_layer_readouts(self) -> dict[str, float]:
        """Return layer readouts keyed as L08-style labels for the HUD."""
        with self._lock:
            return {f"L{idx:02d}": float(val) for idx, val in sorted(self._layer_readouts.items())}

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "ready": self._ready,
                "model_id": self.model_id,
                "device": self.device,
                "dtype": DTYPE_NAME,
                "target_layer": self._target_layer,
                "layers": list(self._layers),
                "concepts": list(CONCEPTS),
                "alphas": dict(self._alphas),
                "layer_readouts": {
                    f"L{idx:02d}": float(val)
                    for idx, val in sorted(self._layer_readouts.items())
                },
                "max_alpha": MAX_ALPHA,
                "load_error": self._load_error,
                "vectors_dir": str(self.vectors_dir),
            }

    def shutdown(self) -> None:
        with self._lock:
            self._clear_hooks()
            self._model = None
            self._tokenizer = None
            self._ready = False


# Process-wide singleton (created by main.py)
_engine: SteeringEngine | None = None
_engine_lock = threading.Lock()


def get_engine() -> SteeringEngine:
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = SteeringEngine()
        return _engine
