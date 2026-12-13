"""Thread-safe real-time steering engine with residual-stream forward hooks."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

from config import (
    CONCEPTS,
    DEVICE,
    DTYPE_NAME,
    LAYER_SPREAD,
    MODEL_ID,
    TARGET_LAYER,
    VECTORS_DIR,
    layer_window,
    resolve_target_layer,
)
from engine_base import BaseEngine
from steering_math import layer_weight
from steering_ops import compute_delta, project_readout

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


class _StopOnEvent(StoppingCriteria):
    """Ends ``model.generate`` at the next step once the stop event is set."""

    def __init__(self, event: threading.Event) -> None:
        self._event = event

    def __call__(self, input_ids: torch.LongTensor, scores: Any, **kwargs: Any) -> torch.BoolTensor:
        return torch.full(
            (input_ids.shape[0],),
            self._event.is_set(),
            dtype=torch.bool,
            device=input_ids.device,
        )


def build_prompt(tokenizer: Any, prompt: str) -> str:
    """Apply the chat template when available so instruct models behave."""
    messages = [{"role": "user", "content": prompt}]
    try:
        if hasattr(tokenizer, "apply_chat_template"):
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
    except Exception:  # noqa: BLE001 — fall back to the raw prompt
        logger.debug("chat template unavailable; using raw prompt", exc_info=True)
    return prompt


class SteeringEngine(BaseEngine):
    """Loads model + CAA vectors and injects Δ_l = w_l Σ_c α_c v_{c,l} live."""

    def __init__(
        self,
        model_id: str | None = None,
        vectors_dir: Path | None = None,
        device: str = DEVICE,
    ) -> None:
        super().__init__(model_id or MODEL_ID, vectors_dir, device)
        self.dtype = _torch_dtype()
        self._load_lock = threading.Lock()
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._vectors: dict[str, dict[int, torch.Tensor]] = {}
        self._target_layer = TARGET_LAYER
        self._model: nn.Module | None = None
        self._tokenizer: Any = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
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
        """Load tokenizer, model, vectors, and register forward hooks (idempotent).

        Serialised by a dedicated load lock so status / steer calls (which use the state
        lock) stay responsive during the slow download + weight load.
        """
        with self._load_lock:
            if self._ready:
                return
            self._loading = True
            try:
                self._load_impl(allow_missing_vectors=allow_missing_vectors)
                with self._lock:
                    self._load_error = None
            except Exception as exc:  # noqa: BLE001 — surface to API callers
                with self._lock:
                    self._clear_hooks()
                    self._ready = False
                    self._load_error = str(exc)
                logger.exception("SteeringEngine load failed")
                raise
            finally:
                self._loading = False

    def _load_impl(self, allow_missing_vectors: bool) -> None:
        token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
        auth_kwargs: dict[str, Any] = {}
        if token:
            auth_kwargs["token"] = token

        logger.info("Loading tokenizer %s", self.model_id)
        tokenizer = AutoTokenizer.from_pretrained(self.model_id, **auth_kwargs)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        logger.info("Loading model %s on %s / %s", self.model_id, self.device, self.dtype)
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True,
            **auth_kwargs,
        )
        model.to(self.device)
        model.eval()
        self.install(model, tokenizer, allow_missing_vectors=allow_missing_vectors)

    def install(
        self,
        model: nn.Module,
        tokenizer: Any,
        allow_missing_vectors: bool = True,
    ) -> None:
        """Attach an already-loaded model: pick layers, load vectors, register hooks."""
        with self._lock:
            self._clear_hooks()
            self._model = model
            self._tokenizer = tokenizer
            n_layers = _num_hidden_layers(model)
            self._target_layer = resolve_target_layer(n_layers, TARGET_LAYER)
            self._layers = layer_window(n_layers, self._target_layer)
            self._layer_readouts = {i: 0.0 for i in self._layers}
            self._vectors = self._load_vectors(
                hidden_size=_hidden_size(model),
                allow_missing=allow_missing_vectors,
            )
            self._register_hooks()
            self._ready = True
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
        missing: list[str] = []
        stub = False
        for concept in CONCEPTS:
            path = self.vectors_dir / f"{concept}.pt"
            if not path.exists():
                msg = f"Missing vector file: {path}"
                if not allow_missing:
                    raise FileNotFoundError(msg)
                logger.warning("%s — using zero stubs", msg)
                missing.append(concept)
                out[concept] = {
                    li: torch.zeros(hidden_size, dtype=self.dtype, device=self.device)
                    for li in self._layers
                }
                continue

            payload = torch.load(path, map_location="cpu", weights_only=True)
            layer_map: dict[int, torch.Tensor] = {}
            if isinstance(payload, dict) and "layers" in payload:
                raw = payload["layers"]
                stub = stub or bool(payload.get("stub", False))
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
                    # Stub / mismatched dims: pad or truncate to the model's hidden size
                    fixed = torch.zeros(hidden_size, dtype=self.dtype, device=self.device)
                    n = min(hidden_size, t.numel())
                    fixed[:n] = t[:n]
                    t = fixed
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
        self._vectors_missing = missing
        self._vectors_stub = stub
        return out

    # ------------------------------------------------------------------
    # Hooks
    # ------------------------------------------------------------------
    def _register_hooks(self) -> None:
        self._clear_hooks()
        layers = _get_decoder_layers(self.model)
        for layer_idx in self._layers:
            if layer_idx >= len(layers):
                continue
            handle = layers[layer_idx].register_forward_hook(self._make_hook(layer_idx))
            self._hooks.append(handle)

    def _clear_hooks(self) -> None:
        for h in self._hooks:
            try:
                h.remove()
            except Exception:  # noqa: BLE001
                logger.debug("hook removal failed", exc_info=True)
        self._hooks.clear()

    @property
    def hook_count(self) -> int:
        return len(self._hooks)

    def _make_hook(self, layer_idx: int):
        weight = layer_weight(layer_idx, self._target_layer, LAYER_SPREAD)

        def hook(_module: nn.Module, _inputs: Any, output: Any) -> Any:
            # HF decoder layers return a Tensor or (Tensor, ...)
            if isinstance(output, tuple):
                hidden, rest = output[0], output[1:]
            else:
                hidden, rest = output, None

            if not torch.is_tensor(hidden) or hidden.dim() < 2:
                return output

            with self._lock:
                alphas = dict(self._alphas)
                vectors = self._vectors

            delta = compute_delta(alphas, vectors, layer_idx, weight, hidden)
            if delta is not None:
                # Inject into the residual stream at the last token position
                hidden = hidden.clone()
                hidden[..., -1, :] = hidden[..., -1, :] + delta

            readout = project_readout(hidden[..., -1, :], delta)
            with self._lock:
                self._layer_readouts[layer_idx] = readout

            if delta is None:
                return output
            return hidden if rest is None else (hidden, *rest)

        return hook

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def stream_tokens(
        self,
        prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        stop: threading.Event,
    ) -> Iterator[str]:
        if not self._ready:
            self.load(allow_missing_vectors=True)

        tokenizer, model = self.tokenizer, self.model
        inputs = tokenizer(build_prompt(tokenizer, prompt), return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

        gen_kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5),
            top_p=top_p,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            stopping_criteria=StoppingCriteriaList([_StopOnEvent(stop)]),
        )
        failure: list[BaseException] = []

        def _generate() -> None:
            try:
                model.generate(**gen_kwargs)
            except BaseException as exc:  # noqa: BLE001
                failure.append(exc)
                # Unblock the consumer: the streamer never ends if generate() raises.
                streamer.on_finalized_text("", stream_end=True)

        worker = threading.Thread(target=_generate, name="hf-generate", daemon=True)
        worker.start()
        try:
            for piece in streamer:
                if stop.is_set():
                    break
                if piece:
                    yield piece
        finally:
            stop.set()  # also halts generate() if the consumer left early
            worker.join(timeout=10.0)
        if failure:
            raise RuntimeError(str(failure[0])) from failure[0]

    def shutdown(self) -> None:
        with self._lock:
            self._clear_hooks()
            self._model = None
            self._tokenizer = None
            self._ready = False
