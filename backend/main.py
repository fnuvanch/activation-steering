"""FastAPI entrypoint for real-time activation steering."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from transformers import TextIteratorStreamer

from config import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    MAX_ALPHA,
    MODEL_ID,
    PROJECT_ROOT,
)
from steering_engine import SteeringEngine, get_engine

# Load .env from repo root (and cwd) before model init
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("steering.api")

# Generation control
_gen_lock = threading.Lock()
_gen_thread: threading.Thread | None = None
_stop_event = threading.Event()
_generating = False


class SteerRequest(BaseModel):
    tension: float = Field(0.0, ge=-MAX_ALPHA, le=MAX_ALPHA)
    surprise: float = Field(0.0, ge=-MAX_ALPHA, le=MAX_ALPHA)
    action: float = Field(0.0, ge=-MAX_ALPHA, le=MAX_ALPHA)
    mystery: float = Field(0.0, ge=-MAX_ALPHA, le=MAX_ALPHA)


class SteerResponse(BaseModel):
    alphas: dict[str, float]
    layer_readouts: dict[str, float]
    max_alpha: float


class StatusResponse(BaseModel):
    ready: bool
    model_id: str
    device: str
    dtype: str
    target_layer: int
    layers: list[int]
    concepts: list[str]
    alphas: dict[str, float]
    layer_readouts: dict[str, float]
    max_alpha: float
    load_error: str | None = None
    vectors_dir: str
    generating: bool = False
    hf_token_present: bool = False


def _hf_token_present() -> bool:
    return bool(os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN"))


def _check_hf_token_warning() -> None:
    if "gemma" in MODEL_ID.lower() and not _hf_token_present():
        logger.warning(
            "HF_TOKEN is not set. Gemma models require accepting the model license "
            "on Hugging Face and setting HF_TOKEN in .env (see .env.example)."
        )


def _intensity(alphas: dict[str, float]) -> float:
    if not alphas:
        return 0.0
    return float(sum(abs(v) for v in alphas.values()) / max(len(alphas), 1) / MAX_ALPHA)


@asynccontextmanager
async def lifespan(app: FastAPI):
    _check_hf_token_warning()
    engine = get_engine()
    lazy = os.getenv("STEERING_LAZY_LOAD", "0") == "1"
    if lazy:
        logger.info("STEERING_LAZY_LOAD=1 — skipping model load at startup")
    else:
        try:
            engine.load(allow_missing_vectors=True)
        except Exception as exc:  # noqa: BLE001
            logger.error(
                "Model failed to load at startup (%s). API will report ready=false. "
                "Set STEERING_LAZY_LOAD=1 to boot without the model, or fix HF_TOKEN / vectors.",
                exc,
            )
    yield
    try:
        _stop_event.set()
        engine.shutdown()
    except Exception:  # noqa: BLE001
        pass


app = FastAPI(
    title="Activation Steering API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, Any]:
    engine = get_engine()
    return {
        "ok": True,
        "ready": engine.ready,
        "model_id": MODEL_ID,
        "hf_token_present": _hf_token_present(),
    }


@app.get("/api/status", response_model=StatusResponse)
def status() -> StatusResponse:
    engine = get_engine()
    raw = engine.get_status()
    return StatusResponse(
        **raw,
        generating=_generating,
        hf_token_present=_hf_token_present(),
    )


@app.post("/api/steer", response_model=SteerResponse)
def steer(body: SteerRequest) -> SteerResponse:
    engine = get_engine()
    alphas = engine.set_alphas(body.model_dump())
    return SteerResponse(
        alphas=alphas,
        layer_readouts=engine.get_layer_readouts(),
        max_alpha=MAX_ALPHA,
    )


@app.post("/api/reset", response_model=SteerResponse)
def reset() -> SteerResponse:
    engine = get_engine()
    alphas = engine.reset_alphas()
    return SteerResponse(
        alphas=alphas,
        layer_readouts=engine.get_layer_readouts(),
        max_alpha=MAX_ALPHA,
    )


@app.post("/api/stop")
def stop_generation() -> dict[str, bool]:
    _stop_event.set()
    return {"stopping": True}


def _build_prompt(tokenizer, prompt: str) -> str:
    """Apply chat template when available so instruct models behave."""
    messages = [{"role": "user", "content": prompt}]
    try:
        if hasattr(tokenizer, "apply_chat_template"):
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
    except Exception:  # noqa: BLE001 — fall back to raw prompt
        logger.debug("chat template unavailable; using raw prompt", exc_info=True)
    return prompt


def _run_generation(
    engine: SteeringEngine,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    queue: asyncio.Queue,
    loop: asyncio.AbstractEventLoop,
) -> None:
    global _generating

    def put(event: dict[str, Any]) -> None:
        asyncio.run_coroutine_threadsafe(queue.put(event), loop)

    try:
        if not engine.ready:
            # Attempt lazy load
            engine.load(allow_missing_vectors=True)

        tokenizer = engine.tokenizer
        model = engine.model
        text = _build_prompt(tokenizer, prompt)
        inputs = tokenizer(text, return_tensors="pt")
        inputs = {k: v.to(engine.device) for k, v in inputs.items()}

        streamer = TextIteratorStreamer(
            tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        gen_kwargs = dict(
            **inputs,
            streamer=streamer,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5),
            top_p=top_p,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

        def _generate() -> None:
            try:
                model.generate(**gen_kwargs)
            except Exception as exc:  # noqa: BLE001
                put({"type": "error", "message": str(exc), "done": True})

        worker = threading.Thread(target=_generate, name="hf-generate", daemon=True)
        worker.start()

        for piece in streamer:
            if _stop_event.is_set():
                break
            # Streamer may yield multi-token chunks; emit each piece as a token event
            token_text = piece
            if not token_text:
                continue
            alphas = engine.get_alphas()
            put(
                {
                    "type": "token",
                    "token": token_text,
                    "alphas": alphas,
                    "layer_readouts": engine.get_layer_readouts(),
                    "intensity": _intensity(alphas),
                    "done": False,
                }
            )

        worker.join(timeout=5.0)
        alphas = engine.get_alphas()
        put(
            {
                "type": "done",
                "token": "",
                "alphas": alphas,
                "layer_readouts": engine.get_layer_readouts(),
                "intensity": _intensity(alphas),
                "done": True,
                "stopped": _stop_event.is_set(),
            }
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("generation failed")
        put(
            {
                "type": "error",
                "message": str(exc),
                "token": "",
                "alphas": engine.get_alphas() if engine.ready else {},
                "layer_readouts": engine.get_layer_readouts() if engine.ready else {},
                "intensity": 0.0,
                "done": True,
            }
        )
    finally:
        _generating = False
        put(None)  # sentinel


@app.get("/api/stream")
async def stream(
    prompt: str = Query(..., min_length=1, max_length=4000),
    max_new_tokens: int = Query(DEFAULT_MAX_NEW_TOKENS, ge=1, le=512),
    temperature: float = Query(DEFAULT_TEMPERATURE, ge=0.0, le=2.0),
    top_p: float = Query(DEFAULT_TOP_P, ge=0.0, le=1.0),
) -> StreamingResponse:
    global _gen_thread, _generating

    engine = get_engine()
    if _generating:
        raise HTTPException(status_code=409, detail="Generation already in progress")

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()

    with _gen_lock:
        if _generating:
            raise HTTPException(status_code=409, detail="Generation already in progress")
        _generating = True
        _stop_event.clear()
        _gen_thread = threading.Thread(
            target=_run_generation,
            args=(engine, prompt, max_new_tokens, temperature, top_p, queue, loop),
            name="steering-gen",
            daemon=True,
        )
        _gen_thread.start()

    async def event_source() -> AsyncIterator[str]:
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield f"data: {json.dumps(item)}\n\n"
                if item.get("done"):
                    # drain sentinel
                    continue
        except asyncio.CancelledError:
            _stop_event.set()
            raise

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/load")
def load_model() -> StatusResponse:
    """Explicit load endpoint (useful with STEERING_LAZY_LOAD=1)."""
    engine = get_engine()
    try:
        engine.load(allow_missing_vectors=True)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return status()


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host=host, port=port, reload=False)
