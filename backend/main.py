"""FastAPI entrypoint for real-time activation steering."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from config import (
    DEFAULT_MAX_NEW_TOKENS,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    MAX_ALPHA,
    MODEL_ID,
    PROJECT_ROOT,
    cors_origins,
    is_mock,
)
from diagnostics import build_warnings
from engine_factory import get_engine
from generation import GenerationController, GenerationParams, run_generation

# Load .env from repo root (and cwd) before engine init
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("steering.api")

SSE_KEEPALIVE_SECONDS = 10.0
controller = GenerationController()


class SteerRequest(BaseModel):
    tension: float = Field(0.0, ge=-MAX_ALPHA, le=MAX_ALPHA)
    surprise: float = Field(0.0, ge=-MAX_ALPHA, le=MAX_ALPHA)
    action: float = Field(0.0, ge=-MAX_ALPHA, le=MAX_ALPHA)
    mystery: float = Field(0.0, ge=-MAX_ALPHA, le=MAX_ALPHA)


class SteerResponse(BaseModel):
    alphas: dict[str, float]
    layer_readouts: dict[str, float]
    max_alpha: float


class Warning(BaseModel):
    level: str
    code: str
    message: str


class StatusResponse(BaseModel):
    ready: bool
    loading: bool = False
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
    vectors_missing: list[str] = []
    vectors_stub: bool = False
    generating: bool = False
    hf_token_present: bool = False
    mock: bool = False
    warnings: list[Warning] = []


def _hf_token_present() -> bool:
    return bool(os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN"))


def _check_hf_token_warning() -> None:
    if not is_mock() and "gemma" in MODEL_ID.lower() and not _hf_token_present():
        logger.warning(
            "HF_TOKEN is not set. Gemma models require accepting the model license "
            "on Hugging Face and setting HF_TOKEN in .env (see .env.example). "
            "Use STEERING_MOCK=1 for a model-free demo."
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    engine = get_engine()
    if is_mock():
        logger.info("STEERING_MOCK=1 — demo engine, no model will be loaded")
    else:
        _check_hf_token_warning()
        if os.getenv("STEERING_LAZY_LOAD", "0") == "1":
            logger.info("STEERING_LAZY_LOAD=1 — skipping model load at startup")
        else:
            # Load in the background so the API (and the HUD's status badge) is up immediately.
            threading.Thread(
                target=_load_quietly, args=(engine,), name="model-load", daemon=True
            ).start()
    yield
    controller.request_stop()
    try:
        engine.shutdown()
    except Exception:  # noqa: BLE001
        logger.debug("engine shutdown failed", exc_info=True)


def _load_quietly(engine) -> None:
    try:
        engine.load(allow_missing_vectors=True)
    except Exception as exc:  # noqa: BLE001
        logger.error(
            "Model failed to load at startup (%s). API reports ready=false. Set "
            "STEERING_LAZY_LOAD=1 to boot without the model, STEERING_MOCK=1 for a demo, "
            "or fix HF_TOKEN / vectors.",
            exc,
        )


app = FastAPI(title="Activation Steering API", version="1.1.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins(),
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
        "model_id": engine.model_id,
        "mock": engine.mock,
        "hf_token_present": _hf_token_present(),
    }


@app.get("/api/status", response_model=StatusResponse)
def status() -> StatusResponse:
    engine = get_engine()
    raw = engine.get_status()
    hf = _hf_token_present()
    return StatusResponse(
        **raw,
        generating=controller.active,
        hf_token_present=hf,
        warnings=build_warnings(raw, hf),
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
    return {"stopping": controller.request_stop()}


def _sse(event: dict[str, Any]) -> str:
    return f"data: {json.dumps(event)}\n\n"


@app.get("/api/stream")
async def stream(
    prompt: str = Query(..., min_length=1, max_length=4000),
    max_new_tokens: int = Query(DEFAULT_MAX_NEW_TOKENS, ge=1, le=512),
    temperature: float = Query(DEFAULT_TEMPERATURE, ge=0.0, le=2.0),
    top_p: float = Query(DEFAULT_TOP_P, ge=0.0, le=1.0),
) -> StreamingResponse:
    engine = get_engine()
    stop = controller.try_start()
    if stop is None:
        raise HTTPException(status_code=409, detail="Generation already in progress")

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    def emit(event: dict[str, Any] | None) -> None:
        try:
            loop.call_soon_threadsafe(queue.put_nowait, event)
        except RuntimeError:
            # Event loop already closed (server shutting down) — nobody is listening.
            pass

    params = GenerationParams(prompt, max_new_tokens, temperature, top_p)
    try:
        threading.Thread(
            target=run_generation,
            args=(engine, controller, stop, params, emit, _hf_token_present()),
            name="steering-gen",
            daemon=True,
        ).start()
    except Exception:
        controller.finish(stop)
        raise

    async def event_source() -> AsyncIterator[str]:
        try:
            yield ": connected\n\n"
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=SSE_KEEPALIVE_SECONDS)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if item is None:
                    break
                yield _sse(item)
        finally:
            # Client went away (or we finished): make sure the worker winds down.
            stop.set()

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/load", response_model=StatusResponse)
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
