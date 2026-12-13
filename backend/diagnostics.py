"""Human-readable warnings / error explanations surfaced to the HUD."""

from __future__ import annotations

from typing import Any

_AUTH_MARKERS = ("401", "403", "gated", "access to model", "restricted", "unauthorized", "token")


def explain_error(message: str, hf_token_present: bool, model_id: str) -> str:
    """Add an actionable hint to model-loading errors that look like HF auth problems."""
    lowered = message.lower()
    if any(m in lowered for m in _AUTH_MARKERS):
        if not hf_token_present:
            return (
                f"{message} — HF_TOKEN is missing. Accept the license at "
                f"https://huggingface.co/{model_id} and set HF_TOKEN in .env "
                "(see .env.example), or run in demo mode with STEERING_MOCK=1."
            )
        return (
            f"{message} — HF_TOKEN is set but was rejected. Make sure the token's account "
            f"accepted the license at https://huggingface.co/{model_id}."
        )
    return message


def build_warnings(status: dict[str, Any], hf_token_present: bool) -> list[dict[str, str]]:
    """Structured, ordered warnings for the UI banner (error > warning > info)."""
    out: list[dict[str, str]] = []

    def add(level: str, code: str, message: str) -> None:
        out.append({"level": level, "code": code, "message": message})

    if status.get("mock"):
        add(
            "info",
            "mock_mode",
            "Demo mode (STEERING_MOCK=1): simulated text and readouts, no model loaded.",
        )
        return out

    model_id = str(status.get("model_id", ""))
    if status.get("load_error"):
        add(
            "error",
            "load_failed",
            explain_error(str(status["load_error"]), hf_token_present, model_id),
        )
    elif status.get("loading"):
        add("info", "model_loading", "Loading model… the first run downloads weights and can take a while.")
    elif not status.get("ready"):
        add(
            "info",
            "model_not_loaded",
            "Model not loaded yet — it will load on the first generation (can take a while on CPU).",
        )

    if "gemma" in model_id.lower() and not hf_token_present:
        add(
            "warning",
            "hf_token_missing",
            "HF_TOKEN is not set. Gemma is gated: accept the license on Hugging Face and put "
            "HF_TOKEN in .env (see .env.example).",
        )

    if status.get("ready"):
        missing = status.get("vectors_missing") or []
        if missing:
            add(
                "warning",
                "vectors_missing",
                f"No steering vectors for: {', '.join(missing)}. Run `make extract` — "
                "those sliders currently have no effect.",
            )
        elif status.get("vectors_stub"):
            add(
                "warning",
                "vectors_stub",
                "Using stub vectors (random directions). Run `make extract` to compute real "
                "CAA vectors; steering will not be meaningful until then.",
            )
    return out
