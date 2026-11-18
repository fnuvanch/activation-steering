#!/usr/bin/env python3
"""Extract Contrastive Activation Addition (CAA) steering vectors.

For each concept (tension, surprise, action, mystery) we average residual-stream
activations at the final token over layers [TARGET_LAYER ± LAYER_SPREAD], for
≥8 contrastive (positive − negative) prompt pairs, then unit-L2-normalize and
save to backend/vectors/{concept}.pt.

Usage (from repo root, with HF_TOKEN set and model license accepted):

  cd backend
  python extract_vectors.py

Optional:

  python extract_vectors.py --model google/gemma-3-1b-it --out ./vectors
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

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
from steering_engine import _get_decoder_layers, _hidden_size, _num_hidden_layers

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("extract_vectors")

# ---------------------------------------------------------------------------
# Contrastive pairs (≥8 per concept). Positive = concept present / amplified.
# ---------------------------------------------------------------------------
CONTRASTIVE_PAIRS: dict[str, list[tuple[str, str]]] = {
    "tension": [
        (
            "The rope creaked as the climber hung over the endless drop, fingers slipping.",
            "The climber stood safely on flat ground and checked their gear calmly.",
        ),
        (
            "Every second stretched; the fuse hissed toward the charge in the dark room.",
            "They sat on the porch watching clouds drift with nothing urgent to do.",
        ),
        (
            "Her heartbeat hammered as footsteps approached the locked closet door.",
            "She sipped tea while birds chirped outside the open kitchen window.",
        ),
        (
            "The cable car swayed violently above the canyon as bolts rattled loose.",
            "The elevator rose smoothly between floors with soft music playing.",
        ),
        (
            "He held his breath, knowing one wrong word would shatter the ceasefire.",
            "He spoke casually about weekend plans over a quiet lunch.",
        ),
        (
            "The thin ice cracked beneath each careful step across the frozen lake.",
            "They walked a dry paved path through the park at noon.",
        ),
        (
            "Sirens wailed closer while the hostage negotiated for more time.",
            "Neighbors waved hello as kids played hopscotch on the sidewalk.",
        ),
        (
            "The jury leaned forward as the verdict envelope was slowly opened.",
            "The clerk stamped routine paperwork and filed it without comment.",
        ),
        (
            "Sweat stung his eyes as the countdown hit single digits.",
            "He relaxed on the couch browsing mild weather forecasts.",
        ),
        (
            "The knife rested on the table between them; neither dared look away.",
            "They shared a bowl of fruit and joked about an old movie.",
        ),
    ],
    "surprise": [
        (
            "The sealed crate burst open and a living peacock strutted into the lobby.",
            "The sealed crate contained the expected spare printer cartridges.",
        ),
        (
            "She opened the letter and gasped: she had won the entire estate.",
            "She opened the letter and found a standard utility bill.",
        ),
        (
            "The quiet librarian suddenly leapt onto the desk and announced a heist.",
            "The librarian quietly shelved returns and adjusted her glasses.",
        ),
        (
            "Lightning painted a message across the sky in perfect handwriting.",
            "The sky stayed evenly gray with a gentle drizzle.",
        ),
        (
            "His reflection winked first, then stepped out of the bathroom mirror.",
            "His reflection matched him exactly as he washed his hands.",
        ),
        (
            "The subway doors opened onto a sunlit beach instead of the platform.",
            "The subway doors opened onto the familiar tiled station.",
        ),
        (
            "They discovered the moon had been replaced overnight by a giant coin.",
            "They saw the usual full moon above the quiet neighborhood.",
        ),
        (
            "The cake sang opera when the birthday candles were lit.",
            "The birthday candles burned normally on a plain chocolate cake.",
        ),
        (
            "A forgotten door in the attic led into a bustling medieval market.",
            "The attic held dusty boxes of winter coats and old photos.",
        ),
        (
            "The GPS calmly instructed them to drive straight into the ocean.",
            "The GPS guided them along the highway to their hotel.",
        ),
    ],
    "action": [
        (
            "She sprinted across the rooftops, vaulting vents as drones chased her.",
            "She sat still at her desk reviewing a spreadsheet of expenses.",
        ),
        (
            "He kicked the door down and rolled into the smoke-filled corridor.",
            "He waited politely until someone unlocked the office door.",
        ),
        (
            "Engines roared as the convoy blasted through the barricade at dawn.",
            "The cars idled in traffic while drivers checked their phones.",
        ),
        (
            "Fighters clashed midair, blades sparking above the collapsing bridge.",
            "Spectators watched a calm chess match in the community hall.",
        ),
        (
            "They dove from the helicopter into the stormy sea without hesitation.",
            "They stayed on the pier and watched the calm water.",
        ),
        (
            "Gunfire erupted; she returned fire while sprinting for cover.",
            "She filed reports in a silent cubicle under fluorescent lights.",
        ),
        (
            "The chase tore through the market, carts flipping in their wake.",
            "They strolled the market browsing fruit without urgency.",
        ),
        (
            "He swung across the atrium on a cable and smashed through the glass.",
            "He took the elevator and walked to the meeting room.",
        ),
        (
            "Horses thundered across the plain as riders loosed arrows at full gallop.",
            "Horses grazed quietly while riders sat under a shade tree.",
        ),
        (
            "She slammed the throttle and launched the speeder into the canyon run.",
            "She parked carefully and walked to the grocery store.",
        ),
    ],
    "mystery": [
        (
            "A cipher carved into the oak pointed to a house that should not exist.",
            "A grocery list on the fridge reminded them to buy milk.",
        ),
        (
            "Every clock in town stopped at 3:17 the night the stranger arrived.",
            "The clocks ran normally through an uneventful Tuesday evening.",
        ),
        (
            "The map's ink rearranged itself whenever nobody was watching.",
            "The map stayed printed and unchanging on the table.",
        ),
        (
            "Footprints entered the sealed vault but none led out again.",
            "The vault log showed a routine authorized morning inspection.",
        ),
        (
            "Her name appeared in a diary written fifty years before she was born.",
            "Her name appeared only on her own recent appointment calendar.",
        ),
        (
            "The lighthouse beam spelled coordinates to a sunken archive.",
            "The lighthouse swept the coast on its ordinary rotation.",
        ),
        (
            "Whispers in the static named a street that city records denied.",
            "The radio played ordinary weather updates and soft rock.",
        ),
        (
            "A key without a lock was found inside a fish caught upstream.",
            "They found spare house keys on the usual hook by the door.",
        ),
        (
            "Portraits in the gallery turned to face a blank spot on the wall.",
            "Portraits hung straight and unchanged during the museum tour.",
        ),
        (
            "The unfinished letter ended mid-sentence with a bloody fingerprint.",
            "The finished letter politely confirmed next week's lunch plans.",
        ),
    ],
}


def _torch_dtype() -> torch.dtype:
    if DTYPE_NAME != "float32":
        raise RuntimeError("extract_vectors requires float32")
    return torch.float32


@torch.no_grad()
def _final_token_residuals(
    model: torch.nn.Module,
    tokenizer,
    text: str,
    layers: list[int],
    device: str,
) -> dict[int, torch.Tensor]:
    """Return residual-stream vectors at the last token for selected layers."""
    encoded = tokenizer(text, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    captured: dict[int, torch.Tensor] = {}
    handles = []
    decoder = _get_decoder_layers(model)

    def make_hook(idx: int):
        def hook(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            # last token residual
            captured[idx] = h[0, -1, :].detach().float().cpu()

        return hook

    for idx in layers:
        handles.append(decoder[idx].register_forward_hook(make_hook(idx)))

    try:
        model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        for h in handles:
            h.remove()

    return captured


def extract_concept_vectors(
    model: torch.nn.Module,
    tokenizer,
    concept: str,
    pairs: list[tuple[str, str]],
    layers: list[int],
    device: str,
) -> dict[int, torch.Tensor]:
    if len(pairs) < 8:
        raise ValueError(f"{concept}: need ≥8 contrastive pairs, got {len(pairs)}")

    sums: dict[int, torch.Tensor] = {}
    counts: dict[int, int] = {}

    for i, (pos, neg) in enumerate(pairs):
        logger.info("[%s] pair %d/%d", concept, i + 1, len(pairs))
        pos_acts = _final_token_residuals(model, tokenizer, pos, layers, device)
        neg_acts = _final_token_residuals(model, tokenizer, neg, layers, device)
        for li in layers:
            diff = pos_acts[li] - neg_acts[li]
            if li not in sums:
                sums[li] = diff.clone()
                counts[li] = 1
            else:
                sums[li] += diff
                counts[li] += 1

    out: dict[int, torch.Tensor] = {}
    for li in layers:
        mean = sums[li] / float(counts[li])
        norm = torch.linalg.vector_norm(mean)
        if float(norm) < 1e-8:
            logger.warning("[%s] L%s near-zero vector; leaving unnormalized", concept, li)
            out[li] = mean
        else:
            out[li] = mean / norm
    return out


def write_stub_vectors(
    out_dir: Path,
    hidden_size: int = 64,
    layers: list[int] | None = None,
) -> None:
    """Write tiny deterministic unit stubs for import / API smoke tests."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if layers is None:
        # Nominal window around default TARGET_LAYER
        t = TARGET_LAYER
        layers = list(range(max(0, t - LAYER_SPREAD), t + LAYER_SPREAD + 1))

    g = torch.Generator().manual_seed(42)
    for concept in CONCEPTS:
        layer_map: dict[int, torch.Tensor] = {}
        for li in layers:
            v = torch.randn(hidden_size, generator=g, dtype=torch.float32)
            v = v / (torch.linalg.vector_norm(v) + 1e-8)
            layer_map[li] = v
        path = out_dir / f"{concept}.pt"
        torch.save(
            {
                "concept": concept,
                "layers": layer_map,
                "hidden_size": hidden_size,
                "stub": True,
                "model_id": "stub",
            },
            path,
        )
        logger.info("Wrote stub %s", path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract CAA steering vectors")
    parser.add_argument("--model", default=os.getenv("MODEL_ID", MODEL_ID))
    parser.add_argument("--out", type=Path, default=VECTORS_DIR)
    parser.add_argument(
        "--stubs-only",
        action="store_true",
        help="Write tiny stub .pt files without loading a model",
    )
    parser.add_argument("--stub-dim", type=int, default=64)
    args = parser.parse_args(argv)

    if args.stubs_only:
        write_stub_vectors(args.out, hidden_size=args.stub_dim)
        return 0

    token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")
    if not token and "gemma" in args.model.lower():
        logger.error(
            "HF_TOKEN is not set. Gemma models require accepting the license on "
            "Hugging Face and authenticating. Copy .env.example → .env and set HF_TOKEN."
        )
        return 1

    auth_kwargs = {"token": token} if token else {}
    dtype = _torch_dtype()
    device = DEVICE

    logger.info("Loading tokenizer/model %s on %s", args.model, device)
    tokenizer = AutoTokenizer.from_pretrained(args.model, **auth_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        **auth_kwargs,
    )
    model.to(device)
    model.eval()

    n_layers = _num_hidden_layers(model)
    target = resolve_target_layer(n_layers, TARGET_LAYER)
    layers = layer_window(n_layers, target)
    hidden = _hidden_size(model)
    logger.info(
        "num_layers=%s target=%s window=%s hidden=%s",
        n_layers,
        target,
        layers,
        hidden,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    for concept in CONCEPTS:
        pairs = CONTRASTIVE_PAIRS[concept]
        layer_vecs = extract_concept_vectors(
            model, tokenizer, concept, pairs, layers, device
        )
        path = args.out / f"{concept}.pt"
        torch.save(
            {
                "concept": concept,
                "layers": {int(k): v.cpu() for k, v in layer_vecs.items()},
                "hidden_size": hidden,
                "model_id": args.model,
                "target_layer": target,
                "layer_spread": LAYER_SPREAD,
                "stub": False,
                "num_pairs": len(pairs),
            },
            path,
        )
        logger.info("Saved %s (%d layers)", path, len(layer_vecs))

    logger.info("Done. Vectors in %s", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
