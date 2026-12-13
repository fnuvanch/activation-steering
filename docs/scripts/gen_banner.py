#!/usr/bin/env python3
"""Generate docs/assets/banner.svg (hand-tuned layout, computed bar geometry)."""

from __future__ import annotations

import math
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "assets" / "banner.svg"

W, H = 1280, 420
AMBER, CYAN, VIOLET, RED = "#F0C14A", "#4CC9F0", "#A78BFA", "#E85D4C"
MONO = "'JetBrains Mono','SF Mono','Cascadia Mono',Menlo,Consolas,'DejaVu Sans Mono',monospace"

LAYERS = list(range(4, 21))  # L04..L20
TARGET, SPREAD = 12, 3
COL_W, COL_GAP = 22, 8
BAR_X0 = 700
BASE_Y = 318
CELL_H, CELL_GAP = 7, 3
MAX_CELLS = 20


def weight(layer: int) -> float:
    d = abs(layer - TARGET)
    if d > SPREAD:
        return 0.0
    return math.exp(-(d**2) / (2 * 1.8**2))


def bg_height(layer: int) -> int:
    # quiet baseline texture outside the steered window
    return 3 + int(2.2 * (1 + math.sin(layer * 1.7)) + 1.2 * (1 + math.cos(layer * 0.9)))


def lerp(a: str, b: str, t: float) -> str:
    pa = [int(a[i : i + 2], 16) for i in (1, 3, 5)]
    pb = [int(b[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02X}" for x, y in zip(pa, pb))


def bars() -> str:
    out: list[str] = []
    for i, layer in enumerate(LAYERS):
        x = BAR_X0 + i * (COL_W + COL_GAP)
        w = weight(layer)
        steered = w > 0
        n = 8 + int(round(w * 11)) if steered else bg_height(layer)
        n = min(n, MAX_CELLS)
        out.append(f'<g id="L{layer}">')
        for k in range(n):
            y = BASE_Y - (k + 1) * (CELL_H + CELL_GAP)
            if steered:
                t = k / max(n - 1, 1)
                if layer < TARGET:
                    base = lerp(CYAN, "#E8FBFF", 0.55 * t)
                elif layer > TARGET:
                    base = lerp(VIOLET, "#F1EBFF", 0.55 * t)
                else:
                    base = lerp(AMBER, "#FFE9A8", t)
                op = 0.35 + 0.65 * (0.4 + 0.6 * w) * (0.5 + 0.5 * t)
                out.append(
                    f'<rect x="{x}" y="{y}" width="{COL_W}" height="{CELL_H}" rx="1.5" '
                    f'fill="{base}" opacity="{op:.2f}"/>'
                )
            else:
                out.append(
                    f'<rect x="{x}" y="{y}" width="{COL_W}" height="{CELL_H}" rx="1.5" '
                    f'fill="#FFFFFF" opacity="0.10"/>'
                )
        if steered:
            out.append(
                f'<rect x="{x}" y="{BASE_Y - n * (CELL_H + CELL_GAP) - 4}" width="{COL_W}" height="2" '
                f'fill="{AMBER if layer == TARGET else CYAN}" opacity="0.9">'
                f'<animate attributeName="opacity" values="0.35;1;0.35" dur="{2.4 + 0.15 * abs(layer - TARGET):.2f}s" '
                f'begin="{0.12 * abs(layer - TARGET):.2f}s" repeatCount="indefinite"/></rect>'
            )
        label_fill = AMBER if layer == TARGET else (CYAN if steered else "#4A4A52")
        out.append(
            f'<text x="{x + COL_W / 2}" y="{BASE_Y + 20}" text-anchor="middle" font-size="9" '
            f'fill="{label_fill}" font-family="{MONO}">{layer}</text>'
        )
        out.append("</g>")
    return "\n".join(out)


def main() -> None:
    x_lo = BAR_X0 + LAYERS.index(TARGET - SPREAD) * (COL_W + COL_GAP) - 6
    x_hi = BAR_X0 + LAYERS.index(TARGET + SPREAD) * (COL_W + COL_GAP) + COL_W + 6
    x_c = BAR_X0 + LAYERS.index(TARGET) * (COL_W + COL_GAP) + COL_W / 2
    bars_right = BAR_X0 + len(LAYERS) * (COL_W + COL_GAP) - COL_GAP

    grid_v = "".join(
        f'<line x1="{x}" y1="0" x2="{x}" y2="{H}"/>' for x in range(0, W + 1, 40)
    )
    grid_h = "".join(
        f'<line x1="0" y1="{y}" x2="{W}" y2="{y}"/>' for y in range(0, H + 1, 40)
    )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="t d">
<title id="t">Activation Steering</title>
<desc id="d">Real-time representation engineering for LLMs: a HUD for steering residual-stream activations while tokens stream.</desc>
<defs>
  <radialGradient id="glowA" cx="12%" cy="8%" r="55%">
    <stop offset="0" stop-color="{AMBER}" stop-opacity="0.16"/><stop offset="1" stop-color="{AMBER}" stop-opacity="0"/>
  </radialGradient>
  <radialGradient id="glowV" cx="92%" cy="100%" r="60%">
    <stop offset="0" stop-color="{VIOLET}" stop-opacity="0.20"/><stop offset="1" stop-color="{VIOLET}" stop-opacity="0"/>
  </radialGradient>
  <radialGradient id="glowC" cx="68%" cy="30%" r="40%">
    <stop offset="0" stop-color="{CYAN}" stop-opacity="0.10"/><stop offset="1" stop-color="{CYAN}" stop-opacity="0"/>
  </radialGradient>
  <linearGradient id="title" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0" stop-color="#FFE9A8"/><stop offset="0.45" stop-color="{AMBER}"/><stop offset="1" stop-color="#F59E42"/>
  </linearGradient>
  <linearGradient id="rule" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0" stop-color="{AMBER}"/><stop offset="0.5" stop-color="{CYAN}"/><stop offset="1" stop-color="{VIOLET}"/>
  </linearGradient>
  <linearGradient id="band" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="{CYAN}" stop-opacity="0.00"/><stop offset="0.5" stop-color="{CYAN}" stop-opacity="0.07"/><stop offset="1" stop-color="{CYAN}" stop-opacity="0.00"/>
  </linearGradient>
  <linearGradient id="fadeR" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0" stop-color="#08080A" stop-opacity="0"/><stop offset="1" stop-color="#08080A" stop-opacity="0.85"/>
  </linearGradient>
  <filter id="soft" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="6"/></filter>
</defs>

<rect width="{W}" height="{H}" fill="#08080A"/>
<rect width="{W}" height="{H}" fill="url(#glowA)"/>
<rect width="{W}" height="{H}" fill="url(#glowC)"/>
<rect width="{W}" height="{H}" fill="url(#glowV)"/>

<g stroke="#FFFFFF" stroke-opacity="0.035" stroke-width="1">{grid_v}{grid_h}</g>
<g stroke="#FFFFFF" stroke-opacity="0.06" stroke-width="1">
  <line x1="0" y1="200" x2="{W}" y2="200" stroke-dasharray="2 6"/>
  <line x1="640" y1="0" x2="640" y2="{H}" stroke-dasharray="2 6"/>
</g>

<!-- steered-layer window -->
<rect x="{x_lo}" y="52" width="{x_hi - x_lo}" height="{BASE_Y - 40}" fill="url(#band)"/>
<g stroke="{CYAN}" stroke-opacity="0.55" stroke-width="1" stroke-dasharray="3 4">
  <line x1="{x_lo}" y1="52" x2="{x_lo}" y2="{BASE_Y + 4}"/>
  <line x1="{x_hi}" y1="52" x2="{x_hi}" y2="{BASE_Y + 4}"/>
</g>
<g font-family="{MONO}" font-size="10" fill="{CYAN}" letter-spacing="1.5">
  <text x="{x_lo}" y="44">L9</text>
  <text x="{x_hi}" y="44" text-anchor="end">L15</text>
  <text x="{(x_lo + x_hi) / 2}" y="44" text-anchor="middle" fill="#8A8A94">STEERED WINDOW</text>
</g>
<line x1="{x_c}" y1="62" x2="{x_c}" y2="{BASE_Y + 4}" stroke="{AMBER}" stroke-opacity="0.35" stroke-width="1"/>

<!-- layer activation bars -->
<g>
{bars()}
</g>
<line x1="{BAR_X0 - 12}" y1="{BASE_Y + 3}" x2="{bars_right + 12}" y2="{BASE_Y + 3}" stroke="#FFFFFF" stroke-opacity="0.25"/>
<text x="{BAR_X0 - 12}" y="{BASE_Y + 40}" font-family="{MONO}" font-size="10" fill="#6B6B73" letter-spacing="1.5">RESIDUAL STREAM · DECODER LAYER →</text>
<text x="{bars_right + 12}" y="{BASE_Y + 40}" text-anchor="end" font-family="{MONO}" font-size="10" fill="{AMBER}" letter-spacing="1.5">Δℓ = wℓ · Σ αc · vc,ℓ</text>

<!-- scan line -->
<rect x="{x_lo}" y="60" width="{x_hi - x_lo}" height="1.5" fill="{CYAN}" opacity="0.8">
  <animate attributeName="y" values="60;{BASE_Y - 6};60" dur="6s" repeatCount="indefinite"/>
  <animate attributeName="opacity" values="0;0.8;0" dur="6s" repeatCount="indefinite"/>
</rect>

<!-- target reticle -->
<g transform="translate({x_c} 82)" fill="none" stroke="{AMBER}" stroke-width="1.2">
  <circle r="10" opacity="0.9"/>
  <circle r="2.5" fill="{AMBER}" stroke="none"/>
  <line x1="-18" y1="0" x2="-13" y2="0"/><line x1="13" y1="0" x2="18" y2="0"/>
  <line x1="0" y1="-18" x2="0" y2="-13"/><line x1="0" y1="13" x2="0" y2="18"/>
</g>

<!-- corner brackets -->
<g stroke="{AMBER}" stroke-width="1.5" fill="none" opacity="0.8">
  <path d="M24 56 V24 H56"/><path d="M{W - 56} 24 H{W - 24} V56"/>
  <path d="M24 {H - 56} V{H - 24} H56"/><path d="M{W - 56} {H - 24} H{W - 24} V{H - 56}"/>
</g>

<!-- left column: copy -->
<g font-family="{MONO}">
  <text x="64" y="104" font-size="12" letter-spacing="3.5" fill="{AMBER}">// REPRESENTATION ENGINEERING</text>
  <text x="62" y="180" font-size="62" font-weight="700" letter-spacing="-1.5" fill="url(#title)">Activation</text>
  <text x="62" y="248" font-size="62" font-weight="700" letter-spacing="-1.5" fill="#F2F2F5">Steering<tspan fill="{CYAN}">_</tspan></text>
  <rect x="64" y="268" width="420" height="2" fill="url(#rule)"/>
  <text x="64" y="302" font-size="15.5" fill="#C9C9D1">Real-time representation engineering for LLMs.</text>
  <text x="64" y="326" font-size="12.5" fill="#6B6B73">Drag a pad. Bend the residual stream. Watch the tokens change mid-sentence.</text>
</g>

<!-- concept chips -->
<g font-family="{MONO}" font-size="11" letter-spacing="1.2">
  <g transform="translate(64 356)">
    <rect width="92" height="26" rx="3" fill="{RED}" fill-opacity="0.12" stroke="{RED}" stroke-opacity="0.7"/>
    <circle cx="14" cy="13" r="3" fill="{RED}"/><text x="26" y="17" fill="#F2B8B0">tension</text>
  </g>
  <g transform="translate(166 356)">
    <rect width="98" height="26" rx="3" fill="{AMBER}" fill-opacity="0.12" stroke="{AMBER}" stroke-opacity="0.7"/>
    <circle cx="14" cy="13" r="3" fill="{AMBER}"/><text x="26" y="17" fill="#F7E2A6">surprise</text>
  </g>
  <g transform="translate(274 356)">
    <rect width="84" height="26" rx="3" fill="{CYAN}" fill-opacity="0.12" stroke="{CYAN}" stroke-opacity="0.7"/>
    <circle cx="14" cy="13" r="3" fill="{CYAN}"/><text x="26" y="17" fill="#B4E6F7">action</text>
  </g>
  <g transform="translate(368 356)">
    <rect width="98" height="26" rx="3" fill="{VIOLET}" fill-opacity="0.12" stroke="{VIOLET}" stroke-opacity="0.7"/>
    <circle cx="14" cy="13" r="3" fill="{VIOLET}"/><text x="26" y="17" fill="#D4C7FB">mystery</text>
  </g>
</g>

<text x="{W - 64}" y="{H - 30}" text-anchor="end" font-family="{MONO}" font-size="10.5" letter-spacing="2" fill="#4A4A52">CAA · FORWARD HOOKS · SSE · GEMMA</text>
</svg>
"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(svg, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
