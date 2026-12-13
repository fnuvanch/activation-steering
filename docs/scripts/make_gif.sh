#!/usr/bin/env bash
# Convert the Playwright webm from capture.mjs into docs/assets/demo.gif (palette-optimised).
# usage: docs/scripts/make_gif.sh [input.webm] [start_s] [duration_s]
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/../assets/demo.gif"
RAW_DIR="${RAW_DIR:-/tmp/steering-raw}"
IN="${1:-$(ls -t "$RAW_DIR"/*.webm | head -n1)}"
START="${2:-0}"
DUR="${3:-13}"
FPS="${FPS:-12}"
WIDTH="${WIDTH:-1000}"
PALETTE="$(mktemp --suffix=.png)"

FILTERS="fps=${FPS},scale=${WIDTH}:-1:flags=lanczos"
ffmpeg -y -v error -ss "$START" -t "$DUR" -i "$IN" -vf "${FILTERS},palettegen=max_colors=96:stats_mode=diff" "$PALETTE"
ffmpeg -y -v error -ss "$START" -t "$DUR" -i "$IN" -i "$PALETTE" \
  -lavfi "${FILTERS}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle" -loop 0 "$OUT"
rm -f "$PALETTE"
ls -l "$OUT"
