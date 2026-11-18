"use client";

import { useCallback, useRef, type PointerEvent } from "react";
import { clampAlpha, type Alphas } from "@/lib/types";

interface SteeringPadProps {
  alphas: Alphas;
  maxAlpha: number;
  onChange: (next: Alphas) => void;
  dragging: boolean;
  setDragging: (v: boolean) => void;
}

const PAD = 220;

/**
 * 2D SVG pad: X = tension, Y = surprise (screen Y inverted so up = +surprise).
 */
export function SteeringPad({
  alphas,
  maxAlpha,
  onChange,
  dragging,
  setDragging,
}: SteeringPadProps) {
  const svgRef = useRef<SVGSVGElement | null>(null);

  const project = useCallback(
    (clientX: number, clientY: number) => {
      const el = svgRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const x = (clientX - rect.left) / rect.width;
      const y = (clientY - rect.top) / rect.height;
      const tension = clampAlpha((x * 2 - 1) * maxAlpha, maxAlpha);
      const surprise = clampAlpha((1 - y * 2) * maxAlpha, maxAlpha);
      onChange({ ...alphas, tension, surprise });
    },
    [alphas, maxAlpha, onChange],
  );

  const onPointerDown = (e: PointerEvent<SVGSVGElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    setDragging(true);
    project(e.clientX, e.clientY);
  };

  const onPointerMove = (e: PointerEvent<SVGSVGElement>) => {
    if (!dragging && !(e.buttons & 1)) return;
    project(e.clientX, e.clientY);
  };

  const onPointerUp = (e: PointerEvent<SVGSVGElement>) => {
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    setDragging(false);
  };

  const cx = ((alphas.tension / maxAlpha + 1) / 2) * PAD;
  const cy = ((1 - alphas.surprise / maxAlpha) / 2) * PAD;

  return (
    <div className="flex flex-col gap-2">
      <div className="flex items-baseline justify-between">
        <span className="text-[10px] uppercase tracking-[0.18em] text-hud-muted">
          Spatial pad
        </span>
        <span className="font-mono text-[10px] text-hud-muted">
          X tension · Y surprise
        </span>
      </div>
      <svg
        ref={svgRef}
        width={PAD}
        height={PAD}
        viewBox={`0 0 ${PAD} ${PAD}`}
        className="touch-none select-none border border-hud-border bg-[#0B0B0E]"
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
        role="application"
        aria-label="Steering pad tension versus surprise"
      >
        {/* Grid */}
        {[0.25, 0.5, 0.75].map((t) => (
          <g key={t}>
            <line
              x1={t * PAD}
              y1={0}
              x2={t * PAD}
              y2={PAD}
              stroke="#1A1A1F"
              strokeWidth={1}
            />
            <line
              x1={0}
              y1={t * PAD}
              x2={PAD}
              y2={t * PAD}
              stroke="#1A1A1F"
              strokeWidth={1}
            />
          </g>
        ))}
        <line x1={PAD / 2} y1={0} x2={PAD / 2} y2={PAD} stroke="#2A2A30" strokeWidth={1} />
        <line x1={0} y1={PAD / 2} x2={PAD} y2={PAD / 2} stroke="#2A2A30" strokeWidth={1} />

        {/* Axis labels */}
        <text x={PAD - 6} y={PAD / 2 - 4} textAnchor="end" fill="#6B6B73" fontSize={9} fontFamily="monospace">
          +T
        </text>
        <text x={6} y={PAD / 2 - 4} textAnchor="start" fill="#6B6B73" fontSize={9} fontFamily="monospace">
          −T
        </text>
        <text x={PAD / 2 + 4} y={12} textAnchor="start" fill="#6B6B73" fontSize={9} fontFamily="monospace">
          +S
        </text>
        <text x={PAD / 2 + 4} y={PAD - 6} textAnchor="start" fill="#6B6B73" fontSize={9} fontFamily="monospace">
          −S
        </text>

        {/* Crosshair reticle at cursor */}
        <g>
          <circle cx={cx} cy={cy} r={8} fill="none" stroke="#E85D4C" strokeWidth={1} opacity={0.9} />
          <circle cx={cx} cy={cy} r={2} fill="#F0C14A" />
          <line x1={cx - 14} y1={cy} x2={cx - 9} y2={cy} stroke="#E8E8EC" strokeWidth={1} />
          <line x1={cx + 9} y1={cy} x2={cx + 14} y2={cy} stroke="#E8E8EC" strokeWidth={1} />
          <line x1={cx} y1={cy - 14} x2={cx} y2={cy - 9} stroke="#E8E8EC" strokeWidth={1} />
          <line x1={cx} y1={cy + 9} x2={cx} y2={cy + 14} stroke="#E8E8EC" strokeWidth={1} />
        </g>
      </svg>
      <div className="grid grid-cols-2 gap-2 font-mono text-[11px] text-hud-text">
        <span>
          tension <span className="text-hud-tension">{alphas.tension.toFixed(2)}</span>
        </span>
        <span>
          surprise <span className="text-hud-surprise">{alphas.surprise.toFixed(2)}</span>
        </span>
      </div>
    </div>
  );
}
