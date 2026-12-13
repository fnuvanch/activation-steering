"use client";

import type { CSSProperties } from "react";
import { CONCEPT_COLORS, clampAlpha, type Alphas, type Concept } from "@/lib/types";

interface ConceptSlidersProps {
  alphas: Alphas;
  maxAlpha: number;
  onChange: (next: Alphas) => void;
  setDragging: (v: boolean) => void;
}

const SLIDERS: Concept[] = ["action", "mystery"];

export function ConceptSliders({
  alphas,
  maxAlpha,
  onChange,
  setDragging,
}: ConceptSlidersProps) {
  return (
    <div className="flex flex-col gap-4">
      <div className="text-[10px] uppercase tracking-[0.18em] text-hud-muted">
        Axis sliders
      </div>
      {SLIDERS.map((concept) => (
        <label key={concept} className="flex flex-col gap-1">
          <div className="flex items-baseline justify-between font-mono text-[11px]">
            <span style={{ color: CONCEPT_COLORS[concept] }}>{concept}</span>
            <span className="text-hud-text">{alphas[concept].toFixed(2)}</span>
          </div>
          <input
            type="range"
            min={-maxAlpha}
            max={maxAlpha}
            step={0.05}
            value={alphas[concept]}
            onPointerDown={() => setDragging(true)}
            onPointerUp={() => setDragging(false)}
            onPointerCancel={() => setDragging(false)}
            onChange={(e) => {
              const value = clampAlpha(Number(e.target.value), maxAlpha);
              onChange({ ...alphas, [concept]: value });
            }}
            className="slider"
            style={
              {
                "--accent": CONCEPT_COLORS[concept],
              } as CSSProperties
            }
            aria-label={`${concept} steering strength`}
          />
        </label>
      ))}
    </div>
  );
}
