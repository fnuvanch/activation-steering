"use client";

import type { LayerReadouts as LayerReadoutsMap } from "@/lib/types";

interface LayerReadoutsProps {
  readouts: LayerReadoutsMap;
  /** Layer indices to display (from the backend status); falls back to 8–16. */
  layers?: number[];
  /** Show shimmer placeholders until the first status arrives. */
  loading?: boolean;
}

const FALLBACK_LAYERS = [8, 9, 10, 11, 12, 13, 14, 15, 16];

function barWidth(value: number): number {
  const clamped = Math.max(-1, Math.min(1, value / 8));
  return Math.abs(clamped) * 100;
}

export function LayerReadouts({ readouts, layers, loading = false }: LayerReadoutsProps) {
  const indices = layers && layers.length > 0 ? layers : FALLBACK_LAYERS;
  const rows = indices.map((i) => {
    const key = `L${String(i).padStart(2, "0")}`;
    return { key, value: readouts[key] ?? 0 };
  });

  return (
    <aside className="layer-panel flex min-h-0 w-[112px] shrink-0 flex-col gap-1 overflow-y-auto border-r border-hud-border px-2 py-3">
      <div className="mb-2 text-[10px] uppercase tracking-[0.18em] text-hud-muted">Layers</div>
      <ul className="flex flex-1 flex-col justify-between gap-2">
        {rows.map(({ key, value }) => {
          const positive = value >= 0;
          return (
            <li key={key} className="flex shrink-0 flex-col gap-0.5" data-testid={`readout-${key}`}>
              <div className="flex items-baseline justify-between font-mono text-[10px]">
                <span className="text-hud-muted">{key}</span>
                {loading ? (
                  <span className="skeleton h-3 w-9" />
                ) : (
                  <span className={positive ? "text-hud-action" : "text-hud-tension"}>
                    {value >= 0 ? "+" : ""}
                    {value.toFixed(2)}
                  </span>
                )}
              </div>
              <div className="relative h-[3px] w-full bg-[#141418]">
                {loading ? null : (
                  <div
                    className="absolute top-0 h-full transition-[left,width] duration-100"
                    style={{
                      left: positive ? "50%" : `${50 - barWidth(value) / 2}%`,
                      width: `${barWidth(value) / 2}%`,
                      background: positive ? "#4CC9F0" : "#E85D4C",
                      opacity: 0.85,
                    }}
                  />
                )}
                <div className="absolute left-1/2 top-0 h-full w-px bg-[#333]" />
              </div>
            </li>
          );
        })}
      </ul>
    </aside>
  );
}
