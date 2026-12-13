"use client";

import type { LayerReadouts as LayerReadoutsMap } from "@/lib/types";

interface LayerReadoutsProps {
  readouts: LayerReadoutsMap;
  /** Inclusive display range, defaults to L08–L16 */
  from?: number;
  to?: number;
}

function barWidth(value: number): number {
  const clamped = Math.max(-1, Math.min(1, value / 8));
  return Math.abs(clamped) * 100;
}

export function LayerReadouts({ readouts, from = 8, to = 16 }: LayerReadoutsProps) {
  const layers = [];
  for (let i = from; i <= to; i += 1) {
    const key = `L${String(i).padStart(2, "0")}`;
    layers.push({ key, value: readouts[key] ?? 0 });
  }

  return (
    <aside className="flex h-full w-[112px] shrink-0 flex-col gap-1 border-r border-hud-border px-2 py-3">
      <div className="mb-2 text-[10px] uppercase tracking-[0.18em] text-hud-muted">
        Layers
      </div>
      <ul className="flex flex-1 flex-col justify-between gap-1">
        {layers.map(({ key, value }) => {
          const positive = value >= 0;
          return (
            <li key={key} className="flex flex-col gap-0.5">
              <div className="flex items-baseline justify-between font-mono text-[10px]">
                <span className="text-hud-muted">{key}</span>
                <span className={positive ? "text-hud-action" : "text-hud-tension"}>
                  {value >= 0 ? "+" : ""}
                  {value.toFixed(2)}
                </span>
              </div>
              <div className="relative h-[3px] w-full bg-[#141418]">
                <div
                  className="absolute top-0 h-full"
                  style={{
                    left: positive ? "50%" : `${50 - barWidth(value) / 2}%`,
                    width: `${barWidth(value) / 2}%`,
                    background: positive ? "#4CC9F0" : "#E85D4C",
                    opacity: 0.85,
                  }}
                />
                <div className="absolute left-1/2 top-0 h-full w-px bg-[#333]" />
              </div>
            </li>
          );
        })}
      </ul>
    </aside>
  );
}
