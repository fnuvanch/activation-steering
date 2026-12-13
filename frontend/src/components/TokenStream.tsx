"use client";

import { CONCEPT_COLORS, type TokenRecord } from "@/lib/types";

interface TokenStreamProps {
  tokens: TokenRecord[];
  streaming: boolean;
}

export function TokenStream({ tokens, streaming }: TokenStreamProps) {
  return (
    <div className="relative flex h-full min-h-0 flex-1 flex-col">
      <div className="flex items-center justify-between border-b border-hud-border px-4 py-2">
        <span className="text-[10px] uppercase tracking-[0.18em] text-hud-muted">
          Token stream
        </span>
        <span className="font-mono text-[10px] text-hud-muted">
          {streaming ? "● LIVE" : "IDLE"} · {tokens.length} tok
        </span>
      </div>
      <div className="flex-1 overflow-y-auto px-4 py-4">
        {tokens.length === 0 ? (
          <p className="font-mono text-sm text-hud-muted">
            Waiting for generation… Steer vectors while tokens stream.
          </p>
        ) : (
          <div className="flex flex-wrap gap-1.5 content-start">
            {tokens.map((tok) => (
              <TokenPill key={tok.id} token={tok} />
            ))}
            {streaming ? <span className="caret-blink font-mono text-hud-text">▍</span> : null}
          </div>
        )}
      </div>
    </div>
  );
}

function TokenPill({ token }: { token: TokenRecord }) {
  const color = token.dominant ? CONCEPT_COLORS[token.dominant] : "#3A3A42";
  const alpha = Math.min(1, 0.15 + token.intensity * 0.85);
  const tip = Object.entries(token.alphas)
    .map(([k, v]) => `${k}: ${Number(v).toFixed(2)}`)
    .join(" · ");

  return (
    <span
      className="group relative inline-flex cursor-default items-center rounded-sm px-1.5 py-0.5 font-mono text-[13px] leading-5 text-hud-text transition-colors"
      style={{
        backgroundColor: hexAlpha(color, alpha * 0.35),
        boxShadow: `inset 0 0 0 1px ${hexAlpha(color, 0.55)}`,
      }}
      title={tip}
    >
      {token.text === " " ? "␠" : token.text}
      <span className="pointer-events-none absolute bottom-full left-1/2 z-20 mb-2 hidden w-max -translate-x-1/2 border border-hud-border bg-[#0E0E12] px-2 py-1 font-mono text-[10px] text-hud-text group-hover:block">
        {tip}
      </span>
    </span>
  );
}

function hexAlpha(hex: string, a: number): string {
  const n = Math.round(Math.max(0, Math.min(1, a)) * 255)
    .toString(16)
    .padStart(2, "0");
  return `${hex}${n}`;
}
