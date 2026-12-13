"use client";

import { useEffect, useRef, useState } from "react";
import type { Phase } from "@/hooks/useGeneration";
import { CONCEPT_COLORS, type TokenRecord } from "@/lib/types";

interface TokenStreamProps {
  tokens: TokenRecord[];
  phase: Phase;
  notice: string | null;
  tokensPerSecond: number | null;
}

export function TokenStream({ tokens, phase, notice, tokensPerSecond }: TokenStreamProps) {
  const streaming = phase !== "idle";
  const scroller = useRef<HTMLDivElement | null>(null);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    const el = scroller.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [tokens.length]);

  useEffect(() => {
    if (!copied) return;
    const t = setTimeout(() => setCopied(false), 1600);
    return () => clearTimeout(t);
  }, [copied]);

  const copyStory = async () => {
    const text = tokens.map((t) => t.text).join("");
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
    }
    setCopied(true);
  };

  return (
    <div className="relative flex h-full min-h-0 flex-1 flex-col">
      <div className="flex items-center justify-between gap-3 border-b border-hud-border px-4 py-2">
        <span className="text-[10px] uppercase tracking-[0.18em] text-hud-muted">
          Token stream
        </span>
        <div className="flex items-center gap-3 font-mono text-[10px] text-hud-muted">
          {notice && !streaming ? <span className="text-hud-surprise">{notice}</span> : null}
          <span data-testid="token-count">
            {streaming ? (
              <span className="text-hud-tension">● LIVE</span>
            ) : (
              "IDLE"
            )}{" "}
            · {tokens.length} tok
            {tokensPerSecond !== null ? ` · ${tokensPerSecond.toFixed(1)} tok/s` : ""}
          </span>
          <button
            type="button"
            onClick={() => void copyStory()}
            disabled={tokens.length === 0}
            className="border border-hud-border px-2 py-1 uppercase tracking-wider text-hud-text enabled:hover:border-[#555] disabled:cursor-not-allowed disabled:opacity-40"
            title="Copy the generated text to the clipboard"
          >
            {copied ? "Copied ✓" : "Copy story"}
          </button>
        </div>
      </div>
      <div ref={scroller} className="flex-1 overflow-y-auto px-4 py-4">
        {tokens.length === 0 ? (
          phase === "idle" ? (
            <p className="font-mono text-sm text-hud-muted">
              Press <kbd className="border border-hud-border px-1">Enter</kbd> to generate, then
              drag the pad and sliders while tokens stream.
            </p>
          ) : (
            <StreamSkeleton label={notice ?? "Waiting for first token…"} />
          )
        ) : (
          <div className="flex flex-wrap content-start gap-1.5" aria-live="off">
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

function StreamSkeleton({ label }: { label: string }) {
  const widths = ["w-14", "w-20", "w-10", "w-16", "w-24", "w-12", "w-20", "w-14", "w-9", "w-16"];
  return (
    <div data-testid="stream-skeleton">
      <div className="mb-3 font-mono text-[11px] text-hud-muted">{label}</div>
      <div className="flex flex-wrap gap-1.5">
        {widths.map((w, i) => (
          <span
            key={i}
            className={`skeleton h-[26px] ${w}`}
            style={{ animationDelay: `${i * 90}ms` }}
          />
        ))}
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
  const label = token.text.trim().length === 0 ? "␠" : token.text.trim();

  return (
    <span
      className="group relative inline-flex cursor-default items-center rounded-sm px-1.5 py-0.5 font-mono text-[13px] leading-5 text-hud-text transition-colors"
      style={{
        backgroundColor: hexAlpha(color, alpha * 0.35),
        boxShadow: `inset 0 0 0 1px ${hexAlpha(color, 0.55)}`,
      }}
      title={tip}
    >
      {label}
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
