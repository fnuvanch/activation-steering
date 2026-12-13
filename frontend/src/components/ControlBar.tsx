"use client";

import type { Connection } from "@/hooks/useBackendStatus";
import type { StatusResponse } from "@/lib/types";
import { StatusBadge } from "./StatusBadge";

interface ControlBarProps {
  prompt: string;
  onPromptChange: (v: string) => void;
  streaming: boolean;
  onGenerate: () => void;
  onStop: () => void;
  onReset: () => void;
  connection: Connection;
  status: StatusResponse | null;
}

const BUTTON =
  "border border-hud-border bg-[#121218] px-3 py-2 font-mono text-[11px] uppercase tracking-wider disabled:cursor-not-allowed disabled:opacity-40";

function Kbd({ children }: { children: string }) {
  return (
    <kbd className="ml-2 rounded-sm border border-hud-border px-1 text-[9px] normal-case text-hud-muted">
      {children}
    </kbd>
  );
}

export function ControlBar({
  prompt,
  onPromptChange,
  streaming,
  onGenerate,
  onStop,
  onReset,
  connection,
  status,
}: ControlBarProps) {
  const offline = connection !== "online";
  const canGenerate = !streaming && !offline && prompt.trim().length > 0;

  return (
    <header className="flex flex-wrap items-center gap-3 border-b border-hud-border px-4 py-3">
      <div className="mr-2 flex items-center gap-2">
        <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden>
          <rect x="1" y="1" width="16" height="16" fill="none" stroke="#444" strokeWidth="1" />
          <circle cx="9" cy="9" r="3" fill="none" stroke="#E85D4C" strokeWidth="1" />
          <line x1="9" y1="2" x2="9" y2="5" stroke="#E8E8EC" strokeWidth="1" />
          <line x1="9" y1="13" x2="9" y2="16" stroke="#E8E8EC" strokeWidth="1" />
        </svg>
        <h1 className="font-mono text-[11px] font-normal uppercase tracking-[0.22em] text-hud-text">
          Activation Steer
        </h1>
      </div>

      <input
        type="text"
        value={prompt}
        onChange={(e) => onPromptChange(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.nativeEvent.isComposing && canGenerate) {
            e.preventDefault();
            onGenerate();
          }
        }}
        placeholder="Prompt…"
        maxLength={4000}
        className="min-w-[220px] flex-1 border border-hud-border bg-[#0B0B0E] px-3 py-2 font-mono text-sm text-hud-text outline-none placeholder:text-hud-muted focus:border-[#444] disabled:opacity-60"
        disabled={streaming}
        aria-label="Generation prompt"
      />

      <div className="flex items-center gap-2">
        <button
          type="button"
          onClick={onGenerate}
          disabled={!canGenerate}
          title={offline ? "Backend is offline" : "Generate (Enter)"}
          className={`${BUTTON} text-hud-text enabled:hover:border-[#555]`}
        >
          Generate
          <Kbd>↵</Kbd>
        </button>
        <button
          type="button"
          onClick={onStop}
          disabled={!streaming}
          title="Stop generation (Esc)"
          className={`${BUTTON} text-hud-tension enabled:hover:border-hud-tension`}
        >
          Stop
          <Kbd>Esc</Kbd>
        </button>
        <button
          type="button"
          onClick={onReset}
          disabled={offline}
          title="Zero all steering vectors"
          className={`${BUTTON} text-hud-muted enabled:hover:border-[#555]`}
        >
          Reset Vectors
        </button>
      </div>

      <div className="ml-auto">
        <StatusBadge connection={connection} status={status} />
      </div>
    </header>
  );
}
