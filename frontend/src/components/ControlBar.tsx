"use client";

interface ControlBarProps {
  prompt: string;
  onPromptChange: (v: string) => void;
  streaming: boolean;
  onGenerate: () => void;
  onStop: () => void;
  onReset: () => void;
  statusLabel: string;
}

export function ControlBar({
  prompt,
  onPromptChange,
  streaming,
  onGenerate,
  onStop,
  onReset,
  statusLabel,
}: ControlBarProps) {
  return (
    <header className="flex flex-wrap items-center gap-3 border-b border-hud-border px-4 py-3">
      <div className="mr-2 flex items-center gap-2">
        <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden>
          <rect x="1" y="1" width="16" height="16" fill="none" stroke="#444" strokeWidth="1" />
          <circle cx="9" cy="9" r="3" fill="none" stroke="#E85D4C" strokeWidth="1" />
          <line x1="9" y1="2" x2="9" y2="5" stroke="#E8E8EC" strokeWidth="1" />
          <line x1="9" y1="13" x2="9" y2="16" stroke="#E8E8EC" strokeWidth="1" />
        </svg>
        <span className="font-mono text-[11px] uppercase tracking-[0.22em] text-hud-text">
          Activation Steer
        </span>
      </div>

      <input
        type="text"
        value={prompt}
        onChange={(e) => onPromptChange(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !streaming) onGenerate();
        }}
        placeholder="Prompt…"
        className="min-w-[220px] flex-1 border border-hud-border bg-[#0B0B0E] px-3 py-2 font-mono text-sm text-hud-text outline-none placeholder:text-hud-muted focus:border-[#444]"
        disabled={streaming}
        aria-label="Generation prompt"
      />

      <div className="flex items-center gap-2">
        <button
          type="button"
          onClick={onGenerate}
          disabled={streaming || prompt.trim().length === 0}
          className="border border-hud-border bg-[#121218] px-3 py-2 font-mono text-[11px] uppercase tracking-wider text-hud-text enabled:hover:border-[#555] disabled:opacity-40"
        >
          Generate / Stream
        </button>
        <button
          type="button"
          onClick={onStop}
          disabled={!streaming}
          className="border border-hud-border bg-[#121218] px-3 py-2 font-mono text-[11px] uppercase tracking-wider text-hud-tension enabled:hover:border-hud-tension disabled:opacity-40"
        >
          Stop
        </button>
        <button
          type="button"
          onClick={onReset}
          disabled={streaming}
          className="border border-hud-border bg-[#121218] px-3 py-2 font-mono text-[11px] uppercase tracking-wider text-hud-muted enabled:hover:border-[#555] disabled:opacity-40"
        >
          Reset Vectors
        </button>
      </div>

      <div className="ml-auto font-mono text-[10px] text-hud-muted">{statusLabel}</div>
    </header>
  );
}
