"use client";

import type { Connection } from "@/hooks/useBackendStatus";
import type { StatusResponse } from "@/lib/types";

interface StatusBadgeProps {
  connection: Connection;
  status: StatusResponse | null;
}

type Tone = "ok" | "demo" | "warn" | "bad" | "idle";

const TONE: Record<Tone, { dot: string; text: string }> = {
  ok: { dot: "#5FD38D", text: "text-[#5FD38D]" },
  demo: { dot: "#F0C14A", text: "text-hud-surprise" },
  warn: { dot: "#F0C14A", text: "text-hud-surprise" },
  bad: { dot: "#E85D4C", text: "text-hud-tension" },
  idle: { dot: "#6B6B73", text: "text-hud-muted" },
};

function describe(connection: Connection, status: StatusResponse | null) {
  if (connection === "connecting") {
    return { tone: "idle" as Tone, label: "connecting", pulse: true };
  }
  if (connection === "offline") {
    return { tone: "bad" as Tone, label: "backend offline", pulse: true };
  }
  if (status?.mock) return { tone: "demo" as Tone, label: "demo mode", pulse: false };
  if (status?.loading) return { tone: "warn" as Tone, label: "loading model", pulse: true };
  if (status?.ready) return { tone: "ok" as Tone, label: "model ready", pulse: false };
  if (status?.load_error) return { tone: "bad" as Tone, label: "model error", pulse: false };
  return { tone: "warn" as Tone, label: "model idle", pulse: false };
}

export function StatusBadge({ connection, status }: StatusBadgeProps) {
  const { tone, label, pulse } = describe(connection, status);
  const colors = TONE[tone];
  const model = status ? (status.model_id.split("/").pop() ?? status.model_id) : null;

  return (
    <div
      className="flex items-center gap-2 border border-hud-border bg-[#0B0B0E] px-2.5 py-1.5 font-mono text-[10px]"
      role="status"
      aria-live="polite"
      data-testid="status-badge"
    >
      <span
        className={`inline-block h-1.5 w-1.5 rounded-full ${pulse ? "animate-pulse" : ""}`}
        style={{ backgroundColor: colors.dot, boxShadow: `0 0 6px ${colors.dot}` }}
      />
      <span className={`uppercase tracking-wider ${colors.text}`}>{label}</span>
      {model && connection === "online" ? (
        <span className="hidden text-hud-muted md:inline">
          · {model} · {status?.device}
        </span>
      ) : null}
    </div>
  );
}
