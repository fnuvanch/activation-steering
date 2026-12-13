"use client";

import type { ReactNode } from "react";

type Level = "info" | "warning" | "error";

const STYLE: Record<Level, string> = {
  info: "bg-[#0D0E12] text-hud-muted",
  warning: "bg-[#14110A] text-hud-surprise",
  error: "bg-[#140E0E] text-hud-tension",
};

const ICON: Record<Level, string> = { info: "i", warning: "!", error: "×" };

interface BannerProps {
  level: Level;
  children: ReactNode;
  onDismiss?: () => void;
  action?: ReactNode;
}

export function Banner({ level, children, onDismiss, action }: BannerProps) {
  return (
    <div
      role={level === "error" ? "alert" : "status"}
      className={`flex items-start gap-3 border-b border-hud-border px-4 py-2 font-mono text-[11px] ${STYLE[level]}`}
    >
      <span className="mt-px inline-flex h-4 w-4 shrink-0 items-center justify-center border border-current text-[10px] leading-none">
        {ICON[level]}
      </span>
      <div className="min-w-0 flex-1 break-words">{children}</div>
      {action}
      {onDismiss ? (
        <button
          type="button"
          onClick={onDismiss}
          aria-label="Dismiss"
          className="text-hud-muted hover:text-hud-text"
        >
          ✕
        </button>
      ) : null}
    </div>
  );
}
