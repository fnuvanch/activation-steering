"use client";

import type { ReactNode } from "react";

interface ReticleFrameProps {
  children: ReactNode;
  className?: string;
  label?: string;
}

/** Thin 1px bordered frame with SVG corner reticles (demo HUD look). */
export function ReticleFrame({ children, className = "", label }: ReticleFrameProps) {
  return (
    <div className={`relative border border-hud-border bg-hud-bg ${className}`}>
      <svg
        className="pointer-events-none absolute inset-0 h-full w-full"
        aria-hidden
      >
        <Corner x={0} y={0} dx={1} dy={1} />
        <Corner x="100%" y={0} dx={-1} dy={1} />
        <Corner x={0} y="100%" dx={1} dy={-1} />
        <Corner x="100%" y="100%" dx={-1} dy={-1} />
      </svg>
      {label ? (
        <div className="absolute -top-2 left-3 bg-hud-bg px-1 text-[10px] uppercase tracking-[0.2em] text-hud-muted">
          {label}
        </div>
      ) : null}
      <div className="relative z-10 h-full w-full">{children}</div>
    </div>
  );
}

function Corner({
  x,
  y,
  dx,
  dy,
}: {
  x: number | string;
  y: number | string;
  dx: number;
  dy: number;
}) {
  const len = 10;
  const ox = typeof x === "number" ? x : x;
  const oy = typeof y === "number" ? y : y;
  return (
    <g transform={`translate(${ox}, ${oy})`}>
      <path
        d={`M ${dx * 2} ${dy * (len + 2)} L ${dx * 2} ${dy * 2} L ${dx * (len + 2)} ${dy * 2}`}
        fill="none"
        stroke="#444"
        strokeWidth={1}
      />
    </g>
  );
}
