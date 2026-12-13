"use client";

import { useCallback, useEffect, useMemo, useState } from "react";
import { postReset } from "@/lib/api";
import { ZERO_ALPHAS, type Alphas, type LayerReadouts, type StatusResponse } from "@/lib/types";
import { useBackendStatus } from "@/hooks/useBackendStatus";
import { useGeneration } from "@/hooks/useGeneration";
import { useThrottledSteer } from "@/hooks/useThrottledSteer";
import { Banner } from "./Banner";
import { ConceptSliders } from "./ConceptSliders";
import { ControlBar } from "./ControlBar";
import { LayerReadouts as LayerPanel } from "./LayerReadouts";
import { ReticleFrame } from "./ReticleFrame";
import { SteeringPad } from "./SteeringPad";
import { TokenStream } from "./TokenStream";

const DEFAULT_PROMPT =
  "Write a short scene that begins in an ordinary kitchen and slowly turns uncanny.";

export function SteeringHud() {
  const [prompt, setPrompt] = useState(DEFAULT_PROMPT);
  const [alphas, setAlphas] = useState<Alphas>({ ...ZERO_ALPHAS });
  const [readouts, setReadouts] = useState<LayerReadouts>({});
  const [dragging, setDragging] = useState(false);
  const [maxAlpha, setMaxAlpha] = useState(12);
  const [actionError, setActionError] = useState<string | null>(null);
  const [dismissed, setDismissed] = useState<Set<string>>(new Set());

  const adoptServerState = useCallback((s: StatusResponse) => {
    setMaxAlpha(s.max_alpha);
    setAlphas({ ...ZERO_ALPHAS, ...s.alphas });
    setReadouts(s.layer_readouts ?? {});
  }, []);

  const { status, connection, reconnects, hydrated, refresh } = useBackendStatus(adoptServerState);
  const gen = useGeneration({ onReadouts: setReadouts });

  const onSteerAck = useCallback((_a: Alphas, r: LayerReadouts) => setReadouts(r), []);
  useThrottledSteer(alphas, hydrated && connection === "online", onSteerAck, reconnects);

  const generate = useCallback(() => {
    if (gen.streaming || connection !== "online" || prompt.trim().length === 0) return;
    setActionError(null);
    void gen.start(prompt.trim(), alphas).finally(() => void refresh());
  }, [gen, connection, prompt, alphas, refresh]);

  const stop = useCallback(() => void gen.stop(), [gen]);

  // Global shortcuts: Esc stops, Ctrl/Cmd+Enter generates from anywhere.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && gen.streaming) {
        e.preventDefault();
        stop();
      } else if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
        e.preventDefault();
        generate();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [gen.streaming, stop, generate]);

  const handleReset = async () => {
    try {
      const res = await postReset();
      setAlphas({ ...ZERO_ALPHAS, ...res.alphas });
      setReadouts(res.layer_readouts);
      setActionError(null);
    } catch (err) {
      setActionError(err instanceof Error ? err.message : String(err));
    }
  };

  const warnings = useMemo(
    () => (status?.warnings ?? []).filter((w) => !dismissed.has(w.code)),
    [status, dismissed],
  );
  const error = gen.error ?? actionError;

  return (
    <div className="flex h-screen min-h-[640px] flex-col bg-hud-bg text-hud-text">
      <ControlBar
        prompt={prompt}
        onPromptChange={setPrompt}
        streaming={gen.streaming}
        onGenerate={generate}
        onStop={stop}
        onReset={() => void handleReset()}
        connection={connection}
        status={status}
      />

      {connection === "offline" ? (
        <Banner
          level="error"
          action={
            <button
              type="button"
              onClick={() => void refresh()}
              className="border border-current px-2 uppercase tracking-wider hover:text-hud-text"
            >
              Retry now
            </button>
          }
        >
          {hydrated
            ? "Lost connection to the backend — retrying automatically. Your sliders will re-sync on reconnect."
            : "Cannot reach the backend on port 8000. Start it with `make backend` (or `make mock` for the demo) — retrying automatically."}
        </Banner>
      ) : null}

      {error ? (
        <Banner
          level="error"
          onDismiss={() => {
            gen.clearError();
            setActionError(null);
          }}
        >
          {error}
        </Banner>
      ) : null}

      {warnings.map((w) => (
        <Banner
          key={w.code}
          level={w.level}
          onDismiss={() => setDismissed((prev) => new Set(prev).add(w.code))}
        >
          {w.message}
        </Banner>
      ))}

      <div className="flex min-h-0 flex-1">
        <LayerPanel readouts={readouts} layers={status?.layers} loading={!hydrated} />

        <main className="flex min-w-0 flex-1 flex-col">
          <ReticleFrame className="m-3 min-h-0 flex-1" label="output">
            <TokenStream
              tokens={gen.tokens}
              phase={gen.phase}
              notice={gen.notice}
              tokensPerSecond={gen.tokensPerSecond}
            />
          </ReticleFrame>

          <div className="grid grid-cols-1 gap-4 border-t border-hud-border p-4 md:grid-cols-[auto_1fr]">
            <ReticleFrame className="w-fit p-3" label="xy">
              <SteeringPad
                alphas={alphas}
                maxAlpha={maxAlpha}
                onChange={setAlphas}
                dragging={dragging}
                setDragging={setDragging}
              />
            </ReticleFrame>
            <ReticleFrame className="p-4" label="channels">
              <div className="flex h-full flex-col justify-between gap-4">
                <ConceptSliders
                  alphas={alphas}
                  maxAlpha={maxAlpha}
                  onChange={setAlphas}
                  setDragging={setDragging}
                />
                <div className="grid grid-cols-2 gap-2 font-mono text-[11px] text-hud-muted md:grid-cols-4">
                  {(Object.keys(alphas) as (keyof Alphas)[]).map((k) => (
                    <div key={k} className="border border-hud-border px-2 py-1">
                      <div className="text-[9px] uppercase tracking-wider">{k}</div>
                      <div className="text-hud-text">{alphas[k].toFixed(2)}</div>
                    </div>
                  ))}
                </div>
              </div>
            </ReticleFrame>
          </div>
        </main>
      </div>
    </div>
  );
}
