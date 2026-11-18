"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { fetchStatus, postReset, postSteer, postStop, streamUrl } from "@/lib/api";
import {
  ZERO_ALPHAS,
  dominantConcept,
  type Alphas,
  type LayerReadouts,
  type StatusResponse,
  type StreamEvent,
  type TokenRecord,
} from "@/lib/types";
import { useThrottledSteer } from "@/hooks/useThrottledSteer";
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
  const [tokens, setTokens] = useState<TokenRecord[]>([]);
  const [streaming, setStreaming] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [maxAlpha, setMaxAlpha] = useState(12);
  const [status, setStatus] = useState<StatusResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const tokenId = useRef(0);
  const abortRef = useRef<AbortController | null>(null);

  const refreshStatus = useCallback(async () => {
    try {
      const s = await fetchStatus();
      setStatus(s);
      setMaxAlpha(s.max_alpha);
      setAlphas({ ...ZERO_ALPHAS, ...s.alphas });
      setReadouts(s.layer_readouts ?? {});
      setError(s.load_error);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  useEffect(() => {
    void refreshStatus();
    const id = setInterval(() => {
      if (!streaming) void refreshStatus();
    }, 8000);
    return () => clearInterval(id);
  }, [refreshStatus, streaming]);

  const onSteerAck = useCallback((a: Alphas, r: LayerReadouts) => {
    setReadouts(r);
    // Keep local alphas as source of truth while dragging; ack only updates readouts.
    void a;
  }, []);

  useThrottledSteer(alphas, dragging || streaming, onSteerAck);

  // Also push alphas when not dragging but values changed via reset etc.
  useEffect(() => {
    if (dragging) return;
    // one-shot sync when alphas settle outside drag (handled by reset / pad release)
  }, [alphas, dragging]);

  const statusLabel = useMemo(() => {
    if (!status) return "connecting…";
    const bits = [
      status.ready ? "model ready" : "model offline",
      status.model_id.split("/").pop() ?? status.model_id,
      status.device,
      status.hf_token_present ? "HF_TOKEN ok" : "HF_TOKEN missing",
    ];
    return bits.join(" · ");
  }, [status]);

  const handleGenerate = async () => {
    if (streaming || prompt.trim().length === 0) return;
    setError(null);
    setTokens([]);
    tokenId.current = 0;
    setStreaming(true);

    // Push current alphas before stream starts
    try {
      await postSteer(alphas);
    } catch {
      /* continue; stream may still work with zeros */
    }

    const url = streamUrl(prompt.trim());
    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const res = await fetch(url, {
        signal: controller.signal,
        headers: { Accept: "text/event-stream" },
      });
      if (!res.ok || !res.body) {
        throw new Error(`stream failed: ${res.status}`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split("\n\n");
        buffer = parts.pop() ?? "";
        for (const chunk of parts) {
          const line = chunk
            .split("\n")
            .map((l) => l.trim())
            .find((l) => l.startsWith("data:"));
          if (!line) continue;
          const payload = line.slice(5).trim();
          if (!payload) continue;
          let evt: StreamEvent;
          try {
            evt = JSON.parse(payload) as StreamEvent;
          } catch {
            continue;
          }
          if (evt.alphas) {
            // Live server alphas / intensity for highlighting; don't fight the pad
            setReadouts(evt.layer_readouts ?? {});
          }
          if (evt.type === "token" && evt.token) {
            const id = tokenId.current++;
            const a = evt.alphas ?? alphas;
            setTokens((prev) => [
              ...prev,
              {
                id,
                text: evt.token,
                alphas: a,
                dominant: dominantConcept(a),
                intensity: evt.intensity ?? 0,
              },
            ]);
          }
          if (evt.type === "error") {
            setError(evt.message ?? "generation error");
          }
          if (evt.done) {
            setStreaming(false);
          }
        }
      }
    } catch (err) {
      if ((err as Error).name !== "AbortError") {
        setError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      setStreaming(false);
      abortRef.current = null;
      void refreshStatus();
    }
  };

  const handleStop = async () => {
    abortRef.current?.abort();
    try {
      await postStop();
    } catch {
      /* ignore */
    }
    setStreaming(false);
  };

  const handleReset = async () => {
    try {
      const res = await postReset();
      setAlphas({ ...ZERO_ALPHAS, ...res.alphas });
      setReadouts(res.layer_readouts);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div className="flex h-screen min-h-[640px] flex-col bg-hud-bg text-hud-text">
      <ControlBar
        prompt={prompt}
        onPromptChange={setPrompt}
        streaming={streaming}
        onGenerate={() => void handleGenerate()}
        onStop={() => void handleStop()}
        onReset={() => void handleReset()}
        statusLabel={statusLabel}
      />

      {error ? (
        <div className="border-b border-hud-border bg-[#140E0E] px-4 py-2 font-mono text-[11px] text-hud-tension">
          {error}
          {!status?.hf_token_present ? (
            <span className="text-hud-muted">
              {" "}
              — Set HF_TOKEN in repo-root .env (see .env.example) and accept the Gemma license.
            </span>
          ) : null}
        </div>
      ) : null}

      <div className="flex min-h-0 flex-1">
        <LayerPanel readouts={readouts} from={8} to={16} />

        <main className="flex min-w-0 flex-1 flex-col">
          <ReticleFrame className="min-h-0 flex-1 m-3" label="output">
            <TokenStream tokens={tokens} streaming={streaming} />
          </ReticleFrame>

          <div className="grid grid-cols-1 gap-4 border-t border-hud-border p-4 md:grid-cols-[auto_1fr]">
            <ReticleFrame className="p-3 w-fit" label="xy">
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
