"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { postStop, streamUrl } from "@/lib/api";
import { readSseData } from "@/lib/sse";
import {
  dominantConcept,
  type Alphas,
  type LayerReadouts,
  type StreamEvent,
  type TokenRecord,
} from "@/lib/types";

export type Phase = "idle" | "connecting" | "loading" | "streaming";

interface Options {
  /** Called with the latest layer readouts from every stream event. */
  onReadouts?: (readouts: LayerReadouts) => void;
}

export interface Generation {
  tokens: TokenRecord[];
  phase: Phase;
  streaming: boolean;
  error: string | null;
  notice: string | null;
  tokensPerSecond: number | null;
  start: (prompt: string, alphas: Alphas) => Promise<void>;
  stop: () => Promise<void>;
  clearError: () => void;
}

/** Owns one SSE generation at a time: start / stop / error handling / cleanup. */
export function useGeneration({ onReadouts }: Options = {}): Generation {
  const [tokens, setTokens] = useState<TokenRecord[]>([]);
  const [phase, setPhase] = useState<Phase>("idle");
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [tokensPerSecond, setTokensPerSecond] = useState<number | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const runRef = useRef(0);
  const readoutsCb = useRef(onReadouts);
  readoutsCb.current = onReadouts;

  useEffect(
    () => () => {
      abortRef.current?.abort();
    },
    [],
  );

  const start = useCallback(async (prompt: string, alphas: Alphas) => {
    if (abortRef.current) return;
    const run = ++runRef.current;
    const controller = new AbortController();
    abortRef.current = controller;
    setError(null);
    setNotice(null);
    setTokens([]);
    setTokensPerSecond(null);
    setPhase("connecting");

    let count = 0;
    let firstTokenAt = 0;
    let sawTerminal = false;

    try {
      const res = await fetch(streamUrl(prompt), {
        signal: controller.signal,
        headers: { Accept: "text/event-stream" },
        cache: "no-store",
      });
      if (!res.ok || !res.body) {
        let detail = `${res.status}`;
        try {
          const body = (await res.json()) as { detail?: string };
          if (body.detail) detail = `${res.status}: ${body.detail}`;
        } catch {
          /* ignore */
        }
        throw new Error(
          res.status === 409
            ? "A generation is already running — stop it first."
            : `Stream failed (${detail})`,
        );
      }

      for await (const payload of readSseData(res.body)) {
        let evt: StreamEvent;
        try {
          evt = JSON.parse(payload) as StreamEvent;
        } catch {
          continue;
        }
        if (evt.layer_readouts) readoutsCb.current?.(evt.layer_readouts);

        if (evt.type === "status") {
          setPhase("loading");
          setNotice(evt.message ?? null);
        } else if (evt.type === "token" && evt.token) {
          setPhase("streaming");
          setNotice(null);
          const a = evt.alphas ?? alphas;
          const id = count++;
          if (id === 0) firstTokenAt = performance.now();
          const elapsed = (performance.now() - firstTokenAt) / 1000;
          if (id >= 2 && elapsed > 0) setTokensPerSecond(id / elapsed);
          setTokens((prev) => [
            ...prev,
            {
              id,
              text: evt.token as string,
              alphas: a,
              dominant: dominantConcept(a),
              intensity: evt.intensity ?? 0,
            },
          ]);
        } else if (evt.type === "error") {
          sawTerminal = true;
          setError(evt.message ?? "Generation failed");
        } else if (evt.type === "done") {
          sawTerminal = true;
          if (evt.stopped) setNotice("Stopped");
        }
        if (evt.done) break;
      }
      if (!sawTerminal && !controller.signal.aborted) {
        setError("Connection to the backend dropped mid-stream. Partial output kept.");
      }
    } catch (err) {
      if (!controller.signal.aborted) {
        setError(
          err instanceof TypeError
            ? "Cannot reach the backend — is it running on port 8000?"
            : err instanceof Error
              ? err.message
              : String(err),
        );
      }
    } finally {
      // Only the current run may reset shared state (a stale run must not clobber a new one).
      if (runRef.current === run) {
        abortRef.current = null;
        setPhase("idle");
      }
    }
  }, []);

  const stop = useCallback(async () => {
    const controller = abortRef.current;
    if (!controller) return;
    setNotice("Stopped");
    try {
      await postStop();
    } catch {
      /* server also stops when the stream disconnects */
    }
    controller.abort();
  }, []);

  const clearError = useCallback(() => setError(null), []);

  return {
    tokens,
    phase,
    streaming: phase !== "idle",
    error,
    notice,
    tokensPerSecond,
    start,
    stop,
    clearError,
  };
}
