"use client";

import { useEffect, useRef } from "react";
import { postSteer } from "@/lib/api";
import type { Alphas, LayerReadouts } from "@/lib/types";

const THROTTLE_MS = 40;

/**
 * While dragging, POST /api/steer at most once every 40ms.
 * Flushes a trailing call so the final knob position always lands.
 */
export function useThrottledSteer(
  alphas: Alphas,
  enabled: boolean,
  onAck?: (alphas: Alphas, readouts: LayerReadouts) => void,
): void {
  const latest = useRef(alphas);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const lastSent = useRef(0);
  const inFlight = useRef(false);
  const pending = useRef(false);

  latest.current = alphas;

  useEffect(() => {
    if (!enabled) return;

    const send = async () => {
      if (inFlight.current) {
        pending.current = true;
        return;
      }
      inFlight.current = true;
      lastSent.current = Date.now();
      const payload = { ...latest.current };
      try {
        const res = await postSteer(payload);
        onAck?.(res.alphas, res.layer_readouts);
      } catch (err) {
        console.warn("steer failed", err);
      } finally {
        inFlight.current = false;
        if (pending.current) {
          pending.current = false;
          void send();
        }
      }
    };

    const now = Date.now();
    const elapsed = now - lastSent.current;
    if (elapsed >= THROTTLE_MS) {
      void send();
    } else {
      if (timer.current) clearTimeout(timer.current);
      timer.current = setTimeout(() => {
        void send();
      }, THROTTLE_MS - elapsed);
    }

    return () => {
      if (timer.current) clearTimeout(timer.current);
    };
  }, [alphas, enabled, onAck]);
}
