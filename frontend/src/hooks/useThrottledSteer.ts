"use client";

import { useEffect, useRef } from "react";
import { postSteer } from "@/lib/api";
import type { Alphas, LayerReadouts } from "@/lib/types";

const THROTTLE_MS = 40;

/**
 * Pushes alphas to POST /api/steer at most once every 40ms (leading + trailing),
 * whatever caused the change (pad, sliders, keyboard, reset). Skips no-op updates and
 * re-sends the current alphas whenever `resyncKey` changes (e.g. backend reconnected).
 */
export function useThrottledSteer(
  alphas: Alphas,
  enabled: boolean,
  onAck?: (alphas: Alphas, readouts: LayerReadouts) => void,
  resyncKey = 0,
): void {
  const latest = useRef(alphas);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  const lastSent = useRef(0);
  const inFlight = useRef(false);
  const pending = useRef(false);
  const sentJson = useRef<string | null>(null);
  const sentResync = useRef(resyncKey);
  const ackRef = useRef(onAck);

  latest.current = alphas;
  ackRef.current = onAck;

  useEffect(() => {
    if (!enabled) return;
    const json = JSON.stringify(alphas);
    if (json === sentJson.current && sentResync.current === resyncKey) return;

    const send = async () => {
      if (inFlight.current) {
        pending.current = true;
        return;
      }
      inFlight.current = true;
      lastSent.current = Date.now();
      const payload = { ...latest.current };
      sentJson.current = JSON.stringify(payload);
      sentResync.current = resyncKey;
      try {
        const res = await postSteer(payload);
        ackRef.current?.(res.alphas, res.layer_readouts);
      } catch (err) {
        // Allow a retry on the next change / reconnect.
        sentJson.current = null;
        console.warn("steer failed", err);
      } finally {
        inFlight.current = false;
        if (pending.current) {
          pending.current = false;
          void send();
        }
      }
    };

    const elapsed = Date.now() - lastSent.current;
    if (elapsed >= THROTTLE_MS) {
      void send();
    } else {
      timer.current = setTimeout(() => void send(), THROTTLE_MS - elapsed);
    }
    return () => {
      if (timer.current) clearTimeout(timer.current);
    };
  }, [alphas, enabled, resyncKey]);
}
