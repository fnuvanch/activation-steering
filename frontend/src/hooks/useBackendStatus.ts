"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { fetchStatus } from "@/lib/api";
import type { StatusResponse } from "@/lib/types";

export type Connection = "connecting" | "online" | "offline";

const POLL_ONLINE_MS = 4000;
const POLL_OFFLINE_MS = 2000;

interface BackendStatus {
  status: StatusResponse | null;
  connection: Connection;
  /** Incremented every time we recover from offline -> online (server may have restarted). */
  reconnects: number;
  /** Incremented on the first successful fetch only. */
  hydrated: boolean;
  refresh: () => Promise<void>;
}

/** Polls /api/status; keeps retrying while the backend is down and reports connectivity. */
export function useBackendStatus(onFirstStatus?: (s: StatusResponse) => void): BackendStatus {
  const [status, setStatus] = useState<StatusResponse | null>(null);
  const [connection, setConnection] = useState<Connection>("connecting");
  const [reconnects, setReconnects] = useState(0);
  const [hydrated, setHydrated] = useState(false);
  const wasOffline = useRef(false);
  const hydratedRef = useRef(false);
  const firstCb = useRef(onFirstStatus);
  firstCb.current = onFirstStatus;

  const refresh = useCallback(async () => {
    try {
      const s = await fetchStatus();
      setStatus(s);
      setConnection("online");
      if (wasOffline.current) {
        wasOffline.current = false;
        setReconnects((n) => n + 1);
      }
      if (!hydratedRef.current) {
        hydratedRef.current = true;
        firstCb.current?.(s);
        setHydrated(true);
      }
    } catch {
      wasOffline.current = true;
      setConnection("offline");
    }
  }, []);

  useEffect(() => {
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const tick = async () => {
      await refresh();
      if (cancelled) return;
      timer = setTimeout(() => void tick(), wasOffline.current ? POLL_OFFLINE_MS : POLL_ONLINE_MS);
    };
    void tick();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [refresh]);

  return { status, connection, reconnects, hydrated, refresh };
}
