import type { StatusResponse, SteerPayload, SteerResponse } from "./types";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? "";
const REQUEST_TIMEOUT_MS = 6000;

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number | null,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}${path}`, {
      cache: "no-store",
      ...init,
      signal: init?.signal ?? AbortSignal.timeout(REQUEST_TIMEOUT_MS),
    });
  } catch (err) {
    throw new ApiError(
      err instanceof Error && err.name === "TimeoutError"
        ? "Backend timed out"
        : "Cannot reach the backend",
      null,
    );
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = (await res.json()) as { detail?: unknown };
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(`${res.status}: ${detail}`, res.status);
  }
  return (await res.json()) as T;
}

export const fetchStatus = () => request<StatusResponse>("/api/status");

export const postSteer = (payload: SteerPayload) =>
  request<SteerResponse>("/api/steer", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });

export const postReset = () => request<SteerResponse>("/api/reset", { method: "POST" });

export const postStop = () => request<{ stopping: boolean }>("/api/stop", { method: "POST" });

export function streamUrl(
  prompt: string,
  opts?: { maxNewTokens?: number; temperature?: number; topP?: number },
): string {
  const params = new URLSearchParams({
    prompt,
    max_new_tokens: String(opts?.maxNewTokens ?? 128),
    temperature: String(opts?.temperature ?? 0.8),
    top_p: String(opts?.topP ?? 0.95),
  });
  return `${API_BASE}/api/stream?${params.toString()}`;
}
