import type { StatusResponse, SteerPayload, SteerResponse } from "./types";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? "";

async function parseJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
    } catch {
      /* ignore */
    }
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.json() as Promise<T>;
}

export async function fetchStatus(): Promise<StatusResponse> {
  const res = await fetch(`${API_BASE}/api/status`, { cache: "no-store" });
  return parseJson<StatusResponse>(res);
}

export async function postSteer(payload: SteerPayload): Promise<SteerResponse> {
  const res = await fetch(`${API_BASE}/api/steer`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJson<SteerResponse>(res);
}

export async function postReset(): Promise<SteerResponse> {
  const res = await fetch(`${API_BASE}/api/reset`, { method: "POST" });
  return parseJson<SteerResponse>(res);
}

export async function postStop(): Promise<void> {
  await fetch(`${API_BASE}/api/stop`, { method: "POST" });
}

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
