export type Concept = "tension" | "surprise" | "action" | "mystery";

export const CONCEPTS: readonly Concept[] = [
  "tension",
  "surprise",
  "action",
  "mystery",
] as const;

export type Alphas = Record<Concept, number>;

export type LayerReadouts = Record<string, number>;

export interface SteerPayload {
  tension: number;
  surprise: number;
  action: number;
  mystery: number;
}

export interface SteerResponse {
  alphas: Alphas;
  layer_readouts: LayerReadouts;
  max_alpha: number;
}

export interface StatusWarning {
  level: "info" | "warning" | "error";
  code: string;
  message: string;
}

export interface StatusResponse {
  ready: boolean;
  loading: boolean;
  model_id: string;
  device: string;
  dtype: string;
  target_layer: number;
  layers: number[];
  concepts: string[];
  alphas: Alphas;
  layer_readouts: LayerReadouts;
  max_alpha: number;
  load_error: string | null;
  vectors_dir: string;
  generating: boolean;
  hf_token_present: boolean;
  mock: boolean;
  vectors_missing: string[];
  vectors_stub: boolean;
  warnings: StatusWarning[];
}

export interface StreamEvent {
  type: "token" | "done" | "error" | "status";
  token?: string;
  alphas?: Alphas;
  layer_readouts?: LayerReadouts;
  intensity?: number;
  done: boolean;
  message?: string;
  stopped?: boolean;
  tokens?: number;
}

export interface TokenRecord {
  id: number;
  text: string;
  alphas: Alphas;
  dominant: Concept | null;
  intensity: number;
}

export const CONCEPT_COLORS: Record<Concept, string> = {
  tension: "#E85D4C",
  surprise: "#F0C14A",
  action: "#4CC9F0",
  mystery: "#A78BFA",
};

export const ZERO_ALPHAS: Alphas = {
  tension: 0,
  surprise: 0,
  action: 0,
  mystery: 0,
};

export function dominantConcept(alphas: Alphas): Concept | null {
  let best: Concept | null = null;
  let bestAbs = 0;
  for (const c of CONCEPTS) {
    const a = Math.abs(alphas[c] ?? 0);
    if (a > bestAbs) {
      bestAbs = a;
      best = c;
    }
  }
  if (bestAbs < 0.05) return null;
  return best;
}

export function clampAlpha(value: number, max = 12): number {
  if (Number.isNaN(value) || !Number.isFinite(value)) return 0;
  return Math.max(-max, Math.min(max, value));
}
