# Activation Steering

Real-time **LLM activation vector steering** (inference-time representation engineering): a FastAPI CAA backend plus a Next.js spatial HUD inspired by the Tangible Media Group / Far Behind demo.

Steer four concepts — **tension**, **surprise**, **action**, **mystery** — while tokens stream. Residual-stream hooks inject

\[\Delta_\ell = w_\ell \sum_c \alpha_c\, v_{c,\ell}\]

into the last-token hidden state on layers around a mid-network target.

## Hardware target

- **macOS Intel MacBook Pro, 16GB RAM, no CUDA**
- All PyTorch on **`cpu`** with **`torch.float32`** (no bfloat16 / MPS half-precision)
- Default model: **`google/gemma-3-270m-it`** (swap via `MODEL_ID` in `backend/config.py` or env)

Other small instruct models that fit this machine:

| Model | Notes |
| --- | --- |
| `google/gemma-3-270m-it` | Default. Gated — needs license accept + `HF_TOKEN` |
| `google/gemma-3-1b-it` | Heavier; still CPU-float32 |
| `meta-llama/Llama-3.2-1B-Instruct` | Also gated on Hugging Face |

## Prerequisites

- Python **3.11+**
- Node.js **20+** / npm
- Hugging Face account + token for gated models

### HF_TOKEN (required for Gemma)

1. Open the model card and **accept the license**, e.g. https://huggingface.co/google/gemma-3-270m-it
2. Create a token at https://huggingface.co/settings/tokens
3. Copy env template and set the token:

```bash
cp .env.example .env
# edit .env → HF_TOKEN=hf_...
```

The API logs a warning at startup if `HF_TOKEN` is missing while `MODEL_ID` contains `gemma`.

## Repository layout

```
backend/
  config.py            # MODEL_ID, TARGET_LAYER, LAYER_SPREAD, MAX_ALPHA
  extract_vectors.py   # CAA extraction → backend/vectors/{concept}.pt
  steering_engine.py   # Thread-safe hooks + live alphas / layer readouts
  main.py              # FastAPI: /api/steer, /api/reset, /api/stream (SSE)
  vectors/             # .gitkeep + tiny stub .pt files (not real CAA vectors)
  requirements.txt
  pyproject.toml
frontend/              # Next.js App Router + TypeScript + Tailwind HUD
.env.example
```

Stub vectors in `backend/vectors/*.pt` exist only so imports / path wiring can be smoke-tested. **They are not meaningful steering directions.** Run extraction before expecting narrative control.

## Setup

### 1. Backend

```bash
cd backend
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

On Intel Mac, install the CPU wheel explicitly if needed:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 2. Extract CAA vectors (one-time, downloads the model)

Do **not** run this in CI — it downloads weights and can take a long time on CPU.

```bash
cd backend
source .venv/bin/activate
# HF_TOKEN must be set (export or repo-root .env)
python extract_vectors.py
```

This writes unit-L2-normalized residual vectors for each concept across layers `[TARGET_LAYER ± LAYER_SPREAD]` (TARGET is clamped to `int(num_hidden_layers * 0.65)`).

Optional stubs only (no model download):

```bash
python extract_vectors.py --stubs-only
```

### 3. Frontend

```bash
cd frontend
npm install
```

## Run locally

Terminal A — API (default `http://127.0.0.1:8000`):

```bash
cd backend
source .venv/bin/activate
uvicorn main:app --host 127.0.0.1 --port 8000
```

Boot the HTTP server without loading weights (UI wiring only):

```bash
STEERING_LAZY_LOAD=1 uvicorn main:app --host 127.0.0.1 --port 8000
```

Terminal B — HUD (http://localhost:3000):

```bash
cd frontend
npm run dev
```

The Next.js rewrite proxies `/api/*` → `http://127.0.0.1:8000/api/*`. CORS also allows `localhost:3000` for direct calls.

### HUD controls

- **Top bar** — prompt, Generate/Stream, Stop, Reset Vectors
- **Left** — live signed layer readouts `L08`–`L16` with micro-bars
- **Center** — streaming tokens as highlight pills (color = dominant concept; hover shows α tooltip)
- **Bottom** — 2D SVG pad (`X=tension`, `Y=surprise`) + action/mystery sliders  
  Dragging throttles `POST /api/steer` to **40ms**

## API

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Liveness |
| `GET` | `/api/status` | Model / alphas / readouts / HF token presence |
| `POST` | `/api/steer` | Body: `{ tension, surprise, action, mystery }` |
| `POST` | `/api/reset` | Zero all alphas |
| `POST` | `/api/stop` | Request generation stop |
| `GET` | `/api/stream?prompt=...` | SSE: `token`, `alphas`, `layer_readouts`, `intensity`, `done` |

## Intel Mac caveats

- First model download is large; keep free disk and a stable network.
- CPU float32 generation for even 270M is slow — expect multi-second TTFT and modest tokens/sec.
- 1B-class models may push memory on 16GB when browser + OS overhead are included; close other apps.
- Do not enable MPS/half — this project intentionally forces CPU float32 for numerical stability of steering hooks.
- If hooks fail to attach, check `/api/status` `load_error` and confirm your Transformers version supports the chosen `MODEL_ID`.

## License / demos

Application code in this repository is provided for research / demo use. Model weights remain under their upstream licenses (Gemma / Llama). The UI aesthetic references public Tangible Media Group / Far Behind–style activation-steering demos; it is an independent reimplementation.
