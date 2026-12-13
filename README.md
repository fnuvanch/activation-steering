<div align="center">

<img src="docs/assets/banner.svg" alt="Activation Steering: steer an LLM's thoughts in real time" width="100%" />

# Activation Steering

**Drag a slider, bend the story. Real-time activation steering of a local LLM, with a live spatial HUD.**

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Next.js](https://img.shields.io/badge/Next.js-15-000000?logo=nextdotjs&logoColor=white)](https://nextjs.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-FFD21E?logoColor=black)](https://github.com/huggingface/transformers)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CI](https://github.com/fnuvanch/activation-steering/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/fnuvanch/activation-steering/actions/workflows/ci.yml)

<br />

<img src="docs/assets/demo.gif" alt="Demo: dragging the steering pad changes the tone of a streaming story mid-sentence" width="88%" />

<sub>Demo mode: dragging the pad re-tones the story while tokens stream. No model download needed.</sub>

<br /><br />

<b><a href="#quickstart">Quickstart</a></b> &nbsp;|&nbsp;
<b><a href="#how-it-works">How it works</a></b> &nbsp;|&nbsp;
<b><a href="#api-reference">API</a></b> &nbsp;|&nbsp;
<b><a href="#roadmap">Roadmap</a></b>

</div>

Activation Steering is a from-scratch implementation of **Contrastive Activation Addition (CAA)** with a streaming FastAPI backend and a Next.js control surface. You move a point on a 2D pad, and while the model is mid-sentence the residual stream is nudged along learned concept directions: **tension**, **surprise**, **action**, **mystery**. The story changes tone *within the same generation*, with no re-prompting, no fine-tuning, and no restart.

It runs on a laptop CPU (Intel Mac, 16 GB, no CUDA) using a 270M-parameter model, and the whole stack can be tried without downloading any weights:

```bash
git clone https://github.com/fnuvanch/activation-steering.git && cd activation-steering
make setup-mock && make mock      # then open http://localhost:3000
```

## Why this is cool

- **Steering, not prompting.** Behavior is controlled by adding vectors to hidden states during the forward pass. The prompt never changes.
- **Truly live.** Alphas are updated at 40 ms granularity from the UI and picked up by forward hooks on the very next token, so you can steer mid-sentence.
- **Interpretability you can see.** The HUD shows signed per-layer readouts and colors every streamed token by the dominant active concept.
- **Runs anywhere.** CPU-only, `float32`, a 270M model by default. A demo mode (`make mock`) lets you try the entire stack with zero downloads, and is what CI runs.
- **Model-agnostic.** Swap `MODEL_ID` to any Hugging Face decoder-only model with a standard layer stack; vectors are re-extracted in one command.
- **Small and readable.** The whole steering core is a single ~400-line engine plus a ~400-line extractor, with no steering library hidden underneath.

## Screenshots

The HUD in demo mode (note the `DEMO MODE` badge): tokens are colored by the dominant active concept, and the left rail shows signed per-layer readouts across the steered window (L08 to L14 for the default model).

<p align="center">
  <img src="docs/assets/hud-screenshot.png" alt="The steering HUD: streamed tokens colored by concept, with per-layer readouts, steering pad and sliders" width="100%" />
</p>

The control surface: a 2D pad for tension (X) and surprise (Y), plus sliders for action and mystery, with exact values below.

<p align="center">
  <img src="docs/assets/steering-pad.png" alt="The 2D steering pad and axis sliders" width="100%" />
</p>

## Architecture

<p align="center">
  <img src="docs/assets/architecture.svg" alt="Architecture: Next.js HUD to FastAPI to steering engine with forward hooks on the Hugging Face model" width="90%" />
</p>

- **Frontend (Next.js, TypeScript, Tailwind).** A throttled `POST /api/steer` pushes the alphas; an SSE connection to `/api/stream` receives tokens, alphas, and layer readouts.
- **Backend (FastAPI).** Owns generation (a `TextIteratorStreamer` on a worker thread) and exposes the control endpoints.
- **Steering engine.** A thread-safe object holding the CAA vectors and live alphas. Forward hooks on a window of decoder layers read the current alphas on every forward pass, which is why changes take effect immediately.

## How it works

**1. Extract concept directions (offline, once per model).** For each concept we write contrastive sentence pairs, one with the concept present and one without. At each layer $\ell$ in a window around a mid-network target, we take the last-token residual-stream activation $h_\ell(\cdot)$ and average the differences:

$$
v_{c,\ell} = \frac{\bar d_{c,\ell}}{\lVert \bar d_{c,\ell} \rVert_2},
\qquad
\bar d_{c,\ell} = \frac{1}{N}\sum_{i=1}^{N}\Big(h_\ell(x_i^{+}) - h_\ell(x_i^{-})\Big)
$$

**2. Inject at inference time.** A forward hook on each layer in the window adds a weighted mix of concept vectors to the last-token hidden state:

$$
\Delta_\ell \;=\; w_\ell \sum_{c} \alpha_c \, v_{c,\ell},
\qquad
h_\ell \leftarrow h_\ell + \Delta_\ell
$$

where $\alpha_c \in [-12, 12]$ are the live slider values and $w_\ell$ is a **Gaussian kernel across layers**, centered on the target layer $\ell^\star$ and truncated to the hooked window:

$$
w_\ell =
\begin{cases}
\exp\!\left(-\dfrac{(\ell-\ell^\star)^2}{2\sigma^2}\right), & |\ell-\ell^\star| \le s \\[6pt]
0, & \text{otherwise}
\end{cases}
\qquad \sigma = \frac{s}{2}
$$

Here $s$ is `LAYER_SPREAD` (3), so the push is full strength at $\ell^\star$ and falls to $e^{-2} \approx 0.14$ at the window edge. The configured target is layer 12 (`TARGET_LAYER`), clamped to $\lfloor 0.65\,L \rfloor$ for shallower models. For the default 18-layer `gemma-3-270m-it` that clamps the target to layer 11, so the steered window is **L8 to L14**. The kernel lives in [`backend/steering_math.py`](backend/steering_math.py) and is shared by the real and demo engines.

Spreading the push over several adjacent layers, instead of a single spike, is the standard way to make steering less brittle than a one-layer intervention.

**3. Read it back.** Each hook also reports a signed projection of the last-token state onto the active steering direction. Those are the per-layer bars in the HUD.

## Features

- Four steerable concepts (tension, surprise, action, mystery) with signed strengths in $[-12, 12]$
- 2D steering pad plus sliders, throttled to 40 ms updates
- Server-Sent Events token stream with per-token alpha snapshots
- Live signed per-layer readouts across a Gaussian-weighted layer window
- Stop (`Esc`) and reset controls; concurrent generation is guarded (HTTP 409)
- Contrastive-pair CAA extraction script (10 pairs per concept), one command per model
- Thread-safe hot-swappable alphas with no model reload
- CPU-only `float32` by default; swappable `MODEL_ID`
- **Demo mode** (`STEERING_MOCK=1`): the full API and HUD with no model, no torch, and no token. The UI shows a `DEMO MODE` badge. Details in [`backend/MOCK.md`](backend/MOCK.md)
- Startup diagnostics surfaced in the HUD (missing `HF_TOKEN`, stub vectors, load errors)
- Lazy-load mode to boot the API before weights are loaded
- CI on every PR: ruff and pytest in mock mode, CPU-torch tensor tests, and frontend typecheck, lint and build

## Quickstart

**Prerequisites:** Python 3.11+, Node.js 20+, and `make`. Run `make help` to list every target.

### Option A: demo mode (no downloads, no account)

```bash
git clone https://github.com/fnuvanch/activation-steering.git
cd activation-steering
make setup-mock   # light backend deps (no torch) + frontend deps
make mock         # API on :8000, HUD on :3000
```

Open http://localhost:3000. A lightweight stand-in for the model streams text that reacts to the sliders and reports layer readouts computed with the same Gaussian kernel as the real engine, so you can explore the whole UI and API. The equivalent manual form is `STEERING_MOCK=1 uvicorn main:app --port 8000` from `backend/` plus `npm run dev` from `frontend/`. See [`backend/MOCK.md`](backend/MOCK.md) for what is simulated.

### Option B: real model

1. **Get access to the model.** The default `google/gemma-3-270m-it` is gated: accept its license on the [model card](https://huggingface.co/google/gemma-3-270m-it), then create a [token](https://huggingface.co/settings/tokens).

   ```bash
   cp .env.example .env
   # edit .env: set HF_TOKEN=hf_... (and optionally MODEL_ID)
   ```

   `.env` (repo root or `backend/`) is loaded by the API, `make extract`, and the tests; real environment variables take precedence over it, and `backend/.env` over the root one.

2. **Install** the full backend (PyTorch, Transformers) and the frontend.

   ```bash
   make setup
   ```

3. **Extract the steering vectors** (one-time; downloads the model, slow on CPU).

   ```bash
   make extract
   ```

   The vectors committed in `backend/vectors/` are tiny random **stubs** so wiring can be smoke-tested; the HUD warns when they are in use. `make extract-stubs` rewrites the stubs without downloading anything. Extract real vectors before expecting control.

4. **Run** the API (`:8000`) and the HUD (`:3000`) together.

   ```bash
   make dev
   ```

   Or in two terminals: `make backend` and `make frontend`. Open http://localhost:3000. Next.js proxies `/api/*` to `127.0.0.1:8000`.

To boot the API without loading weights (UI wiring only), set `STEERING_LAZY_LOAD=1`.

## Swapping models

Set `MODEL_ID` in `.env` (for example `MODEL_ID=google/gemma-3-1b-it`), then re-run extraction so the vectors match the new model's hidden size and depth:

```bash
make extract && make dev
```

A one-off override also works: `MODEL_ID=google/gemma-3-1b-it make extract`.

| Model | Notes |
| --- | --- |
| `google/gemma-3-270m-it` | Default. Gated; needs license accept and `HF_TOKEN`. |
| `google/gemma-3-1b-it` | Heavier, still fine on CPU `float32`. |
| `meta-llama/Llama-3.2-1B-Instruct` | Also gated on Hugging Face. |

Any decoder-only model whose layers can be located by `_get_decoder_layers` should work.

## Intel Mac and CPU notes

- Target hardware: Intel MacBook Pro, 16 GB RAM, no CUDA. PyTorch runs on `cpu` in `torch.float32`; MPS and half precision are deliberately not used, to keep the hook arithmetic numerically stable.
- If `pip` does not pick a CPU wheel, install it first: `backend/.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu`, then `make setup`.
- The first model download is large. Even a 270M model has multi-second time-to-first-token on CPU.
- 1B-class models can pressure 16 GB once the browser and OS are counted; close other apps.
- If hooks fail to attach, check `load_error` in `GET /api/status` and confirm your `transformers` version supports the chosen model.

## Project structure

```
activation-steering/
├── backend/
│   ├── config.py            # MODEL_ID, TARGET_LAYER, LAYER_SPREAD, MAX_ALPHA, mock flags
│   ├── steering_math.py     # pure-Python kernel (Gaussian layer weights), alpha clamping
│   ├── steering_ops.py      # torch: delta computation and readout projection
│   ├── steering_engine.py   # real engine: HF model, forward hooks, live alphas
│   ├── mock_engine.py       # demo engine (STEERING_MOCK=1), no torch required
│   ├── mock_text.py         # keyword banks that make mock text react to sliders
│   ├── engine_base.py       # shared engine interface
│   ├── engine_factory.py    # picks real vs. mock engine
│   ├── generation.py        # streaming generation controller (one run at a time)
│   ├── diagnostics.py       # startup warnings surfaced in the HUD
│   ├── extract_vectors.py   # CAA extraction -> vectors/{concept}.pt
│   ├── main.py              # FastAPI app: steer / reset / stop / SSE stream
│   ├── vectors/             # per-concept, per-layer unit vectors (stubs until extracted)
│   ├── tests/               # pytest suite (mock mode; torch tests auto-skip)
│   ├── MOCK.md              # what demo mode simulates
│   └── requirements*.txt    # full, mock-only, and dev dependencies
├── frontend/                # Next.js App Router + TypeScript + Tailwind
│   └── src/
│       ├── components/      # SteeringHud, SteeringPad, TokenStream, LayerReadouts, ...
│       ├── hooks/           # useThrottledSteer, useGeneration, useBackendStatus
│       └── lib/             # API client, SSE parsing, shared types
├── docs/
│   ├── assets/              # banner, architecture diagram, screenshots, demo GIF
│   └── scripts/             # scripts that regenerate those assets
├── .github/                 # CI workflow, issue and PR templates
├── Makefile                 # setup, run, test, lint targets (`make help`)
├── .env.example
└── LICENSE
```

## Development

```bash
make setup-mock     # light deps: enough for tests, lint, and demo mode
make test           # backend pytest (mock mode) + frontend typecheck, lint, build
make test-backend   # just pytest; torch-gated tensor tests auto-skip without torch
make lint           # ruff + next lint
make typecheck      # tsc --noEmit
```

CI (`.github/workflows/ci.yml`) runs the same checks on every pull request in three jobs: backend in mock mode (ruff + pytest), backend with CPU PyTorch (tensor-level steering tests), and frontend (typecheck, lint, build). CI never downloads model weights. See [CONTRIBUTING.md](CONTRIBUTING.md) for details.

## API reference

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Liveness, readiness, model id, `mock`, token presence |
| `GET` | `/api/status` | Model, device, layers, alphas, readouts, `load_error`, `mock`, and diagnostic `warnings` |
| `POST` | `/api/steer` | Set alphas: `{ "tension", "surprise", "action", "mystery" }`, each in $[-12, 12]$ |
| `POST` | `/api/reset` | Zero all alphas |
| `POST` | `/api/stop` | Request that the current generation stop |
| `POST` | `/api/load` | Explicitly load the model (useful with `STEERING_LAZY_LOAD=1`) |
| `GET` | `/api/stream?prompt=...` | SSE stream of `status`, `token`, `done` and `error` events; token events carry `alphas`, `layer_readouts` and `intensity`. Optional `max_new_tokens`, `temperature`, `top_p` |

Example:

```bash
curl -X POST localhost:8000/api/steer \
  -H 'content-type: application/json' \
  -d '{"tension": 6, "surprise": 0, "action": 2, "mystery": -3}'
```

## Roadmap

- [ ] Quantitative evaluation: steering strength vs. fluency/perplexity curves
- [ ] More concepts, and user-defined concepts from the UI via custom contrastive pairs
- [ ] Per-layer kernel controls (width, center) in the HUD
- [ ] Larger contrastive datasets and vector-quality diagnostics (e.g. pair agreement, PCA)
- [ ] Additional model families and quantized CPU backends
- [ ] Save, share, and replay steering trajectories

## What I learned and design decisions

- **Hooks over forks.** Registering `forward_hook`s that read a shared, locked alpha table means steering is a pure function of the *current* slider state. There is no model copy, no recompilation, and no state to sync. It is also what makes 40 ms control feasible.
- **Smooth multi-layer injection.** A large single-layer edit tends to overshoot into incoherence. Distributing a smaller push across a window with a smooth falloff is the design this project uses to keep control gradual.
- **Normalized vectors, explicit alphas.** Vectors are unit-L2 so alpha has a consistent meaning across concepts and layers; the cap (`MAX_ALPHA`) is the user-facing safety rail against incoherence.
- **Last-token injection.** Editing only the newest position keeps the cost constant per token and avoids rewriting the already-generated context.
- **Honest stubs.** Placeholder vectors are flagged `stub: true` and documented as non-functional rather than silently shipped as if they worked.
- **CPU `float32` on purpose.** Small additive edits to the residual stream are sensitive to precision, so the project favors numerical consistency over speed for a demo you tune by hand.
- **A mock engine behind the same interface.** The demo engine implements the real engine's interface and shares its kernel, so the HUD, SSE protocol, and CI all exercise the production code paths without weights or torch.
- **Tooling split.** Streaming runs in a worker thread bridged to an asyncio queue, so the event loop stays responsive to steering requests while the model generates.

## License and acknowledgements

Code is released under the [MIT License](LICENSE). Model weights remain under their upstream licenses (Gemma, Llama). The HUD's aesthetic is inspired by public Tangible Media Group / Far Behind activation-steering demos; this is an independent reimplementation. Method: [Contrastive Activation Addition](https://arxiv.org/abs/2312.06681) (Rimsky et al.) and the broader [representation engineering](https://arxiv.org/abs/2310.01405) literature.

Contributions are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).
