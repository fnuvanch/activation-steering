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
[![CI](https://github.com/fnuvanch/activation-steering/actions/workflows/ci.yml/badge.svg)](https://github.com/fnuvanch/activation-steering/actions/workflows/ci.yml)

</div>

Activation Steering is a from-scratch implementation of **Contrastive Activation Addition (CAA)** with a streaming FastAPI backend and a Next.js control surface. You move a point on a 2D pad, and while the model is mid-sentence the residual stream is nudged along learned concept directions: **tension**, **surprise**, **action**, **mystery**. The story changes tone *within the same generation*, with no re-prompting, no fine-tuning, and no restart.

It runs on a laptop CPU (Intel Mac, 16 GB, no CUDA) using a 270M-parameter model.

<p align="center">
  <img src="docs/assets/demo.gif" alt="Demo: dragging the steering pad changes the tone of a streaming story" width="85%" />
</p>

## Why this is cool

- **Steering, not prompting.** Behavior is controlled by adding vectors to hidden states during the forward pass. The prompt never changes.
- **Truly live.** Alphas are updated at 40 ms granularity from the UI and picked up by forward hooks on the very next token, so you can steer mid-sentence.
- **Interpretability you can see.** The HUD shows signed per-layer readouts and colors every streamed token by the dominant active concept.
- **Runs anywhere.** CPU-only, `float32`, a 270M model by default. A mock mode lets you try the entire stack with zero downloads.
- **Model-agnostic.** Swap `MODEL_ID` to any Hugging Face decoder-only model with a standard layer stack; vectors are re-extracted in one command.
- **Small and readable.** The whole steering core is a single ~400-line engine plus a ~400-line extractor, with no steering library hidden underneath.

## Screenshots

<table>
  <tr>
    <td width="60%"><img src="docs/assets/hud-screenshot.png" alt="The steering HUD: streamed tokens colored by concept, with per-layer readouts" /></td>
    <td width="40%"><img src="docs/assets/steering-pad.png" alt="The 2D steering pad: tension on X, surprise on Y" /></td>
  </tr>
  <tr>
    <td align="center"><sub>HUD: token stream colored by dominant concept, live layer readouts</sub></td>
    <td align="center"><sub>Steering pad: tension (X) x surprise (Y), plus action and mystery sliders</sub></td>
  </tr>
</table>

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

where $\alpha_c \in [-12, 12]$ are the live slider values and $w_\ell$ is a **smooth kernel across layers** that peaks at the target layer $\ell^\star$ and fades to zero at the window edge $\ell^\star \pm s$. The configured target is layer 12 with $s=3$ (`TARGET_LAYER`, `LAYER_SPREAD`), clamped to $\lfloor 0.65\,L \rfloor$ for shallower models. For the default 18-layer `gemma-3-270m-it` that clamps the target to layer 11, so the steered window is **L8 to L14**. A Gaussian kernel is the canonical choice:

$$
w_\ell = \exp\!\left(-\frac{(\ell-\ell^\star)^2}{2\sigma^2}\right)
$$

The current engine uses a compactly supported raised-cosine window with the same shape and a hard cutoff (see `_layer_weight` in `backend/steering_engine.py`):

$$
w_\ell = \tfrac{1}{2}\left(1 + \cos\frac{\pi\,|\ell-\ell^\star|}{s}\right), \quad |\ell-\ell^\star| \le s
$$

Spreading the push over several adjacent layers, instead of a single spike, is the standard way to make steering less brittle than a one-layer intervention.

**3. Read it back.** Each hook also reports a signed projection of the last-token state onto the active steering direction. Those are the per-layer bars in the HUD.

## Features

- Four steerable concepts (tension, surprise, action, mystery) with signed strengths in $[-12, 12]$
- 2D steering pad plus sliders, throttled to 40 ms updates
- Server-Sent Events token stream with per-token alpha snapshots
- Live signed per-layer readouts
- Stop and reset controls; concurrent generation is guarded (HTTP 409)
- Contrastive-pair CAA extraction script (10 pairs per concept), one command per model
- Thread-safe hot-swappable alphas with no model reload
- CPU-only `float32` by default; swappable `MODEL_ID`
- Mock mode for development and demos without model weights
- Lazy-load mode to boot the API before weights are loaded

## Quickstart

**Prerequisites:** Python 3.11+, Node.js 20+.

### Option A: zero-download mock mode

No Hugging Face account, no weights. A lightweight stand-in for the model lets you explore the whole UI and API.

```bash
git clone https://github.com/fnuvanch/activation-steering.git
cd activation-steering
make mock          # equivalent to running the backend with STEERING_MOCK=1
```

Open http://localhost:3000.

> Mock mode is being added in a companion change. If `make mock` is not available on your checkout yet, run the real-mode steps below.

### Option B: real model

1. **Get access to the model.** The default `google/gemma-3-270m-it` is gated: accept its license on the [model card](https://huggingface.co/google/gemma-3-270m-it), then create a [token](https://huggingface.co/settings/tokens).

   ```bash
   cp .env.example .env
   # edit .env and set HF_TOKEN=hf_...
   ```

2. **Install the backend.**

   ```bash
   cd backend
   python3.11 -m venv .venv && source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Extract the steering vectors** (one-time; downloads the model, slow on CPU).

   ```bash
   python extract_vectors.py
   ```

   The vectors committed in `backend/vectors/` are tiny random **stubs** so wiring can be smoke-tested. They are not meaningful directions; extract real ones before expecting control.

4. **Run the API.**

   ```bash
   uvicorn main:app --host 127.0.0.1 --port 8000
   ```

5. **Run the HUD** in another terminal.

   ```bash
   cd frontend
   npm install
   npm run dev
   ```

Open http://localhost:3000. Next.js proxies `/api/*` to `127.0.0.1:8000`.

To boot the API without loading weights (UI wiring only): `STEERING_LAZY_LOAD=1 uvicorn main:app`.

## Swapping models

Set `MODEL_ID` in `.env` (or the environment), then re-run extraction so the vectors match the new model's hidden size and depth:

```bash
MODEL_ID=google/gemma-3-1b-it python extract_vectors.py
MODEL_ID=google/gemma-3-1b-it uvicorn main:app
```

| Model | Notes |
| --- | --- |
| `google/gemma-3-270m-it` | Default. Gated; needs license accept and `HF_TOKEN`. |
| `google/gemma-3-1b-it` | Heavier, still fine on CPU `float32`. |
| `meta-llama/Llama-3.2-1B-Instruct` | Also gated on Hugging Face. |

Any decoder-only model whose layers can be located by `_get_decoder_layers` should work.

## Intel Mac and CPU notes

- Target hardware: Intel MacBook Pro, 16 GB RAM, no CUDA. PyTorch runs on `cpu` in `torch.float32`; MPS and half precision are deliberately not used, to keep the hook arithmetic numerically stable.
- If `pip` does not pick a CPU wheel: `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
- The first model download is large. Even a 270M model has multi-second time-to-first-token on CPU.
- 1B-class models can pressure 16 GB once the browser and OS are counted; close other apps.
- If hooks fail to attach, check `load_error` in `GET /api/status` and confirm your `transformers` version supports the chosen model.

## Project structure

```
activation-steering/
├── backend/
│   ├── config.py            # MODEL_ID, TARGET_LAYER, LAYER_SPREAD, MAX_ALPHA, concepts
│   ├── extract_vectors.py   # CAA extraction -> vectors/{concept}.pt
│   ├── steering_engine.py   # thread-safe forward hooks, live alphas, layer readouts
│   ├── main.py              # FastAPI app: steer / reset / stop / SSE stream
│   ├── vectors/             # per-concept, per-layer unit vectors (stubs until extracted)
│   └── requirements.txt
├── frontend/                # Next.js App Router + TypeScript + Tailwind
│   └── src/
│       ├── components/      # SteeringHud, SteeringPad, TokenStream, LayerReadouts, ...
│       ├── hooks/           # useThrottledSteer
│       └── lib/             # API client and shared types
├── docs/assets/             # banner, architecture diagram, screenshots, demo GIF
├── .env.example
└── LICENSE
```

## API reference

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Liveness, readiness, model id, token presence |
| `GET` | `/api/status` | Model, device, layers, alphas, readouts, `load_error` |
| `POST` | `/api/steer` | Set alphas: `{ "tension", "surprise", "action", "mystery" }`, each in $[-12, 12]$ |
| `POST` | `/api/reset` | Zero all alphas |
| `POST` | `/api/stop` | Request that the current generation stop |
| `POST` | `/api/load` | Explicitly load the model (useful with `STEERING_LAZY_LOAD=1`) |
| `GET` | `/api/stream?prompt=...` | SSE stream of `token`, `alphas`, `layer_readouts`, `intensity`, `done` events. Optional `max_new_tokens`, `temperature`, `top_p` |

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
- **Tooling split.** Streaming runs in a worker thread bridged to an asyncio queue, so the event loop stays responsive to steering requests while the model generates.

## License and acknowledgements

Code is released under the [MIT License](LICENSE). Model weights remain under their upstream licenses (Gemma, Llama). The HUD's aesthetic is inspired by public Tangible Media Group / Far Behind activation-steering demos; this is an independent reimplementation. Method: [Contrastive Activation Addition](https://arxiv.org/abs/2312.06681) (Rimsky et al.) and the broader [representation engineering](https://arxiv.org/abs/2310.01405) literature.

Contributions are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md).
