# Mock demo mode

`STEERING_MOCK=1` runs the full API **without downloading or loading any model** (no torch, no
transformers, no `HF_TOKEN`). It exists so you can demo the UI, record screenshots/GIFs, and run CI.

```bash
make setup-mock   # installs only the light backend deps + frontend deps
make mock         # backend on :8000, frontend on :3000
```

Or manually:

```bash
cd backend && STEERING_MOCK=1 uvicorn main:app --port 8000
cd frontend && npm run dev
```

## What it does

- `/api/status` reports `mock: true`, `ready: true` and a `mock_mode` warning (the UI shows a
  `DEMO MODE` badge).
- `/api/stream` emits the same SSE events as the real engine (`token`, `done`, `error`), with
  `alphas`, `layer_readouts`, `intensity` and the token index on every event.
- Text **reacts to the sliders live**. Each concept has a keyword bank with a positive and a
  negative pole (e.g. tension `+` = *ominous, brittle, airless*; `-` = *calm, gentle, restful*). The
  probability of a steered sentence rises with `|alpha|`, and the pole follows the sign. Alphas are
  re-read on every token, so moving a slider mid-stream changes the very next words.
- `layer_readouts` use the same Gaussian layer kernel as the real engine
  (`w = exp(-d^2 / 2 sigma^2)`, `sigma = LAYER_SPREAD / 2`, 18 layers, target `L11`, window
  `L08..L14`) with a small deterministic jitter, so the layer bars look like the real thing.
- Output is seeded from the prompt, so the same prompt and alphas give the same text.
- Stop, the 409 busy response, SSE keepalives and client-disconnect cleanup behave exactly like
  the real engine.

## Environment variables

| Variable | Default | Meaning |
| --- | --- | --- |
| `STEERING_MOCK` | unset | `1`/`true` enables mock mode |
| `STEERING_MOCK_DELAY_MS` | `45` | Delay between mock tokens (lower = faster demos and tests) |
| `CORS_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Comma-separated allowed origins |

## Tests

```bash
make test-backend   # pytest, mock mode, no torch required
```

Tensor-level tests (`tests/test_steering_torch.py`) are skipped automatically when torch or
transformers is not installed; CI runs them in a separate job with CPU torch.
