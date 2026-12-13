# Contributing

Thanks for your interest in improving Activation Steering. Issues and pull requests are welcome.

## Development setup

You do not need to download a model to work on most of the project. Prerequisites: Python 3.11+, Node.js 20+, and `make`.

```bash
git clone https://github.com/fnuvanch/activation-steering.git
cd activation-steering

make setup-mock   # backend venv (no torch) + frontend deps
make mock         # API on :8000 (STEERING_MOCK=1), HUD on :3000
```

Run `make help` for every target. To work against a real model, run `make setup` instead (installs PyTorch and Transformers), `cp .env.example .env` and set `HF_TOKEN` there, then `make extract` and `make dev`. See the [README](README.md#quickstart) for details, and [`backend/MOCK.md`](backend/MOCK.md) for what demo mode simulates.

## Before you open a pull request

Run the same checks CI runs:

```bash
make test        # backend pytest (STEERING_MOCK=1) + frontend typecheck, lint, build
make lint        # ruff check (backend) + next lint (frontend)
```

- Keep changes focused; one logical change per PR.
- **Backend:** linted with [ruff](https://docs.astral.sh/ruff/) (line length 100, configured in `backend/pyproject.toml`). Tests live in `backend/tests/` and run in mock mode, so they need no torch. Tensor-level tests in `test_steering_torch.py` are skipped locally unless torch and transformers are installed; CI runs them in a separate job.
- **Frontend:** `npm run typecheck`, `npm run lint` and `npm run build` must pass (`make test-frontend` runs all three).
- **Never download model weights in CI**, and never commit weights, `.env` files, or tokens.
- Steering vectors in `backend/vectors/*.pt` are stubs unless you regenerate them. Do not commit large or model-specific vectors without discussing it first.
- The project intentionally runs PyTorch on CPU in `float32` for numerical stability of the steering hooks. Changes to that default need a clear justification.
- If you change the layer kernel, keep `backend/steering_math.py` as the single source of truth shared by the real and mock engines, and add or update tests in `backend/tests/test_steering_math.py`.
- Update the README, `backend/MOCK.md`, or the API table when you change behavior, configuration, or endpoints.

## Commit and PR style

- Use short, imperative commit messages (`Add per-layer kernel width option`).
- Fill in the pull request template: what changed, why, and how you tested it (demo mode, real model, or both).
- For UI changes, include a screenshot or short GIF. `docs/scripts/` contains the scripts used to regenerate the README assets.

## Reporting bugs and requesting features

Use the issue templates. For bugs, include your OS/CPU, Python and Node versions, `MODEL_ID`, whether you ran in demo mode, and the output of `GET /api/status` (with tokens redacted).

## Ideas that would be especially welcome

- Better contrastive datasets for the four concepts, or new concepts
- Support for additional model families in `_get_decoder_layers`
- Evaluation scripts that quantify steering strength vs. fluency
- Accessibility and keyboard control for the HUD

## License

By contributing you agree that your contributions are licensed under the [MIT License](LICENSE).
