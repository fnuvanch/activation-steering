# Contributing

Thanks for your interest in improving Activation Steering. Issues and pull requests are welcome.

## Development setup

You do not need to download a model to work on most of the project.

```bash
git clone https://github.com/fnuvanch/activation-steering.git
cd activation-steering

# Backend (Python 3.11+)
cd backend
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd ..

# Frontend (Node 20+)
cd frontend && npm install && cd ..

# Run everything with a fake model (no downloads, no HF_TOKEN)
make mock
```

To work against a real model, copy `.env.example` to `.env`, set `HF_TOKEN`, run `python extract_vectors.py` from `backend/`, then start the API with `uvicorn main:app`. See the [README](README.md) for details.

## Before you open a pull request

- Keep changes focused; one logical change per PR.
- **Backend:** formatted and linted with [ruff](https://docs.astral.sh/ruff/) (`ruff check backend`, line length 100). Keep type hints on public functions.
- **Frontend:** `npm run lint` and `npm run typecheck` must pass.
- **Never run weight downloads in CI** and never commit model weights, `.env`, or tokens.
- Steering vectors in `backend/vectors/*.pt` are stubs unless you regenerate them. Do not commit large or model-specific vectors without discussing it first.
- The project intentionally runs PyTorch on CPU in `float32` for numerical stability of the steering hooks. Changes to that default need a clear justification.
- Update the README or API table when you change behavior, configuration, or endpoints.

## Commit and PR style

- Use short, imperative commit messages (`Add per-layer kernel width option`).
- Fill in the pull request template: what changed, why, and how you tested it (mock mode, real model, or both).
- For UI changes, include a screenshot or short GIF.

## Reporting bugs and requesting features

Use the issue templates. For bugs, include your OS/CPU, Python and Node versions, `MODEL_ID`, whether you ran in mock mode, and the output of `GET /api/status` (with tokens redacted).

## Ideas that would be especially welcome

- Better contrastive datasets for the four concepts, or new concepts
- Support for additional model families in `_get_decoder_layers`
- Evaluation scripts that quantify steering strength vs. fluency
- Accessibility and keyboard control for the HUD

## License

By contributing you agree that your contributions are licensed under the [MIT License](LICENSE).
