## Summary

<!-- What does this change and why? Link related issues (e.g. Closes #123). -->

## Type of change

- [ ] Bug fix
- [ ] New feature
- [ ] Refactor / cleanup (no behavior change)
- [ ] Docs / tooling

## How was this tested?

<!-- Commands run, screenshots/GIFs for UI changes, mock mode vs. real model. -->

## Checklist

- [ ] `make test` passes (backend pytest in mock mode, plus frontend typecheck, lint and build)
- [ ] `make lint` passes (ruff and next lint)
- [ ] Works in demo mode (`make mock`) without a model download; real-model behavior checked if the engine changed
- [ ] No model weights, tokens, or `.env` files committed
- [ ] Tests added or updated for new behavior
- [ ] Docs updated if behavior, config, or the API changed (`README.md`, `backend/MOCK.md`)
