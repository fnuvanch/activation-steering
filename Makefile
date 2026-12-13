# Activation Steering — developer entrypoints.  `make help` lists targets.
PYTHON ?= python3
VENV   ?= backend/.venv
# Use the venv when it exists, otherwise whatever $(PYTHON) is on PATH (e.g. CI, system pip).
PY     = $(if $(wildcard $(VENV)/bin/python),$(abspath $(VENV))/bin/python,$(PYTHON))
PIP    = $(PY) -m pip
RUFF   = $(PY) -m ruff
BACKEND_PORT  ?= 8000
FRONTEND_PORT ?= 3000

.DEFAULT_GOAL := help
.PHONY: venv help setup setup-mock setup-backend setup-backend-mock setup-frontend extract extract-stubs \
        backend frontend dev mock mock-backend test test-backend test-frontend lint typecheck build clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

setup: setup-backend setup-frontend  ## Install everything (backend venv incl. torch + frontend deps)

setup-mock: setup-backend-mock setup-frontend  ## Install only what demo mode needs (no torch)

venv:
	@test -x $(VENV)/bin/python || $(PYTHON) -m venv $(VENV)

setup-backend: venv  ## Backend venv with full requirements (torch, transformers)
	$(PIP) install -r backend/requirements.txt -r backend/requirements-dev.txt

setup-backend-mock: venv  ## Backend venv with the light mock-mode requirements
	$(PIP) install -r backend/requirements-dev.txt

setup-frontend:  ## npm install
	cd frontend && npm install --no-audit --no-fund

extract:  ## Extract CAA steering vectors (downloads the model; needs HF_TOKEN)
	cd backend && $(PY) extract_vectors.py

extract-stubs:  ## Write tiny stub vectors (no download)
	cd backend && $(PY) extract_vectors.py --stubs-only

backend:  ## Run the API with the real model on :$(BACKEND_PORT)
	cd backend && $(PY) -m uvicorn main:app --host 127.0.0.1 --port $(BACKEND_PORT)

frontend:  ## Run the Next.js HUD on :$(FRONTEND_PORT)
	cd frontend && npm run dev -- --port $(FRONTEND_PORT)

dev:  ## Run backend (real model) + frontend together
	@trap 'kill 0' INT TERM EXIT; \
	$(MAKE) --no-print-directory backend & \
	$(MAKE) --no-print-directory frontend & \
	wait

mock-backend:
	cd backend && STEERING_MOCK=1 $(PY) -m uvicorn main:app --host 127.0.0.1 --port $(BACKEND_PORT)

mock:  ## Demo mode: backend :8000 + frontend :3000, no model / HF_TOKEN needed
	@trap 'kill 0' INT TERM EXIT; \
	$(MAKE) --no-print-directory mock-backend & \
	$(MAKE) --no-print-directory frontend & \
	wait

test: test-backend test-frontend  ## Backend pytest (mock mode) + frontend typecheck/lint/build

test-backend:  ## pytest (STEERING_MOCK=1; torch tests auto-skip when torch is absent)
	cd backend && STEERING_MOCK=1 $(PY) -m pytest -q

lint:  ## ruff + next lint
	cd backend && $(RUFF) check .
	cd frontend && npm run lint

typecheck:  ## tsc --noEmit
	cd frontend && npm run typecheck

build:  ## next build
	cd frontend && npm run build

test-frontend: typecheck lint build  ## Frontend typecheck + lint + production build

clean:  ## Remove build artefacts and caches
	rm -rf frontend/.next backend/.pytest_cache backend/.ruff_cache
