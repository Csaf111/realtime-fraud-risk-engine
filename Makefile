.PHONY: help install lint format typecheck test test-fast cov run audit-contract audit-paysim train train-synthetic docker-build docker-run smoke replay-fixture clean

PY ?= python
IMAGE ?= realtime-fraud-risk-engine:local

help:  ## Show targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

install:  ## Install package with dev + train extras
	$(PY) -m pip install -e ".[dev]"

lint:  ## Ruff lint + format check, workflow lint (actionlint) and shell lint (shellcheck)
	ruff check .
	ruff format --check .
	actionlint
	shellcheck scripts/*.sh

format:  ## Auto-format
	ruff check --fix .
	ruff format .

typecheck:  ## mypy
	mypy

test:  ## All tests with coverage
	pytest --cov --cov-report=term-missing

test-fast:  ## Skip slow end-to-end training tests
	pytest -m "not slow"

run:  ## Run the API with reload
	uvicorn fraud_engine.api:app --reload --app-dir src

audit-contract:  ## Release gate: nothing behind /v2 may name a post-event field or label
	$(PY) scripts/audit_preauth_contract.py --contract v2 --strict

PAYSIM_CSV ?= data/raw/paysim.csv

audit-paysim:  ## Data-quality gate + SHA-256 of the PaySim CSV (pin: PAYSIM_SHA256=, PAYSIM_SIZE=)
	$(PY) -m fraud_engine.paysim_audit $(PAYSIM_CSV) \
	  $(if $(PAYSIM_SHA256),--expect-sha256 $(PAYSIM_SHA256)) \
	  $(if $(PAYSIM_SIZE),--expect-size $(PAYSIM_SIZE))

train:  ## Train on the real PaySim CSV (see docs/dataset-paysim.md)
	$(PY) -m fraud_engine.train --data data/raw/paysim.csv --out models/baseline.json

train-synthetic:  ## Train on synthetic data (pipeline smoke test only)
	$(PY) -m fraud_engine.train --synthetic 20000 --out models/baseline.json

docker-build:  ## Build the image
	docker build -t $(IMAGE) .

docker-run:  ## Run the image on :8000
	docker run --rm -p 8000:8000 $(IMAGE)

replay-fixture:  ## Replay the committed synthetic fixture through an in-process /v2 app
	FRE_REPLAY_HMAC_KEY=$${FRE_REPLAY_HMAC_KEY:-fixture-only-pseudonymisation-key-not-a-secret} \
	  $(PY) scripts/replay_paysim_preauth.py --in-process \
	  --output artifacts/fixture-replay.jsonl --report artifacts/fixture-replay-report.json

smoke:  ## Smoke-test a running API (BASE_URL=http://localhost:8000)
	./scripts/smoke_test.sh $${BASE_URL:-http://localhost:8000}

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage coverage.xml htmlcov build dist *.egg-info
