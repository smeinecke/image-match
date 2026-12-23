# Makefile

.PHONY: all format check validate test test-cov test-integration test-all db-up db-down test-integration-local vulture complexity xenon bandit pyright docs fix reformat-ruff fix-ruff mutation

# Default target: runs format and check
all: validate test

# Format the code using ruff
format:
	uv run ruff format --check --diff .

reformat-ruff:
	uv run ruff format .

# Check the code using ruff
check:
	uv run ruff check .

fix-ruff:
	uv run ruff check . --fix

fix: reformat-ruff fix-ruff
	@echo "Updated code."

test:
	uv run --all-extras pytest tests -m "not integration"

test-cov:
	uv run --all-extras pytest tests -m "not integration" --cov=image_match --cov-report=xml --cov-report=term-missing

test-integration:
	uv run --all-extras pytest tests -v -m integration --timeout=120

test-all: test-cov
	uv run --all-extras pytest tests -v -m integration --timeout=120

# Integration test helpers
db-up:
	docker compose up -d elasticsearch mongodb opensearch opensearch3 toxiproxy
	@echo "Waiting for Toxiproxy to be ready..."
	@bash -c 'for i in $$(seq 1 30); do curl -sf http://localhost:8475/version >/dev/null 2>&1 && exit 0; sleep 1; done; exit 1' || { echo "Timeout waiting for Toxiproxy"; exit 1; }
	@echo "Toxiproxy is ready!"
	@echo "Waiting for Elasticsearch to be ready..."
	@bash -c 'for i in $$(seq 1 90); do curl -sf http://localhost:9200/_cluster/health >/dev/null 2>&1 && exit 0; sleep 1; done; exit 1' || { echo "Timeout waiting for Elasticsearch"; exit 1; }
	@echo "Elasticsearch is ready!"
	@echo "Waiting for MongoDB to be ready..."
	@bash -c 'for i in $$(seq 1 30); do nc -z localhost 27017 2>/dev/null && exit 0; sleep 1; done; exit 1' || { echo "Timeout waiting for MongoDB"; exit 1; }
	@echo "MongoDB is ready!"
	@echo "Waiting for OpenSearch to be ready..."
	@bash -c 'for i in $$(seq 1 90); do curl -sf http://localhost:9201/_cluster/health >/dev/null 2>&1 && exit 0; sleep 1; done; exit 1' || { echo "Timeout waiting for OpenSearch"; exit 1; }
	@echo "OpenSearch is ready!"
	@echo "Waiting for OpenSearch 3 to be ready..."
	@bash -c 'for i in $$(seq 1 90); do curl -sf http://localhost:9202/_cluster/health >/dev/null 2>&1 && exit 0; sleep 1; done; exit 1' || { echo "Timeout waiting for OpenSearch 3"; exit 1; }
	@echo "OpenSearch 3 is ready!"

db-down:
	docker compose down

test-integration-local: db-up
	uv run --all-extras pytest tests -v -m integration --timeout=120; status=$$?; $(MAKE) db-down; exit $$status

vulture:
	uv run vulture . --exclude .venv,tests,docs,mutants --make-whitelist

complexity:
	uv run radon cc . -a -nc -i mutants

xenon:
	uv run xenon -b D -m B -a B . -i mutants

bandit:
	uv run bandit -c pyproject.toml -r .

pyright:
	uv run pyright

docs:
	uv run --extra docs sphinx-build -W -b html docs/source docs/_build

# Mutation testing (mutmut). Runs the non-integration suite per mutant.
mutation:
	uv run --all-extras mutmut run && uv run --all-extras mutmut results

# Validate the code (format + check)
validate: format check complexity bandit pyright vulture
	@echo "Validation passed. Your code is ready to push."
