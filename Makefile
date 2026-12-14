.PHONY: install lint format test demo js-install js-build js-test pricing-sync check clean

UV ?= uv

install:
	$(UV) sync --all-extras
	$(MAKE) js-install

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .
	$(UV) run mypy

format:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

test:
	$(UV) run pytest

demo:
	$(UV) run python -m demo

js-install:
	cd js && npm ci

js-build:
	cd js && npm run build

js-test:
	cd js && npm test

pricing-sync:
	$(UV) run python scripts/gen_ts_pricing.py

check: lint test demo js-test

clean:
	rm -rf out .pytest_cache .ruff_cache .mypy_cache js/dist
