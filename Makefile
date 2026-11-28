.PHONY: install dev run test lint format llamacpp docker clean

install:
	pip install -e .

dev:
	pip install -e ".[dev]"
	pre-commit install

run:
	python -m quantlab

test:
	pytest -q

lint:
	ruff check .

format:
	ruff check --fix .
	ruff format .

llamacpp:
	bash scripts/setup_llamacpp.sh

docker:
	docker build -t quantlab .

clean:
	rm -rf build dist *.egg-info .pytest_cache .ruff_cache
