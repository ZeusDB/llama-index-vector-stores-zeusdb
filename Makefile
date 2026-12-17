.PHONY: help format lint test

help:	## Show all Makefile targets.
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[33m%-30s\033[0m %s\n", $$1, $$2}'

format:	## Run code formatters (ruff).
	uv run ruff format llama_index tests examples
	uv run ruff check --select I --fix llama_index tests examples

lint:	## Run linters and type checks: ruff and mypy.
	uv run ruff check llama_index tests examples
	uv run ruff format --check llama_index tests examples
	uv run mypy llama_index
	uv run mypy tests

test:	## Run the tests and the examples via pytest.
	uv run pytest tests
