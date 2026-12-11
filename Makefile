.PHONY: lint format ty check

lint:
	uv run ruff check . --fix

format:
	uv run ruff format .

ty:
	uv run ty check

check: lint format ty
