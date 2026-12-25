.PHONY: lint typecheck test figures app

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy --strict src

test:
	uv run pytest

figures:
	uv run python scripts/make_figures.py

app:
	uv run streamlit run app/dashboard.py
