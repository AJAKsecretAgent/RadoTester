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

# Served to this computer only, as .streamlit/config.toml also says: the page
# has no login and can spend the owner's API key.
app:
	uv run streamlit run app/dashboard.py --server.address localhost
