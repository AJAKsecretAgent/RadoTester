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

.PHONY: explorer-data explorer

# Everything the explorer page shows, computed from configs/ and the seeds
# there, and written as JSON into docs/explorer/data/ (docs/explorer/DATA.md).
explorer-data:
	uv run python scripts/export_explorer.py

# The explorer page is plain files and is served to this computer only. The
# port is this project's choice; another one: make explorer EXPLORER_PORT=8001
EXPLORER_PORT ?= 8765
explorer:
	@echo "Explorer page: http://127.0.0.1:$(EXPLORER_PORT)/ (stop with Ctrl-C)"
	uv run python -m http.server $(EXPLORER_PORT) --bind 127.0.0.1 --directory docs/explorer
