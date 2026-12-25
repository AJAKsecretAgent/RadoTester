"""Where the dashboard finds the files of the project it belongs to."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
HERO_IMAGE = REPO_ROOT / "docs" / "assets" / "hero.png"
# The model card of the fault classifier, as a path from the project folder.
MODEL_CARD_NAME = "docs/model_card.md"
MODEL_CARD = REPO_ROOT / MODEL_CARD_NAME
