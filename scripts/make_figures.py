"""Regenerate every project figure into the assets directory.

Each registered builder receives the output directory and a freshly seeded
generator, writes one file and returns its path, so the result does not depend
on the order in which figures are built.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np

from radotester.imaging.model import imaging_model, load_imaging_config
from radotester.montecarlo.localization import localization_sweep
from radotester.room import load_room
from radotester.viz.figures_config import load_figures_config, sweep_settings
from radotester.viz.localization_figure import draw_localization_figure
from radotester.viz.render import render_node, write_png
from radotester.viz.style import save_png

FigureBuilder = Callable[[Path, np.random.Generator], Path]

SEED = 0
REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
OUT_DIR = REPO_ROOT / "docs" / "assets"


def build_hero(out_dir: Path, _rng: np.random.Generator) -> Path:
    """Render the room with the arm aiming one beam and save it as ``hero.png``."""
    room = load_room(CONFIG_DIR)
    config = room.scene_config
    image = render_node(room.layout, room.nodes, room.plan, config.posed_node, config)
    return write_png(image, out_dir / "hero.png")


def build_localization_error(out_dir: Path, rng: np.random.Generator) -> Path:
    """Draw position error against imaging errors as ``localization_error.png``."""
    imaging = imaging_model(load_imaging_config(CONFIG_DIR / "imaging.yaml"))
    config = load_figures_config(CONFIG_DIR / "figures.yaml").localization
    sweep = localization_sweep(imaging, sweep_settings(config), rng)
    figure = draw_localization_figure(sweep, config.size_px)
    return save_png(figure, out_dir / "localization_error.png")


FIGURE_BUILDERS: tuple[FigureBuilder, ...] = (build_hero, build_localization_error)


def main() -> None:
    """Build every registered figure and report the files written."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for build in FIGURE_BUILDERS:
        print(f"wrote {build(OUT_DIR, np.random.default_rng(SEED))}")
    print(f"{len(FIGURE_BUILDERS)} figure(s) written to {OUT_DIR}")


if __name__ == "__main__":
    main()
