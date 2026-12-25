"""Regenerate every project figure into the assets directory.

Each registered builder receives the output directory and a freshly seeded
generator, writes one file and returns its path, so the result does not depend
on the order in which figures are built.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np

from radotester.errors.state import MachineState
from radotester.imaging.model import imaging_model, load_imaging_config
from radotester.montecarlo.localization import localization_sweep
from radotester.room import load_room
from radotester.simulation import (
    delivered_display_films,
    load_simulator,
    planned_target_pose,
)
from radotester.viz.animation import node_frames, write_gif
from radotester.viz.dose_figure import draw_dose_figure, film_view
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


def build_dose_plan(out_dir: Path, rng: np.random.Generator) -> Path:
    """Draw the planned dose on the display films as ``dose_plan.png``.

    The plan is the delivery of the error-free machine to a phantom at its
    planned pose, so the noise drawn from ``rng`` leaves no trace in it.
    """
    simulator = load_simulator(CONFIG_DIR)
    dose = simulator.dose
    nominal = MachineState.nominal(len(simulator.room.imaging.cameras))
    planned = delivered_display_films(
        simulator, nominal, simulator.draw_noise(rng), planned_target_pose()
    )
    views = [
        film_view(film, on_film, simulator.planned_max, dose.metric.isodose_level)
        for film, on_film in zip(dose.display_films, planned, strict=True)
    ]
    config = load_figures_config(CONFIG_DIR / "figures.yaml").dose_plan
    figure = draw_dose_figure(views, dose.ball.radius_mm, config)
    return save_png(figure, out_dir / "dose_plan.png")


def build_nodes_animation(out_dir: Path, _rng: np.random.Generator) -> Path:
    """Render the arm visiting a tour of the nodes and save it as ``nodes.gif``.

    The tour is ordered by the planned joint angles that ``room`` carries.
    """
    room = load_room(CONFIG_DIR)
    duration_ms = room.scene_config.animation.frame_duration_ms
    return write_gif(node_frames(room), out_dir / "nodes.gif", duration_ms)


FIGURE_BUILDERS: tuple[FigureBuilder, ...] = (
    build_hero,
    build_localization_error,
    build_dose_plan,
    build_nodes_animation,
)


def main() -> None:
    """Build every registered figure and report the files written."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for build in FIGURE_BUILDERS:
        print(f"wrote {build(OUT_DIR, np.random.default_rng(SEED))}")
    print(f"{len(FIGURE_BUILDERS)} figure(s) written to {OUT_DIR}")


if __name__ == "__main__":
    main()
