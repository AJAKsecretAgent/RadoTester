"""The figure script: what it writes, and that each file is the library's own.

The script is loaded from its file and run for real. Each builder is compared
with the library called directly on the shipped configuration with the same
seed, and a whole run is redirected to a temporary directory.
"""

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from PIL import Image

from radotester.errors.state import MachineState
from radotester.imaging.model import ImagingModel
from radotester.montecarlo.localization import localization_sweep
from radotester.room import Room
from radotester.simulation import (
    Simulator,
    delivered_display_films,
    planned_target_pose,
)
from radotester.viz.dose_figure import draw_dose_figure, film_view
from radotester.viz.figures_config import load_figures_config, sweep_settings
from radotester.viz.localization_figure import draw_localization_figure
from radotester.viz.render import render_node, write_png
from radotester.viz.style import save_png

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "make_figures.py"

# The files a run writes, in the order of the builders that write them.
FIGURE_FILES = ("hero.png", "localization_error.png", "dose_plan.png", "nodes.gif")


@pytest.fixture(scope="module")
def script() -> ModuleType:
    """Return the figure script, loaded from its file as a module."""
    spec = importlib.util.spec_from_file_location("make_figures", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def seeded(script: ModuleType) -> np.random.Generator:
    """Return a generator seeded as the script seeds the one it hands a builder."""
    return np.random.default_rng(script.SEED)


def run_into(
    script: ModuleType, monkeypatch: pytest.MonkeyPatch, out_dir: Path
) -> dict[str, bytes]:
    """Run the whole script into ``out_dir`` and return every file it left there."""
    monkeypatch.setattr(script, "OUT_DIR", out_dir)
    script.main()
    return {path.name: path.read_bytes() for path in out_dir.iterdir()}


def test_script_registers_one_builder_per_figure(script: ModuleType) -> None:
    builders = script.FIGURE_BUILDERS

    assert builders == (
        script.build_hero,
        script.build_localization_error,
        script.build_dose_plan,
        script.build_nodes_animation,
    )
    assert len(builders) == len(FIGURE_FILES)


def test_script_reads_the_shipped_configuration_and_writes_to_the_assets(
    script: ModuleType, config_dir: Path
) -> None:
    assert config_dir == script.CONFIG_DIR
    assert REPO_ROOT / "docs" / "assets" == script.OUT_DIR


@pytest.mark.usefixtures("opengl")
def test_hero_builder_writes_the_render_of_the_shipped_room_at_the_posed_node(
    script: ModuleType, room: Room, tmp_path: Path
) -> None:
    config = room.scene_config
    image = render_node(room.layout, room.nodes, room.plan, config.posed_node, config)
    expected = write_png(image, tmp_path / "expected.png")

    built = script.build_hero(tmp_path / "built", seeded(script))

    assert built == tmp_path / "built" / "hero.png"
    assert built.read_bytes() == expected.read_bytes()


def test_localization_builder_writes_the_figure_of_the_sweep_drawn_with_its_generator(
    script: ModuleType, imaging: ImagingModel, config_dir: Path, tmp_path: Path
) -> None:
    config = load_figures_config(config_dir / "figures.yaml").localization
    sweep = localization_sweep(imaging, sweep_settings(config), seeded(script))
    figure = draw_localization_figure(sweep, config.size_px)
    expected = save_png(figure, tmp_path / "expected.png")
    another_generator = np.random.default_rng(script.SEED + 1)

    built = script.build_localization_error(tmp_path / "built", seeded(script))
    other = script.build_localization_error(tmp_path / "other", another_generator)

    assert built == tmp_path / "built" / "localization_error.png"
    assert built.read_bytes() == expected.read_bytes()
    # The noise the figure shows is drawn from the generator the builder is
    # handed, so another generator gives another figure.
    assert other.read_bytes() != expected.read_bytes()


def test_dose_plan_builder_writes_the_figure_of_the_planned_display_films(
    script: ModuleType, simulator: Simulator, config_dir: Path, tmp_path: Path
) -> None:
    dose = simulator.dose
    planned = delivered_display_films(
        simulator,
        MachineState.nominal(len(simulator.room.imaging.cameras)),
        simulator.draw_noise(seeded(script)),
        planned_target_pose(),
    )
    views = [
        film_view(film, on_film, simulator.planned_max, dose.metric.isodose_level)
        for film, on_film in zip(dose.display_films, planned, strict=True)
    ]
    config = load_figures_config(config_dir / "figures.yaml").dose_plan
    figure = draw_dose_figure(views, dose.ball.radius_mm, config)
    expected = save_png(figure, tmp_path / "expected.png")
    another_generator = np.random.default_rng(script.SEED + 1)

    built = script.build_dose_plan(tmp_path / "built", seeded(script))
    other = script.build_dose_plan(tmp_path / "other", another_generator)

    assert built == tmp_path / "built" / "dose_plan.png"
    assert built.read_bytes() == expected.read_bytes()
    # The plan is the delivery of an error-free machine: its noise terms are
    # zero, so the generator the builder is handed leaves no trace.
    assert other.read_bytes() == expected.read_bytes()


@pytest.mark.usefixtures("opengl")
def test_animation_builder_writes_a_looping_gif_of_the_configured_frames(
    script: ModuleType, room: Room, tmp_path: Path
) -> None:
    animation = room.scene_config.animation

    built = script.build_nodes_animation(tmp_path / "built", seeded(script))

    assert built == tmp_path / "built" / "nodes.gif"
    with Image.open(built) as gif:
        assert gif.format == "GIF"
        assert gif.size == (animation.width_px, animation.height_px)
        assert gif.n_frames == animation.frame_count
        assert gif.info["loop"] == 0
        for index in range(gif.n_frames):
            gif.seek(index)
            assert gif.info["duration"] == animation.frame_duration_ms


@pytest.mark.usefixtures("opengl")
def test_run_writes_exactly_the_registered_figures_from_the_seed_and_again_the_same(
    script: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    first = run_into(script, monkeypatch, tmp_path / "first" / "assets")
    second = run_into(script, monkeypatch, tmp_path / "second")
    report = capsys.readouterr().out

    direct = [
        build(tmp_path / "direct", seeded(script)) for build in script.FIGURE_BUILDERS
    ]
    assert sorted(first) == sorted(FIGURE_FILES)
    assert [path.name for path in direct] == list(FIGURE_FILES)
    for path in direct:
        assert first[path.name] == path.read_bytes(), path.name
    assert second == first
    assert report.count(f"{len(FIGURE_FILES)} figure(s) written") == 2
    for name in FIGURE_FILES:
        assert str(tmp_path / "second" / name) in report
