"""Regenerate every project figure into the assets directory.

Each registered figure builder receives the simulator, loaded once for the
whole run, the output directory and a freshly seeded generator, writes one
file and returns its path, so the result does not depend on the order in
which figures are built. Each registered study builder receives the simulator
and the output directory, runs one long computation, seeded by its own
configuration file, and writes every figure that is drawn from it.
"""

import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from radotester.coverage.analysis import coverage_analysis, load_coverage_study
from radotester.coverage.config import load_coverage_config
from radotester.diagnose.settings import load_diagnosis_settings
from radotester.diagnose.study import diagnosis_study
from radotester.errors.state import MachineState
from radotester.imaging.model import imaging_model, load_imaging_config
from radotester.montecarlo.budget import (
    ErrorBudget,
    error_budget,
    load_error_budget_config,
)
from radotester.montecarlo.e2e import (
    draw_error_samples,
    nominal_run,
    summarize_totals,
)
from radotester.montecarlo.localization import localization_sweep
from radotester.montecarlo.sensitivity import budget_study
from radotester.montecarlo.systematic_random import compare_deliveries
from radotester.qa.tolerances import load_qa_config
from radotester.simulation import (
    Simulator,
    delivered_display_films,
    load_simulator,
    planned_target_pose,
)
from radotester.viz.animation import node_frames, write_gif
from radotester.viz.blur_figure import draw_blur_figure
from radotester.viz.budget_figure import draw_budget_figure, draw_histogram_figure
from radotester.viz.coverage_figure import (
    draw_coverage_matrix_figure,
    draw_undetected_figure,
)
from radotester.viz.diagnosis_figure import draw_confusion_figure, draw_nodes_figure
from radotester.viz.dose_figure import draw_dose_figure, film_view
from radotester.viz.figures_config import (
    histogram_run_settings,
    load_figures_config,
    study_settings,
    sweep_settings,
)
from radotester.viz.localization_figure import draw_localization_figure
from radotester.viz.render import render_node, write_png
from radotester.viz.style import save_png

FigureBuilder = Callable[[Simulator, Path, np.random.Generator], Path]
StudyBuilder = Callable[[Simulator, Path], tuple[Path, ...]]

SEED = 0
REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
OUT_DIR = REPO_ROOT / "docs" / "assets"


def build_hero(simulator: Simulator, out_dir: Path, _rng: np.random.Generator) -> Path:
    """Render the room with the arm aiming one beam and save it as ``hero.png``."""
    room = simulator.room
    config = room.scene_config
    image = render_node(room.layout, room.nodes, room.plan, config.posed_node, config)
    return write_png(image, out_dir / "hero.png")


def build_localization_error(
    _simulator: Simulator, out_dir: Path, rng: np.random.Generator
) -> Path:
    """Draw position error against imaging errors as ``localization_error.png``."""
    imaging = imaging_model(load_imaging_config(CONFIG_DIR / "imaging.yaml"))
    config = load_figures_config(CONFIG_DIR / "figures.yaml").localization
    sweep = localization_sweep(imaging, sweep_settings(config), rng)
    figure = draw_localization_figure(sweep, config.size_px)
    return save_png(figure, out_dir / "localization_error.png")


def build_dose_plan(
    simulator: Simulator, out_dir: Path, rng: np.random.Generator
) -> Path:
    """Draw the planned dose on the display films as ``dose_plan.png``.

    The plan is the delivery of the error-free machine to a phantom at its
    planned pose, so the noise drawn from ``rng`` leaves no trace in it.
    """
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


def build_systematic_vs_random(
    simulator: Simulator, out_dir: Path, rng: np.random.Generator
) -> Path:
    """Draw a systematic against a random error as ``systematic_vs_random.png``.

    The plan and the two deliveries are drawn with the phantom at its planned
    pose.
    """
    config = load_figures_config(CONFIG_DIR / "figures.yaml").systematic_vs_random
    comparison = compare_deliveries(
        simulator,
        config.magnitude_mm,
        np.array(config.direction),
        planned_target_pose(),
        rng,
    )
    figure = draw_blur_figure(comparison, config)
    return save_png(figure, out_dir / "systematic_vs_random.png")


def nominal_budget() -> ErrorBudget:
    """Return the nominal error budget of ``errors.yaml``, in mm, rad and px."""
    return error_budget(load_error_budget_config(CONFIG_DIR / "errors.yaml"))


def build_error_budget(
    simulator: Simulator, out_dir: Path, rng: np.random.Generator
) -> Path:
    """Draw the share of each error source in the result as ``error_budget.png``."""
    config = load_figures_config(CONFIG_DIR / "figures.yaml").error_budget
    study = budget_study(simulator, nominal_budget(), study_settings(config), rng)
    figure = draw_budget_figure(study, config.size_px)
    return save_png(figure, out_dir / "error_budget.png")


def build_e2e_histogram(
    simulator: Simulator, out_dir: Path, rng: np.random.Generator
) -> Path:
    """Draw the end-to-end offsets of many deliveries as ``e2e_histogram.png``.

    The offsets are held against the end-to-end tolerance of
    ``qa_tolerances.yaml``, in mm.
    """
    config = load_figures_config(CONFIG_DIR / "figures.yaml").e2e_histogram
    tolerance_mm = load_qa_config(
        CONFIG_DIR / "qa_tolerances.yaml"
    ).end_to_end.tolerance_mm
    samples = draw_error_samples(rng, simulator, config.sample_count)
    settings = histogram_run_settings(config)
    run = nominal_run(simulator, samples, nominal_budget(), settings)
    summary = summarize_totals(run.total_mm, tolerance_mm)
    figure = draw_histogram_figure(run.total_mm, summary, config)
    return save_png(figure, out_dir / "e2e_histogram.png")


def build_nodes_animation(
    simulator: Simulator, out_dir: Path, _rng: np.random.Generator
) -> Path:
    """Render the arm visiting a tour of the nodes and save it as ``nodes.gif``.

    The tour is ordered by the planned joint angles that the room carries.
    """
    room = simulator.room
    duration_ms = room.scene_config.animation.frame_duration_ms
    return write_gif(node_frames(room), out_dir / "nodes.gif", duration_ms)


def build_coverage_figures(simulator: Simulator, out_dir: Path) -> tuple[Path, ...]:
    """Draw ``coverage_matrix.png`` and ``undetected_faults.png`` from one analysis.

    The coverage analysis of ``coverage.yaml`` is run once, with the root
    seed of that file: the first figure shows the smallest magnitude of each
    fault that each QA test detects, the second what each fault does to the
    dose at the largest magnitude that no test detects.
    """
    config = load_coverage_config(CONFIG_DIR / "coverage.yaml").run
    analysis = coverage_analysis(load_coverage_study(simulator, CONFIG_DIR), config)
    sizes = load_figures_config(CONFIG_DIR / "figures.yaml").coverage
    faults = analysis.faults
    matrix = draw_coverage_matrix_figure(analysis.matrix, faults, sizes.matrix_size_px)
    undetected = draw_undetected_figure(
        analysis.slip_through, faults, sizes.undetected_size_px
    )
    return (
        save_png(matrix, out_dir / "coverage_matrix.png"),
        save_png(undetected, out_dir / "undetected_faults.png"),
    )


def build_diagnosis_figures(simulator: Simulator, out_dir: Path) -> tuple[Path, ...]:
    """Draw ``diagnosis_confusion.png`` and ``diagnosis_nodes.png`` from one study.

    The data sets of ``diagnosis.yaml`` are drawn and the classifiers fitted
    once, with the seed of that file: the first figure shows the confusion
    matrix of the test set, the second the accuracy against the number of
    nodes measured and against the size of the fault.
    """
    settings = load_diagnosis_settings(CONFIG_DIR)
    study = diagnosis_study(simulator, settings)
    config = load_figures_config(CONFIG_DIR / "figures.yaml").diagnosis
    edges = settings.config.evaluation.fraction_bin_edges
    confusion = draw_confusion_figure(study, config)
    nodes = draw_nodes_figure(study, edges, config.nodes_size_px)
    return (
        save_png(confusion, out_dir / "diagnosis_confusion.png"),
        save_png(nodes, out_dir / "diagnosis_nodes.png"),
    )


FIGURE_BUILDERS: tuple[FigureBuilder, ...] = (
    build_hero,
    build_localization_error,
    build_dose_plan,
    build_systematic_vs_random,
    build_error_budget,
    build_e2e_histogram,
    build_nodes_animation,
)

STUDY_BUILDERS: tuple[StudyBuilder, ...] = (
    build_coverage_figures,
    build_diagnosis_figures,
)


def main() -> None:
    """Build every registered figure and report the files written."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    simulator = load_simulator(CONFIG_DIR)
    written: list[Path] = []
    for build in FIGURE_BUILDERS:
        started_s = time.perf_counter()
        written.append(build(simulator, OUT_DIR, np.random.default_rng(SEED)))
        print(f"wrote {written[-1]} in {time.perf_counter() - started_s:.1f} s")
    for build_study in STUDY_BUILDERS:
        started_s = time.perf_counter()
        drawn = build_study(simulator, OUT_DIR)
        written.extend(drawn)
        names = " and ".join(str(path) for path in drawn)
        print(f"wrote {names} in {time.perf_counter() - started_s:.1f} s")
    print(f"{len(written)} figure(s) written to {OUT_DIR}")


if __name__ == "__main__":
    main()
