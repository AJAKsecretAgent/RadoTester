"""The figure script: what it writes, and that each file is the library's own.

The script is loaded from its file and run for real. Each builder is compared
with the library called directly on the same configuration with the same
seed, and a whole run is redirected to a temporary directory. The builders
that simulate thousands of deliveries or fit the classifiers, and the whole
run, read a copy of the shipped configuration in which only the numbers of
deliveries, of samples and of fits are smaller, so that they run the script's
own code in seconds.
"""

import importlib.util
import shutil
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import yaml
from PIL import Image

from radotester.coverage.analysis import coverage_analysis, load_coverage_study
from radotester.coverage.config import load_coverage_config
from radotester.diagnose.settings import load_diagnosis_settings
from radotester.diagnose.study import diagnosis_study
from radotester.errors.state import MachineState
from radotester.imaging.model import ImagingModel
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
from radotester.room import Room
from radotester.simulation import (
    Simulator,
    delivered_display_films,
    load_simulator,
    planned_target_pose,
)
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

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "make_figures.py"

# The small networks stop at their iteration limit before they converge.
pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")

# The files the figure builders write, in the order of the builders.
FIGURE_FILES = (
    "hero.png",
    "localization_error.png",
    "dose_plan.png",
    "systematic_vs_random.png",
    "error_budget.png",
    "e2e_histogram.png",
    "nodes.gif",
)

# The files each study builder writes, in the order of the builders.
COVERAGE_FILES = ("coverage_matrix.png", "undetected_faults.png")
DIAGNOSIS_FILES = ("diagnosis_confusion.png", "diagnosis_nodes.png")
RUN_FILES = FIGURE_FILES + COVERAGE_FILES + DIAGNOSIS_FILES

# What the small configuration holds instead of the shipped values, by file,
# section and field: a few deliveries, run in the calling process, in the two
# figures that simulate thousands; fewer noise trials and fewer frames;
# another end-to-end tolerance in mm, inside the spread of the simulated
# offsets, so that a tolerance that is not read from the file shows; one
# paired trial, and a second one of the film-free tests, of each fault at
# its largest magnitude in the coverage analysis; and
# a few samples, two small networks and two node counts in the classifier
# study, both run in the calling process.
SMALL_TOLERANCE_MM = 0.2
SMALL_NETWORKS = [
    {"hidden_layer_sizes": [8], "alpha": 1.0e-4},
    {"hidden_layer_sizes": [12], "alpha": 1.0e-4},
]
SMALL_SETS = {"train_per_class": 6, "validation_per_class": 3, "test_per_class": 2}
SMALL_VALUES: dict[str, dict[str, dict[str, Any]]] = {
    "figures.yaml": {
        "localization": {"trial_count": 20},
        "error_budget": {
            "base_sample_count": 2,
            "resample_count": 10,
            "comparison_sample_count": 2,
            "worker_count": 1,
        },
        "e2e_histogram": {"sample_count": 12, "worker_count": 1},
    },
    "scene.yaml": {"animation": {"frame_count": 3}},
    "qa_tolerances.yaml": {"end_to_end": {"tolerance_mm": SMALL_TOLERANCE_MM}},
    "coverage.yaml": {
        "run": {
            "paired_trial_count": 1,
            "film_free_trial_count": 2,
            "magnitude_steps": 1,
            "worker_count": 1,
        }
    },
    "diagnosis.yaml": {
        "data": {"full": SMALL_SETS, "worker_count": 1},
        "model": {
            "candidates": SMALL_NETWORKS,
            # The shipped index points into the full candidate list.
            "selected": 0,
            "max_iter": 30,
            "logistic_max_iter": 20,
        },
        "evaluation": {
            "node_counts": [2, 5],
            "random_draw_count": 2,
            "signature_draw_count": 8,
        },
    },
}


@pytest.fixture(scope="module")
def script() -> ModuleType:
    """Return the figure script, loaded from its file as a module."""
    spec = importlib.util.spec_from_file_location("make_figures", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_yaml(path: Path) -> dict[str, Any]:
    """Return the content of the YAML file at ``path``."""
    content: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return content


@pytest.fixture(scope="module")
def small_config_dir(
    config_dir: Path, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """Return a copy of the shipped configuration with the small values.

    The machine, the plan and the error budget are the shipped ones.
    """
    copy = tmp_path_factory.mktemp("small") / "configs"
    shutil.copytree(config_dir, copy)
    for name, sections in SMALL_VALUES.items():
        content = read_yaml(copy / name)
        for section, values in sections.items():
            content[section].update(values)
        (copy / name).write_text(yaml.safe_dump(content), encoding="utf-8")
    return copy


@pytest.fixture(scope="module")
def small_simulator(small_config_dir: Path) -> Simulator:
    """Return the simulator as the library loads it from the small configuration."""
    return load_simulator(small_config_dir)


@pytest.fixture
def small_script(
    script: ModuleType, small_config_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> ModuleType:
    """Return the figure script reading the small configuration for one test."""
    monkeypatch.setattr(script, "CONFIG_DIR", small_config_dir)
    return script


@pytest.fixture(scope="module")
def small_coverage_figures(
    small_config_dir: Path,
    small_simulator: Simulator,
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, bytes]:
    """Return the two coverage figures as the library draws the small analysis."""
    config = load_coverage_config(small_config_dir / "coverage.yaml").run
    study = load_coverage_study(small_simulator, small_config_dir)
    analysis = coverage_analysis(study, config)
    sizes = load_figures_config(small_config_dir / "figures.yaml").coverage
    figures = (
        draw_coverage_matrix_figure(
            analysis.matrix, analysis.faults, sizes.matrix_size_px
        ),
        draw_undetected_figure(
            analysis.slip_through, analysis.faults, sizes.undetected_size_px
        ),
    )
    out_dir = tmp_path_factory.mktemp("coverage")
    return {
        name: save_png(figure, out_dir / name).read_bytes()
        for name, figure in zip(COVERAGE_FILES, figures, strict=True)
    }


@pytest.fixture(scope="module")
def small_diagnosis_figures(
    small_config_dir: Path,
    small_simulator: Simulator,
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, bytes]:
    """Return the two classifier figures as the library draws the small study."""
    settings = load_diagnosis_settings(small_config_dir)
    study = diagnosis_study(small_simulator, settings)
    config = load_figures_config(small_config_dir / "figures.yaml").diagnosis
    edges = settings.config.evaluation.fraction_bin_edges
    figures = (
        draw_confusion_figure(study, config),
        draw_nodes_figure(study, edges, config.nodes_size_px),
    )
    out_dir = tmp_path_factory.mktemp("diagnosis")
    return {
        name: save_png(figure, out_dir / name).read_bytes()
        for name, figure in zip(DIAGNOSIS_FILES, figures, strict=True)
    }


@pytest.fixture(scope="module")
def small_study_figures(
    small_coverage_figures: dict[str, bytes], small_diagnosis_figures: dict[str, bytes]
) -> dict[str, bytes]:
    """Return every figure of the small studies as the library draws it."""
    return small_coverage_figures | small_diagnosis_figures


def nominal_budget(config_dir: Path) -> ErrorBudget:
    """Return the nominal error budget held in ``config_dir``, in mm, rad and px."""
    return error_budget(load_error_budget_config(config_dir / "errors.yaml"))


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
        script.build_systematic_vs_random,
        script.build_error_budget,
        script.build_e2e_histogram,
        script.build_nodes_animation,
    )
    assert len(builders) == len(FIGURE_FILES)


def test_script_registers_one_study_builder_per_shared_computation(
    script: ModuleType,
) -> None:
    builders = script.STUDY_BUILDERS

    assert builders == (script.build_coverage_figures, script.build_diagnosis_figures)


def test_script_reads_the_shipped_configuration_and_writes_to_the_assets(
    script: ModuleType, config_dir: Path
) -> None:
    assert config_dir == script.CONFIG_DIR
    assert REPO_ROOT / "docs" / "assets" == script.OUT_DIR


def test_small_configuration_differs_from_the_shipped_one_only_in_the_small_values(
    config_dir: Path, small_config_dir: Path
) -> None:
    names = sorted(path.name for path in config_dir.iterdir())

    assert sorted(path.name for path in small_config_dir.iterdir()) == names
    for name in names:
        shipped = read_yaml(config_dir / name)
        small = read_yaml(small_config_dir / name)
        for section, values in SMALL_VALUES.get(name, {}).items():
            for field, value in values.items():
                assert small[section][field] == value
                assert shipped[section][field] != value
                small[section][field] = shipped[section][field]
        assert small == shipped, name


@pytest.mark.usefixtures("opengl")
def test_hero_builder_writes_the_render_of_the_shipped_room_at_the_posed_node(
    script: ModuleType, simulator: Simulator, room: Room, tmp_path: Path
) -> None:
    config = room.scene_config
    image = render_node(room.layout, room.nodes, room.plan, config.posed_node, config)
    expected = write_png(image, tmp_path / "expected.png")

    built = script.build_hero(simulator, tmp_path / "built", seeded(script))

    assert built == tmp_path / "built" / "hero.png"
    assert built.read_bytes() == expected.read_bytes()


def test_localization_builder_writes_the_figure_of_the_sweep_drawn_with_its_generator(
    script: ModuleType,
    simulator: Simulator,
    imaging: ImagingModel,
    config_dir: Path,
    tmp_path: Path,
) -> None:
    config = load_figures_config(config_dir / "figures.yaml").localization
    sweep = localization_sweep(imaging, sweep_settings(config), seeded(script))
    figure = draw_localization_figure(sweep, config.size_px)
    expected = save_png(figure, tmp_path / "expected.png")
    another_generator = np.random.default_rng(script.SEED + 1)

    build = script.build_localization_error
    built = build(simulator, tmp_path / "built", seeded(script))
    other = build(simulator, tmp_path / "other", another_generator)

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

    built = script.build_dose_plan(simulator, tmp_path / "built", seeded(script))
    other = script.build_dose_plan(simulator, tmp_path / "other", another_generator)

    assert built == tmp_path / "built" / "dose_plan.png"
    assert built.read_bytes() == expected.read_bytes()
    # The plan is the delivery of an error-free machine: its noise terms are
    # zero, so the generator the builder is handed leaves no trace.
    assert other.read_bytes() == expected.read_bytes()


def test_blur_builder_writes_the_figure_of_the_comparison_at_the_planned_pose(
    script: ModuleType, simulator: Simulator, config_dir: Path, tmp_path: Path
) -> None:
    config = load_figures_config(config_dir / "figures.yaml").systematic_vs_random
    comparison = compare_deliveries(
        simulator,
        config.magnitude_mm,
        np.array(config.direction),
        planned_target_pose(),
        seeded(script),
    )
    expected = save_png(draw_blur_figure(comparison, config), tmp_path / "expected.png")
    another_generator = np.random.default_rng(script.SEED + 1)

    build = script.build_systematic_vs_random
    built = build(simulator, tmp_path / "built", seeded(script))
    other = build(simulator, tmp_path / "other", another_generator)

    assert built == tmp_path / "built" / "systematic_vs_random.png"
    assert built.read_bytes() == expected.read_bytes()
    # The random error is drawn from the generator the builder is handed.
    assert other.read_bytes() != expected.read_bytes()


def test_budget_builder_writes_the_figure_of_the_study_at_the_nominal_budget(
    small_script: ModuleType,
    simulator: Simulator,
    small_config_dir: Path,
    tmp_path: Path,
) -> None:
    config = load_figures_config(small_config_dir / "figures.yaml").error_budget
    budget = nominal_budget(small_config_dir)
    settings = study_settings(config)
    study = budget_study(simulator, budget, settings, seeded(small_script))
    figure = draw_budget_figure(study, config.size_px)
    expected = save_png(figure, tmp_path / "expected.png")
    another_generator = np.random.default_rng(small_script.SEED + 1)

    build = small_script.build_error_budget
    built = build(simulator, tmp_path / "built", seeded(small_script))
    other = build(simulator, tmp_path / "other", another_generator)

    assert built == tmp_path / "built" / "error_budget.png"
    assert built.read_bytes() == expected.read_bytes()
    # The design and the samples are drawn from the generator the builder is
    # handed.
    assert other.read_bytes() != expected.read_bytes()


def test_histogram_builder_writes_the_nominal_run_against_the_tolerance_of_the_file(
    small_script: ModuleType,
    simulator: Simulator,
    config_dir: Path,
    small_config_dir: Path,
    tmp_path: Path,
) -> None:
    config = load_figures_config(small_config_dir / "figures.yaml").e2e_histogram
    budget = nominal_budget(small_config_dir)
    samples = draw_error_samples(seeded(small_script), simulator, config.sample_count)
    run = nominal_run(simulator, samples, budget, histogram_run_settings(config))
    shipped = load_qa_config(config_dir / "qa_tolerances.yaml").end_to_end
    figures = {
        tolerance_mm: draw_histogram_figure(
            run.total_mm, summarize_totals(run.total_mm, tolerance_mm), config
        )
        for tolerance_mm in (SMALL_TOLERANCE_MM, shipped.tolerance_mm)
    }
    expected = save_png(figures[SMALL_TOLERANCE_MM], tmp_path / "expected.png")
    typed = save_png(figures[shipped.tolerance_mm], tmp_path / "typed.png")
    another_generator = np.random.default_rng(small_script.SEED + 1)

    build = small_script.build_e2e_histogram
    built = build(simulator, tmp_path / "built", seeded(small_script))
    other = build(simulator, tmp_path / "other", another_generator)

    # Some deliveries lie on each side of the tolerance of the file, so the
    # fraction above it is neither of the values a wrong tolerance would give.
    assert np.min(run.total_mm) < SMALL_TOLERANCE_MM < np.max(run.total_mm)
    assert built == tmp_path / "built" / "e2e_histogram.png"
    assert built.read_bytes() == expected.read_bytes()
    assert built.read_bytes() != typed.read_bytes()
    # The errors of every delivery are drawn from the generator the builder
    # is handed.
    assert other.read_bytes() != expected.read_bytes()


@pytest.mark.usefixtures("opengl")
def test_animation_builder_writes_a_looping_gif_of_the_configured_frames(
    script: ModuleType, simulator: Simulator, room: Room, tmp_path: Path
) -> None:
    animation = room.scene_config.animation

    build = script.build_nodes_animation
    built = build(simulator, tmp_path / "built", seeded(script))

    assert built == tmp_path / "built" / "nodes.gif"
    with Image.open(built) as gif:
        assert gif.format == "GIF"
        assert gif.size == (animation.width_px, animation.height_px)
        assert gif.n_frames == animation.frame_count
        assert gif.info["loop"] == 0
        for index in range(gif.n_frames):
            gif.seek(index)
            assert gif.info["duration"] == animation.frame_duration_ms


def test_coverage_builder_draws_both_figures_from_one_analysis_of_the_file(
    small_script: ModuleType,
    small_simulator: Simulator,
    small_coverage_figures: dict[str, bytes],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    analyse = small_script.coverage_analysis
    runs = []

    def counted(study: Any, config: Any) -> Any:
        runs.append(config)
        return analyse(study, config)

    monkeypatch.setattr(small_script, "coverage_analysis", counted)

    built = small_script.build_coverage_figures(small_simulator, tmp_path / "built")

    assert built == tuple(tmp_path / "built" / name for name in COVERAGE_FILES)
    # The trials are run once for the two figures, as the file sets them.
    config = load_coverage_config(small_script.CONFIG_DIR / "coverage.yaml")
    assert runs == [config.run]
    for path in built:
        assert path.read_bytes() == small_coverage_figures[path.name], path.name


def test_diagnosis_builder_draws_both_figures_from_one_study_of_the_file(
    small_script: ModuleType,
    small_simulator: Simulator,
    small_diagnosis_figures: dict[str, bytes],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    study = small_script.diagnosis_study
    runs = []

    def counted(simulator: Simulator, settings: Any) -> Any:
        runs.append(settings.config)
        return study(simulator, settings)

    monkeypatch.setattr(small_script, "diagnosis_study", counted)

    built = small_script.build_diagnosis_figures(small_simulator, tmp_path / "built")

    assert built == tuple(tmp_path / "built" / name for name in DIAGNOSIS_FILES)
    # The data sets are drawn and the models fitted once for the two figures,
    # as the file sets them.
    assert runs == [load_diagnosis_settings(small_script.CONFIG_DIR).config]
    for path in built:
        assert path.read_bytes() == small_diagnosis_figures[path.name], path.name


@pytest.fixture
def two_runs(
    small_script: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> tuple[dict[str, bytes], dict[str, bytes], str]:
    """Return the files of two whole runs of the script and what they printed.

    The first run writes to ``first/assets`` and the second to ``second``,
    both under the temporary directory of the test.
    """
    first = run_into(small_script, monkeypatch, tmp_path / "first" / "assets")
    second = run_into(small_script, monkeypatch, tmp_path / "second")
    return first, second, capsys.readouterr().out


@pytest.mark.usefixtures("opengl")
def test_run_writes_exactly_the_registered_figures_from_the_seed_and_again_the_same(
    small_script: ModuleType,
    small_simulator: Simulator,
    small_study_figures: dict[str, bytes],
    two_runs: tuple[dict[str, bytes], dict[str, bytes], str],
    tmp_path: Path,
) -> None:
    script = small_script
    first, second, report = two_runs

    direct = [
        build(small_simulator, tmp_path / "direct", seeded(script))
        for build in script.FIGURE_BUILDERS
    ]
    assert sorted(first) == sorted(RUN_FILES)
    assert [path.name for path in direct] == list(FIGURE_FILES)
    for path in direct:
        assert first[path.name] == path.read_bytes(), path.name
    for name, drawn in small_study_figures.items():
        assert first[name] == drawn, name
    assert second == first
    assert report.count(f"{len(RUN_FILES)} figure(s) written") == 2
    for name in RUN_FILES:
        assert str(tmp_path / "second" / name) in report


def test_run_loads_the_simulator_once_and_hands_it_to_every_builder(
    small_script: ModuleType,
    simulator: Simulator,
    small_config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    loaded_from = []
    received = []
    studied = []

    def load(config_dir: Path) -> Simulator:
        loaded_from.append(config_dir)
        return simulator

    def build(given: Simulator, out_dir: Path, rng: np.random.Generator) -> Path:
        received.append((given, out_dir, rng.bit_generator.state))
        return out_dir / "nothing"

    def build_study(given: Simulator, out_dir: Path) -> tuple[Path, ...]:
        studied.append((given, out_dir))
        return (out_dir / "one", out_dir / "other")

    monkeypatch.setattr(small_script, "load_simulator", load)
    monkeypatch.setattr(small_script, "FIGURE_BUILDERS", (build, build, build))
    monkeypatch.setattr(small_script, "STUDY_BUILDERS", (build_study, build_study))
    monkeypatch.setattr(small_script, "OUT_DIR", tmp_path)

    small_script.main()

    fresh = seeded(small_script).bit_generator.state
    assert loaded_from == [small_config_dir]
    assert received == [(simulator, tmp_path, fresh)] * 3
    assert studied == [(simulator, tmp_path)] * 2


def test_no_builder_loads_a_simulator_or_a_room_of_its_own(script: ModuleType) -> None:
    for build in script.FIGURE_BUILDERS + script.STUDY_BUILDERS:
        assert not {"load_simulator", "load_room"} & set(build.__code__.co_names)
