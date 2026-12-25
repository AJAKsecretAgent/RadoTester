"""The dashboard: its wording, the machine it builds, its summary and the page.

The helper modules of ``app/`` are plain modules beside the Streamlit script,
which finds them because Streamlit puts the script's directory on the import
path; the tests do the same. The page itself is run with Streamlit's own test
harness. References are the library's functions called directly and the
numbers of the YAML files read here without the library.
"""

import importlib
import json
import logging
import re
import runpy
import sys
import threading
from collections.abc import Callable, Iterator
from dataclasses import fields, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import anthropic
import httpx2
import numpy as np
import pytest
import streamlit as st
import yaml
from streamlit.testing.v1 import AppTest

from radotester import assistant
from radotester.diagnose.model import Diagnoser, FittedModel
from radotester.diagnose.survey import node_survey, survey_features, survey_layout
from radotester.errors.faults import apply
from radotester.errors.sources import ErrorSource
from radotester.errors.state import MachineState
from radotester.montecarlo.budget import (
    BUDGET_SOURCES,
    machine_state,
    restricted_budget,
    scaled_budget,
)
from radotester.qa.checks import ball_target_offset_mm, run_suite
from radotester.qa.result import QATest
from radotester.simulation import planned_target_pose, simulate_e2e

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "app"
SCRIPT_PATH = APP_DIR / "dashboard.py"

SEED = 4
# Generous: the first run loads the simulator and the machine may be busy.
TIMEOUT_S = 240
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

FAULT_KEYS = [
    *(f"encoder_offset_joint_{joint}" for joint in range(1, 7)),
    "thermal_expansion",
    "link_length",
    "tool_offset",
    "tool_tilt",
    "stale_calibration",
    "imager_shift_one",
    "imager_shift_both",
    "imager_tilt_one",
    "imager_tilt_both",
    "registration_noise",
    "registration_bias",
]

# A registration bias of 60 mm carries the dose off the readable part of the
# films; cameras tilted by half a radian no longer see the target at all.
OFF_THE_FILMS = ("registration_bias", 60.0)
TARGET_LOST = ("imager_tilt_both", 500.0)

CLASS_KEYS = ("no_fault", *FAULT_KEYS)
# What the stand-in classifier answers to every survey, and from which
# probability of the best group it answers at all. Tool offset and tool tilt
# form its one group of classes that it confuses.
SHARES = {"tool_tilt": 0.6, "tool_offset": 0.3, "no_fault": 0.1}
TOOL_PAIR = ("tool_offset", "tool_tilt")
THRESHOLD = 0.5
# What the classifier that the app trains from the shipped configs gave when
# the page was opened and surveyed as it is (draw 0, no fault): the
# probability of "no fault", and the threshold it fell short of. Computed
# once with ``train_classifier`` on 25 December 2026; the tests train nothing.
DEFAULT_CASE_PROBABILITY = 0.9062520771481207
DEFAULT_CASE_THRESHOLD = 0.9129832228618031
# The pairs that the model card examines, by what it found, and one it does not.
SAME_IN_KIND = [TOOL_PAIR, ("imager_shift_both", "registration_bias")]
SEPARABLE = [("imager_shift_one", "imager_tilt_one")]
UNEXAMINED = ("thermal_expansion", "link_length")
MEASUREMENT_NOISE_MM = 0.1
LOWER_FRACTION = 0.2
FAKE_KEY = "fake-key-for-the-tests"
# The message of the errors that the stand-in clients raise. An error of the
# SDK can quote the request in its message, so the page may log none of it.
LEAKED_TEXT = "the question typed into the page"
PANEL_LOGGER = "assistant_panel"
DIAGNOSE = "Run a node survey and diagnose"
EXPLAIN = "Explain these results"
CONVERSATION_KEY = "assistant_conversation"


@pytest.fixture(scope="module")
def app_modules() -> Iterator[dict[str, ModuleType]]:
    """Return the helper modules of the app, imported as the script imports them.

    The folder of the app is on the import path only while the tests of this
    file run. Its modules have bare names, so they are forgotten again with
    it, and so is everything the page has cached.
    """
    names = (
        "dashboard_wording",
        "dashboard_model",
        "dashboard_views",
        "dashboard_diagnosis",
        "diagnosis_panel",
        "assistant_panel",
    )
    not_yet_imported = {path.stem for path in APP_DIR.glob("*.py")} - set(sys.modules)
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(APP_DIR))
        yield {name: importlib.import_module(name) for name in names}
    for name in not_yet_imported:
        sys.modules.pop(name, None)
    st.cache_data.clear()
    st.cache_resource.clear()


@pytest.fixture(autouse=True)
def main_module_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    """Put the main module of the test process back after every test.

    Every run of the page under ``AppTest`` goes through Streamlit's script
    runner, which installs a stand-in ``__main__`` module whose ``__file__``
    is the dashboard script, and nothing removes it afterwards. A process
    pool started by a later test would have its spawned workers run that
    script as their main module, without ``app/`` on their import path, and
    every worker would stop at the script's first import of a helper module.
    """
    monkeypatch.setitem(sys.modules, "__main__", sys.modules["__main__"])


@pytest.fixture(scope="module")
def wording(app_modules: dict[str, ModuleType]) -> ModuleType:
    return app_modules["dashboard_wording"]


@pytest.fixture(scope="module")
def model(app_modules: dict[str, ModuleType]) -> ModuleType:
    return app_modules["dashboard_model"]


@pytest.fixture(scope="module")
def views(app_modules: dict[str, ModuleType]) -> ModuleType:
    return app_modules["dashboard_views"]


@pytest.fixture(scope="module")
def bench(model: ModuleType, config_dir: Path) -> Any:
    return model.load_bench(config_dir)


@pytest.fixture(scope="module")
def diagnosis(app_modules: dict[str, ModuleType]) -> ModuleType:
    return app_modules["dashboard_diagnosis"]


@pytest.fixture(scope="module")
def panel(app_modules: dict[str, ModuleType]) -> ModuleType:
    return app_modules["diagnosis_panel"]


class FixedPipeline:
    """Stands in for a fitted pipeline: one answer, and a record of what it read."""

    def __init__(self, probabilities: np.ndarray) -> None:
        self.classes_ = np.arange(len(probabilities))
        self.probabilities = probabilities
        self.read: list[np.ndarray] = []

    def predict_proba(self, features_mm: np.ndarray) -> np.ndarray:
        """Record the rows read and return the fixed probabilities for each."""
        self.read.append(np.array(features_mm))
        return np.tile(self.probabilities, (len(features_mm), 1))


def fake_classifier(
    diagnosis: ModuleType,
    threshold: float,
    columns: np.ndarray | None = None,
    shares: dict[str, float] | None = None,
    confused: tuple[str, str] = TOOL_PAIR,
) -> Any:
    """Return a classifier that answers ``shares`` whatever the survey.

    Without ``shares`` it answers ``SHARES``; the two classes ``confused``
    form its one group.
    """
    answered = SHARES if shares is None else shares
    probabilities = np.array([answered.get(key, 0.0) for key in CLASS_KEYS])
    pair = tuple(sorted(CLASS_KEYS.index(key) for key in confused))
    alone = tuple((k,) for k in range(len(CLASS_KEYS)) if k not in pair)
    read = np.arange(1) if columns is None else columns
    fitted = FittedModel(FixedPipeline(probabilities), read, len(CLASS_KEYS))
    diagnoser = Diagnoser(fitted, CLASS_KEYS, CLASS_KEYS, (*alone, pair), threshold)
    return diagnosis.SurveyClassifier(diagnoser, MEASUREMENT_NOISE_MM, LOWER_FRACTION)


def use_classifier(
    panel: ModuleType, monkeypatch: pytest.MonkeyPatch, classifier: Any
) -> list[Path]:
    """Make the page get ``classifier`` instead of training one; return the calls."""
    calls: list[Path] = []

    def train(_simulator: Any, config_dir: Path) -> Any:
        calls.append(config_dir)
        return classifier

    monkeypatch.setattr(panel, "train_classifier", train)
    panel.trained_classifier.clear()
    return calls


@pytest.fixture(autouse=True)
def offline_panels(
    panel: ModuleType, diagnosis: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Keep every test off the classifier's training, the real key and the network.

    A test that needs a client puts its own in place with ``use_assistant``.
    The panel turns an error of the assistant into a sentence on the page, so
    an attempt to make any other client is also counted and fails the test
    afterwards.
    """
    attempts: list[str] = []

    def no_client(api_key: str) -> Any:
        attempts.append(api_key)
        raise AssertionError("no client may be made in this test")

    monkeypatch.setattr(assistant, "resolve_api_key", lambda _root: None)
    monkeypatch.setattr(assistant, "make_client", no_client)
    use_classifier(panel, monkeypatch, fake_classifier(diagnosis, THRESHOLD))
    yield
    panel.trained_classifier.clear()
    assert not attempts


@pytest.fixture
def fresh_results() -> Iterator[None]:
    """Empty the page's cache of results around a test that replaces a function."""
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def state_arrays(state: MachineState) -> list[np.ndarray]:
    assert state.arm_at_calibration is not None
    parts = (state.arm, state.arm_at_calibration, state.imaging)
    return [
        np.asarray(getattr(part, field.name), dtype=float)
        for part in parts
        for field in fields(part)
    ]


def assert_same_state(actual: MachineState, expected: MachineState) -> None:
    for got, wanted in zip(state_arrays(actual), state_arrays(expected), strict=True):
        np.testing.assert_array_equal(got, wanted)


def with_fault(model: ModuleType, key: str, magnitude: float) -> Any:
    return replace(
        model.nominal_settings(SEED), fault_key=key, fault_magnitude=magnitude
    )


def test_every_error_source_has_a_plain_label_and_a_tooltip_with_its_nominal_values(
    wording: ModuleType, bench: Any, config_dir: Path
) -> None:
    assert set(wording.SOURCE_WORDING) == set(ErrorSource)
    assert set(wording.BUDGET_WORDING) == set(BUDGET_SOURCES)
    labels = [wording.SOURCE_WORDING[source].label for source in ErrorSource]
    assert len(set(labels)) == len(ErrorSource)

    tooltips = {
        source: wording.source_tooltip(bench.budget, source) for source in ErrorSource
    }
    for source in ErrorSource:
        assert wording.SOURCE_WORDING[source].tooltip in tooltips[source]
        assert "nominal standard deviation" in tooltips[source]
    written = yaml.safe_load((config_dir / "errors.yaml").read_text())
    joint_mrad = written["encoder_offset"]["joint_mrad"]
    noise_px = written["detector_noise"]["noise_px"]
    assert f"{joint_mrad:g} mrad" in tooltips[ErrorSource.ENCODER_OFFSET]
    assert f"{noise_px:g} px" in tooltips[ErrorSource.DETECTOR_NOISE]
    twist_mrad = written["link_geometry"]["twist_mrad"]
    assert f"twist of each link {twist_mrad:g} mrad" in wording.nominal_values(
        bench.budget, ErrorSource.LINK_GEOMETRY
    )


def test_every_fault_of_the_catalogue_has_a_plain_label_and_a_tooltip(
    wording: ModuleType, bench: Any
) -> None:
    assert [fault.key for fault in bench.faults] == FAULT_KEYS
    assert set(wording.FAULT_WORDING) == set(FAULT_KEYS)
    worded = [wording.fault_wording(fault) for fault in bench.faults]

    assert len({entry.label for entry in worded}) == len(FAULT_KEYS)
    for fault, entry in zip(bench.faults, worded, strict=True):
        assert entry.label != fault.label
        assert f"Technical term: {fault.label}." in entry.tooltip
        assert wording.FAULT_UNIT_WORDING[fault.unit] in entry.tooltip
        assert f"up to {fault.max_magnitude:g}." in entry.tooltip
    for key in ("tool_offset", "tool_tilt"):
        assert wording.TOOL_ROLL_NOTE in wording.FAULT_WORDING[key].tooltip


def test_every_qa_test_has_a_plain_label_and_its_interval_in_words(
    wording: ModuleType,
) -> None:
    assert set(wording.TEST_WORDING) == set(QATest)
    labels = [wording.TEST_WORDING[test].label for test in QATest]
    assert len(set(labels)) == len(QATest)
    assert wording.interval_text(1.0) == "every day"
    assert wording.interval_text(91.0) == "every 91 days"


def test_state_from_the_sliders_is_machine_state_at_the_scaled_budget(
    model: ModuleType, bench: Any
) -> None:
    doubled = replace(model.nominal_settings(SEED), scales=(2.0,) * len(ErrorSource))
    sample = model.drawn_sample(bench.simulator, SEED)

    tried = model.trial(bench, doubled)

    expected = machine_state(
        sample, scaled_budget(bench.budget, 2.0), tuple(ErrorSource)
    )
    assert_same_state(tried.state, expected)
    assert tried.noise.delivery is not tried.noise.ball_target
    np.testing.assert_array_equal(tried.noise.delivery.detector, sample.noise.detector)
    other = model.drawn_sample(bench.simulator, SEED + 1)
    assert not np.array_equal(other.encoder_offset, sample.encoder_offset)


def test_each_slider_scales_its_own_source_and_zero_switches_it_off(
    model: ModuleType, bench: Any
) -> None:
    sample = model.drawn_sample(bench.simulator, SEED)
    for index, source in enumerate(ErrorSource):
        scales = [1.0] * len(ErrorSource)
        scales[index] = 0.0
        settings = replace(model.nominal_settings(SEED), scales=tuple(scales))

        state = model.trial(bench, settings).state

        others = [other for other in ErrorSource if other is not source]
        assert_same_state(state, machine_state(sample, bench.budget, others))

    tripled = model.slider_budget(bench.budget, (3.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0))
    only_encoders = restricted_budget(bench.budget, [ErrorSource.ENCODER_OFFSET])
    assert tripled.encoder_offset_rad == 3.0 * only_encoders.encoder_offset_rad
    assert tripled.link_length_mm == bench.budget.link_length_mm


def test_settings_need_one_scale_per_source_and_none_negative(
    model: ModuleType,
) -> None:
    nominal = model.nominal_settings(SEED)
    assert nominal.scales == (1.0,) * len(ErrorSource)
    assert hash(nominal) == hash(model.nominal_settings(SEED))
    with pytest.raises(ValueError, match="scales"):
        replace(nominal, scales=(1.0,) * (len(ErrorSource) - 1))
    with pytest.raises(ValueError, match="scales"):
        replace(nominal, scales=(-1.0,) + (1.0,) * (len(ErrorSource) - 1))


def test_fault_is_added_to_the_slider_state_with_the_direction_of_the_seed(
    model: ModuleType, bench: Any
) -> None:
    base = model.trial(bench, model.nominal_settings(SEED)).state
    fault = model.fault_of(bench.faults, "registration_bias")

    small = model.trial(bench, with_fault(model, fault.key, 1.0)).state
    large = model.trial(bench, with_fault(model, fault.key, 2.0)).state

    expected = apply(fault, base, 1.0, model.seed_streams(SEED)["fault"])
    assert_same_state(small, expected)
    bias_mm = small.imaging.registration_bias_mm
    assert np.linalg.norm(bias_mm) == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(
        large.imaging.registration_bias_mm, 2.0 * bias_mm, atol=1e-12
    )
    assert_same_state(model.trial(bench, with_fault(model, fault.key, 0.0)).state, base)
    with pytest.raises(KeyError):
        model.trial(bench, with_fault(model, "no_such_fault", 1.0))


def test_summary_is_json_serialisable_and_complete(
    model: ModuleType, wording: ModuleType, bench: Any, config_dir: Path
) -> None:
    settings = replace(
        with_fault(model, "tool_offset", 1.5),
        scales=(0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0),
    )
    summary = model.results_summary(bench, settings, model.evaluate(bench, settings))

    assert json.loads(json.dumps(summary, allow_nan=False)) == summary
    assert set(summary) == {"about", "settings", "end_to_end", "qa"}
    assert summary["about"] == wording.DISCLAIMER
    chosen = summary["settings"]
    assert chosen["seed"] == SEED
    assert [entry["source"] for entry in chosen["error_sources"]] == list(ErrorSource)
    assert [entry["scale"] for entry in chosen["error_sources"]] == list(
        settings.scales
    )
    assert all(entry["label"] and entry["nominal"] for entry in chosen["error_sources"])
    assert chosen["fault"] == {
        "key": "tool_offset",
        "label": wording.FAULT_WORDING["tool_offset"].label,
        "technical": "tool offset",
        "explanation": wording.fault_wording(
            model.fault_of(bench.faults, "tool_offset")
        ).tooltip,
        "magnitude": 1.5,
        "unit": "mm",
        "max_magnitude": 2.0,
        "source": "tool_pose",
    }
    assert set(summary["end_to_end"]) == {
        "readable",
        "offset_mm",
        "total_mm",
        "tolerance_mm",
        "passed",
        "blur_mm",
        "planned_blur_mm",
        "blur_levels",
        "problem",
    }
    written = yaml.safe_load((config_dir / "qa_tolerances.yaml").read_text())
    assert (
        summary["end_to_end"]["tolerance_mm"] == written["end_to_end"]["tolerance_mm"]
    )
    assert [test["test"] for test in summary["qa"]] == list(QATest)
    for test in summary["qa"]:
        assert test["label"] == wording.TEST_WORDING[QATest(test["test"])].label
        assert test["interval_days"] == written[test["test"]]["interval_days"]
        assert test["interval"] == wording.interval_text(test["interval_days"])

    without_fault = model.nominal_settings(SEED)
    plain = model.results_summary(
        bench, without_fault, model.evaluate(bench, without_fault)
    )
    assert plain["settings"]["fault"] is None


def test_summary_holds_the_end_to_end_result_and_the_suite_of_the_same_machine(
    model: ModuleType, bench: Any
) -> None:
    settings = with_fault(model, "registration_bias", 1.5)
    evaluation = model.evaluate(bench, settings)
    summary = model.results_summary(bench, settings, evaluation)
    state, noise = evaluation.trial.state, evaluation.trial.noise
    program = bench.program

    e2e = simulate_e2e(bench.simulator, state, noise.delivery, planned_target_pose())
    reference = MachineState.nominal(len(bench.simulator.room.imaging.cameras))
    baseline = ball_target_offset_mm(program, reference, noise.ball_target)
    suite = run_suite(program, state, noise, baseline)

    headline = summary["end_to_end"]
    assert headline["total_mm"] == e2e.total_mm
    assert headline["offset_mm"] == e2e.offset_mm.tolist()
    assert headline["blur_mm"] == e2e.penumbra_mm
    assert headline["readable"] is True
    # A registration bias of 1.5 mm displaces the whole dose by about 1.5 mm.
    assert headline["total_mm"] == pytest.approx(1.5, abs=0.4)
    assert headline["passed"] is False
    assert headline["planned_blur_mm"] == pytest.approx(headline["blur_mm"], abs=0.1)
    limits = model.qa_limits(program.config)
    for test, result in zip(summary["qa"], suite, strict=True):
        assert (test["value"], test["passed"]) == (result.value, result.passed)
        assert (test["tolerance"], test["unit"]) == (result.tolerance, result.unit)
        assert limits[result.test] == (result.tolerance, result.unit)
        assert test["within_preferred"] == result.within_preferred
        assert test["rms_mm"] == result.rms_mm
        assert test["readable"] is True
        assert test["problem"] is None
    assert summary["qa"][1]["value"] == headline["total_mm"]


@pytest.mark.parametrize(
    ("fault", "has_films", "unreadable"),
    [
        (OFF_THE_FILMS, True, {QATest.END_TO_END}),
        (
            TARGET_LOST,
            False,
            {QATest.BALL_TARGET, QATest.END_TO_END, QATest.DELIVERY_QA},
        ),
    ],
)
def test_a_delivery_that_cannot_be_read_is_recorded_and_never_raised(
    model: ModuleType,
    bench: Any,
    fault: tuple[str, float],
    has_films: bool,
    unreadable: set[QATest],
) -> None:
    settings = with_fault(model, *fault)

    evaluation = model.evaluate(bench, settings)
    summary = model.results_summary(bench, settings, evaluation)

    assert (evaluation.films is not None) == has_films
    assert evaluation.e2e is None
    headline = summary["end_to_end"]
    assert (headline["readable"], headline["passed"]) == (False, False)
    assert headline["total_mm"] is None
    assert headline["problem"]
    assert [reading.test for reading in evaluation.qa] == list(QATest)
    for reading, test in zip(evaluation.qa, summary["qa"], strict=True):
        lost = reading.test in unreadable
        assert (reading.result is None) == lost
        assert bool(reading.problem) == lost
        assert test["readable"] == (not lost)
        if lost:
            assert (test["value"], test["passed"]) == (None, False)
            assert (
                test["tolerance"]
                == model.qa_limits(bench.program.config)[reading.test][0]
            )
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary


def test_dose_picture_holds_the_plan_beside_the_delivery_on_each_film(
    model: ModuleType, views: ModuleType, bench: Any
) -> None:
    evaluation = model.evaluate(bench, model.nominal_settings(SEED))
    simulator = bench.simulator

    figure = views.dose_comparison(simulator, evaluation.films, bench.film_tick_step_mm)
    picture = views.figure_png(figure)

    titles = [axes.get_title(loc="left") for axes in figure.axes]
    assert titles[:4] == [
        "Planned: axial film",
        "Planned: sagittal film",
        "Delivered: axial film",
        "Delivered: sagittal film",
    ]
    assert len(figure.axes) == 5
    delivered = figure.axes[2].get_images()[0].get_array()
    np.testing.assert_allclose(
        np.asarray(delivered), evaluation.films[0] / simulator.planned_max
    )
    assert picture.startswith(PNG_SIGNATURE)
    assert picture == views.figure_png(
        views.dose_comparison(simulator, evaluation.films, bench.film_tick_step_mm)
    )
    assert views.DOSE_FIGURE_SIZE_PX[0] <= views.WIDEST_PICTURE_PX

    off_the_films = model.evaluate(bench, with_fault(model, *OFF_THE_FILMS))
    with pytest.raises(ValueError, match="edge of the film"):
        views.dose_comparison(simulator, off_the_films.films, bench.film_tick_step_mm)


def test_room_picture_is_no_wider_than_the_page_shows_and_keeps_its_aspect(
    views: ModuleType, bench: Any
) -> None:
    config = bench.simulator.room.scene_config
    shown = views.picture_config(config)

    assert shown.image.width_px == min(config.image.width_px, views.WIDEST_PICTURE_PX)
    assert shown.image.height_px / shown.image.width_px == pytest.approx(
        config.image.height_px / config.image.width_px, abs=1e-3
    )
    assert shown.camera == config.camera
    assert shown.image.antialias_samples == config.image.antialias_samples
    pixels = np.zeros((2, 3, 3), dtype=np.uint8)
    assert views.png_bytes(pixels).startswith(PNG_SIGNATURE)


@pytest.mark.usefixtures("opengl")
def test_room_is_rendered_off_the_main_thread(views: ModuleType, bench: Any) -> None:
    room = bench.simulator.room
    rendered: list[bytes] = []
    worker = threading.Thread(
        target=lambda: rendered.append(
            views.scene_png(room, room.scene_config.posed_node)
        )
    )
    worker.start()
    worker.join()

    assert threading.current_thread() is threading.main_thread()
    assert len(rendered) == 1
    assert rendered[0].startswith(PNG_SIGNATURE)


def run_app() -> AppTest:
    return AppTest.from_file(str(SCRIPT_PATH), default_timeout=TIMEOUT_S).run()


def press(app: AppTest, label: str) -> AppTest:
    button = next(button for button in app.button if button.label == label)
    return button.click().run()


def shown_settings(app: AppTest, model: ModuleType) -> Any:
    """Return the settings that the inputs of the page hold."""
    scales = tuple(
        app.slider(key=f"scale_{source.value}").value for source in ErrorSource
    )
    fault = app.selectbox(key="fault").value
    if fault == "none":
        return model.Settings(scales, app.number_input(key="seed").value, None, 0.0)
    magnitude = app.slider(key=f"fault_magnitude_{fault}").value
    return model.Settings(scales, app.number_input(key="seed").value, fault, magnitude)


def expected_headline(model: ModuleType, bench: Any, settings: Any) -> str:
    return f"{model.evaluate(bench, settings).e2e.total_mm:.2f} mm"


def walk_through(model: ModuleType, bench: Any) -> list[str]:
    """Open the page, move one slider, inject one fault; return the headlines."""
    app = run_app()
    headlines = []
    for change in (
        lambda: app,
        lambda: app.slider(key="scale_tool_pose").set_value(4.0).run(),
        lambda: app.selectbox(key="fault").set_value("registration_bias").run(),
    ):
        change()
        assert not app.exception
        assert app.metric[0].value == expected_headline(
            model, bench, shown_settings(app, model)
        )
        headlines.append(app.metric[0].value)
    assert shown_settings(app, model).fault_key == "registration_bias"
    assert shown_settings(app, model).scales[2] == 4.0
    return headlines


def test_page_shows_the_headline_of_its_inputs_after_a_slider_and_a_fault(
    model: ModuleType, wording: ModuleType, bench: Any, config_dir: Path
) -> None:
    headlines = walk_through(model, bench)

    assert len(set(headlines)) == len(headlines)

    app = run_app()
    written = yaml.safe_load((config_dir / "qa_tolerances.yaml").read_text())
    tolerance_mm = written["end_to_end"]["tolerance_mm"]
    assert shown_settings(app, model) == model.nominal_settings(0)
    assert f"less than {tolerance_mm:g} mm" in app.success[0].value
    assert "Not clinical software" in app.sidebar.warning[0].value
    assert [slider.max for slider in app.sidebar.slider] == [model.MAX_SCALE] * len(
        ErrorSource
    )
    assert len(app.sidebar.slider) == len(ErrorSource)
    assert app.selectbox(key="fault").options == [
        "No fault: normal working order",
        *(wording.fault_wording(fault).label for fault in bench.faults),
    ]
    shown = [text.value for text in app.markdown]
    assert "**5 of 5** checks pass on this machine." in shown
    assert sum(value == ":green-badge[Pass]" for value in shown) == len(QATest)
    assert not app.info
    assert not app.get("vega_lite_chart")
    assert "No survey has been run" in " ".join(note.value for note in app.caption)


def test_page_runs_the_same_when_driven_from_a_worker_thread(
    model: ModuleType, bench: Any
) -> None:
    outcome: dict[str, Any] = {}

    def drive() -> None:
        try:
            outcome["headlines"] = walk_through(model, bench)
        except BaseException as error:
            outcome["error"] = error

    worker = threading.Thread(target=drive)
    worker.start()
    worker.join()

    assert "error" not in outcome, outcome.get("error")
    assert len(set(outcome["headlines"])) == len(outcome["headlines"])


def test_main_module_of_the_test_process_is_put_back_after_the_page_has_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = sys.modules["__main__"]

    run_app()
    monkeypatch.undo()

    assert sys.modules["__main__"] is before


def test_fault_slider_is_in_the_unit_of_the_fault_up_to_its_largest_magnitude(
    model: ModuleType, bench: Any
) -> None:
    app = run_app()
    app.selectbox(key="fault").set_value("thermal_expansion").run()

    slider = app.slider(key="fault_magnitude_thermal_expansion")
    fault = model.fault_of(bench.faults, "thermal_expansion")
    assert not app.exception
    assert slider.label == "Size of the fault (K)"
    assert (slider.min, slider.max) == (0.0, fault.max_magnitude)
    assert 0.0 < slider.value <= fault.max_magnitude


def test_new_random_draw_changes_the_machine_and_reset_puts_everything_back(
    model: ModuleType, bench: Any
) -> None:
    app = run_app()
    first = app.metric[0].value
    app.slider(key="scale_camera_shift").set_value(3.0).run()
    app.selectbox(key="fault").set_value("tool_tilt").run()
    app.slider(key="node").set_value(3).run()

    press(app, "New random draw")
    rerolled = shown_settings(app, model)
    assert rerolled.seed == 1
    assert app.metric[0].value == expected_headline(model, bench, rerolled)

    press(app, "Reset everything")
    assert not app.exception
    assert shown_settings(app, model) == model.nominal_settings(0)
    assert app.metric[0].value == first
    assert app.slider(key="node").value == bench.simulator.room.scene_config.posed_node


@pytest.mark.usefixtures("fresh_results")
def test_page_says_in_plain_words_when_the_dose_cannot_be_read(
    model: ModuleType, bench: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    unreadable = model.evaluate(bench, with_fault(model, *OFF_THE_FILMS))
    monkeypatch.setattr(model, "evaluate", lambda _bench, _settings: unreadable)

    app = run_app()

    assert not app.exception
    assert app.metric[0].value == "not readable"
    assert len(app.metric) == 1
    assert any("nothing to measure" in error.value for error in app.error)
    assert any("cannot be drawn" in warning.value for warning in app.warning)
    shown = [text.value for text in app.markdown]
    assert shown.count("not readable") == 1
    assert shown.count(":red-badge[Fail]") == 3


@pytest.mark.usefixtures("fresh_results")
def test_page_turns_an_error_of_the_simulator_into_a_plain_message(
    model: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(_bench: Any, _settings: Any) -> Any:
        raise ValueError("fiducial 0 is imaged off the detector")

    monkeypatch.setattr(model, "evaluate", refuse)

    app = run_app()

    assert not app.exception
    assert any("outside what the simulator can compute" in e.value for e in app.error)
    assert any("fiducial 0 is imaged off" in note.value for note in app.caption)
    assert len(app.sidebar.slider) == len(ErrorSource)


@pytest.mark.usefixtures("fresh_results")
def test_page_shows_the_stored_picture_when_the_room_cannot_be_rendered(
    views: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_renderer(_room: Any, _node: int) -> bytes:
        raise RuntimeError("no OpenGL context")

    monkeypatch.setattr(views, "scene_png", no_renderer)

    app = run_app()

    assert not app.exception
    assert any("Live 3D is not available" in note.value for note in app.info)
    assert app.metric[0].value.endswith(" mm")


def panel_inputs(model: ModuleType, bench: Any, settings: Any) -> Any:
    """Return what the page hands to its two panels for ``settings``."""
    evaluation = model.evaluate(bench, settings)
    results = model.results_summary(bench, settings, evaluation)
    tried = evaluation.trial
    return model.PanelInputs(
        bench.simulator, settings, tried.state, tried.noise, results
    )


def test_survey_of_the_page_is_the_node_survey_of_its_machine_with_its_own_noise(
    model: ModuleType, diagnosis: ModuleType, bench: Any
) -> None:
    simulator = bench.simulator
    every_column = np.arange(survey_layout(simulator.room).size)
    classifier = fake_classifier(diagnosis, THRESHOLD, every_column)
    inputs = panel_inputs(model, bench, with_fault(model, "tool_offset", 1.5))

    answer = diagnosis.survey_diagnosis(classifier, inputs)

    rng = model.seed_streams(SEED)["survey"]
    noise = simulator.draw_noise(rng)
    survey = node_survey(simulator.room, inputs.state, noise, MEASUREMENT_NOISE_MM, rng)
    (read,) = classifier.diagnoser.pipeline.read
    np.testing.assert_array_equal(read, survey_features(survey)[None, :])
    assert answer.keys[:3] == ("tool_tilt", "tool_offset", "no_fault")
    assert not np.array_equal(noise.detector, inputs.noise.delivery.detector)
    assert not np.array_equal(noise.detector, inputs.noise.ball_target.detector)


def test_diagnosis_summary_puts_the_ranked_answer_beside_what_was_injected(
    model: ModuleType, wording: ModuleType, diagnosis: ModuleType, bench: Any
) -> None:
    classifier = fake_classifier(diagnosis, THRESHOLD)
    inputs = panel_inputs(model, bench, with_fault(model, "tool_offset", 1.5))
    answer = diagnosis.survey_diagnosis(classifier, inputs)

    summary = diagnosis.diagnosis_summary(
        classifier, answer, inputs.results["settings"]
    )

    offset = wording.FAULT_WORDING["tool_offset"].label
    assert json.loads(json.dumps(summary, allow_nan=False)) == summary
    assert summary["about"] == diagnosis.DIAGNOSIS_NOTE
    assert len(summary["ranked"]) == diagnosis.RANKED_COUNT
    assert [entry["key"] for entry in summary["ranked"]][:3] == [
        "tool_tilt",
        "tool_offset",
        "no_fault",
    ]
    assert [entry["probability"] for entry in summary["ranked"]] == [
        0.6,
        0.3,
        0.1,
        0.0,
        0.0,
    ]
    assert summary["ranked"][0]["label"] == wording.FAULT_WORDING["tool_tilt"].label
    assert summary["ranked"][2]["label"] == wording.NO_FAULT_WORDING.label
    assert summary["confused_with"] == [
        {"key": "tool_offset", "label": offset, "technical": "tool_offset"}
    ]
    assert summary["group_probability"] == pytest.approx(0.9)
    assert (summary["abstains"], summary["answer_threshold"]) == (False, THRESHOLD)
    assert summary["injected"]["key"] == "tool_offset"
    assert summary["verdict"] == "same_group"
    assert summary["within_training_range"] is True
    assert diagnosis.with_diagnosis(inputs.results, summary) == {
        **inputs.results,
        "diagnosis": summary,
    }
    assert diagnosis.with_diagnosis(inputs.results, None)["diagnosis"] is None
    assert "diagnosis" not in inputs.results


@pytest.mark.parametrize(
    "case",
    [
        (("tool_tilt", 1.0), THRESHOLD, "tool_tilt", "right"),
        (("tool_offset", 1.0), THRESHOLD, "tool_offset", "same_group"),
        (("link_length", 1.0), THRESHOLD, "link_length", "wrong"),
        (None, THRESHOLD, "no_fault", "wrong"),
        (("tool_tilt", 0.0), THRESHOLD, "no_fault", "wrong"),
        (("tool_tilt", 1.0), 0.95, "tool_tilt", "no_answer"),
    ],
)
def test_verdict_compares_the_answer_with_the_class_the_sidebar_stands_for(
    model: ModuleType,
    diagnosis: ModuleType,
    bench: Any,
    case: tuple[tuple[str, float] | None, float, str, str],
) -> None:
    fault, threshold, injected, expected = case
    settings = model.nominal_settings(SEED)
    if fault is not None:
        settings = with_fault(model, *fault)
    chosen = model.settings_summary(bench, settings)
    classifier = fake_classifier(diagnosis, threshold)
    answer = diagnosis.survey_diagnosis(
        classifier, panel_inputs(model, bench, settings)
    )

    assert diagnosis.injected_class(chosen) == injected
    assert diagnosis.verdict(answer, injected) is diagnosis.Verdict(expected)
    assert answer.abstains == (expected == "no_answer")


def test_classifier_is_marked_untested_outside_the_machines_it_was_trained_on(
    model: ModuleType, diagnosis: ModuleType, bench: Any
) -> None:
    classifier = fake_classifier(diagnosis, THRESHOLD)
    largest = model.fault_of(bench.faults, "link_length").max_magnitude
    nominal = model.nominal_settings(SEED)
    cases = {
        True: [
            nominal,
            with_fault(model, "link_length", largest),
            with_fault(model, "link_length", LOWER_FRACTION * largest),
            with_fault(model, "link_length", 0.0),
        ],
        False: [
            with_fault(model, "link_length", 0.5 * LOWER_FRACTION * largest),
            replace(nominal, scales=(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.25)),
            replace(nominal, scales=(0.0,) + (1.0,) * (len(ErrorSource) - 1)),
        ],
    }
    for expected, group in cases.items():
        for settings in group:
            chosen = model.settings_summary(bench, settings)
            assert diagnosis.within_training(classifier, chosen) is expected


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
def test_classifier_of_the_page_is_trained_with_the_files_of_its_config_folder(
    model: ModuleType,
    diagnosis: ModuleType,
    bench: Any,
    config_dir: Path,
    tmp_path: Path,
) -> None:
    for name in ("errors.yaml", "faults.yaml"):
        (tmp_path / name).write_text((config_dir / name).read_text())
    written = yaml.safe_load((config_dir / "diagnosis.yaml").read_text())
    written["survey"]["measurement_noise_mm"] = 0.25
    written["data"]["worker_count"] = 1
    written["data"]["interactive"] = {
        "train_per_class": 6,
        "validation_per_class": 3,
        "test_per_class": 1,
    }
    written["model"]["candidates"] = [{"hidden_layer_sizes": [8], "alpha": 1.0e-4}]
    written["model"]["selected"] = 0
    written["model"]["max_iter"] = 20
    (tmp_path / "diagnosis.yaml").write_text(yaml.safe_dump(written))

    classifier = diagnosis.train_classifier(bench.simulator, tmp_path)

    assert classifier.measurement_noise_mm == 0.25
    assert classifier.lower_fraction == written["data"]["lower_fraction"]
    assert classifier.diagnoser.class_keys == CLASS_KEYS
    assert classifier.diagnoser.pipeline[-1].hidden_layer_sizes == (8,)
    answer = diagnosis.survey_diagnosis(
        classifier, panel_inputs(model, bench, model.nominal_settings(SEED))
    )
    assert sorted(answer.keys) == sorted(CLASS_KEYS)
    assert sum(answer.probabilities) == pytest.approx(1.0)


def test_probability_chart_keeps_the_ranking_on_an_axis_from_0_to_100_per_cent(
    panel: ModuleType,
) -> None:
    ranked = [
        {"label": "Second in the alphabet", "probability": 0.7},
        {"label": "First in the alphabet", "probability": 0.2},
    ]

    spec = panel.probability_chart(ranked, "#123456").to_dict()

    (rows,) = spec["datasets"].values()
    assert rows == [
        {"cause": "Second in the alphabet", "probability": 0.7},
        {"cause": "First in the alphabet", "probability": 0.2},
    ]
    bars, numbers = spec["layer"]
    assert (bars["mark"]["type"], numbers["mark"]["type"]) == ("bar", "text")
    across, down = bars["encoding"]["x"], bars["encoding"]["y"]
    assert (across["field"], across["type"]) == ("probability", "quantitative")
    assert (down["field"], down["type"]) == ("cause", "nominal")
    assert down["sort"] is None
    low, high = across["scale"]["domain"]
    assert low == 0.0
    assert 1.0 <= high <= 1.2
    assert across["axis"]["values"][-1] == 1.0
    assert numbers["encoding"]["text"]["field"] == "probability"
    assert numbers["mark"]["color"] == "#123456"
    assert spec["height"] == {"step": panel.ROW_HEIGHT_PX}


def shown_text(app: AppTest) -> list[str]:
    return [text.value for text in app.markdown]


def test_diagnosis_panel_shows_the_top_class_beside_what_was_injected(
    wording: ModuleType,
    diagnosis: ModuleType,
    panel: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trained = use_classifier(panel, monkeypatch, fake_classifier(diagnosis, THRESHOLD))
    tilt, offset = (
        wording.FAULT_WORDING[key].label for key in ("tool_tilt", "tool_offset")
    )
    app = run_app()
    app.selectbox(key="fault").set_value("tool_offset").run()
    assert not app.get("vega_lite_chart")

    press(app, DIAGNOSE)

    assert not app.exception
    size = app.slider(key="fault_magnitude_tool_offset").value
    assert f"**{tilt}**  \nprobability 60%" in shown_text(app)
    assert f"**{offset}**  \nsize {size:g} mm" in shown_text(app)
    assert ":orange-badge[Right group]" in shown_text(app)
    (note,) = app.info
    assert f"A node survey cannot tell the answer apart from: **{offset}**" in (
        note.value
    )
    assert "probability of 90%" in note.value
    assert "limit of the survey and not of the classifier" in note.value
    assert len(app.get("vega_lite_chart")) == 1
    ranked = app.session_state[panel.DIAGNOSIS_KEY]["summary"]["ranked"]
    assert [entry["label"] for entry in ranked[:2]] == [tilt, offset]
    notes = " ".join(note.value for note in app.caption)
    assert "trained and tested on simulated data only" in notes
    assert "docs/model_card.md" in notes
    assert panel.SMALLER_MODEL_NOTE in notes
    assert "about two thirds" in panel.SMALLER_MODEL_NOTE
    assert "untested here" not in notes

    app.slider(key="scale_tool_pose").set_value(4.0).run()
    assert not app.get("vega_lite_chart")
    assert "No survey has been run" in " ".join(note.value for note in app.caption)
    press(app, DIAGNOSE)
    assert ":orange-badge[Right group]" in shown_text(app)
    assert "untested here" in " ".join(note.value for note in app.caption)
    run_app()
    assert len(trained) == 1
    assert trained[0].name == "configs"


def test_diagnosis_panel_names_candidates_and_the_next_step_instead_of_guessing(
    wording: ModuleType,
    diagnosis: ModuleType,
    panel: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    use_classifier(panel, monkeypatch, fake_classifier(diagnosis, 0.95))
    labels = (
        wording.FAULT_WORDING["tool_tilt"].label,
        wording.FAULT_WORDING["tool_offset"].label,
        wording.NO_FAULT_WORDING.label,
    )
    app = run_app()

    press(app, DIAGNOSE)

    assert not app.exception
    (warning,) = [note for note in app.warning if panel.NOT_CONFIDENT in note.value]
    assert panel.NOT_CONFIDENT == "Not confident enough to name a fault."
    assert "repeat the survey" in warning.value
    assert "routine checks that tell the candidates below apart" in warning.value
    assert "nodes" not in warning.value
    assert "has a probability of 90.0%, below the 95.0% the classifier" in (
        warning.value
    )
    assert len(labels) == panel.CANDIDATE_COUNT
    assert "Most likely candidates:" in shown_text(app)
    assert (
        f"1. **{labels[0]}** (60.0%)\n2. **{labels[1]}** (30.0%)\n"
        f"3. **{labels[2]}** (10.0%)"
    ) in shown_text(app)
    notes = " ".join(note.value for note in app.caption)
    assert "always comes out the same" in notes
    assert not any("probability 60%" in text for text in shown_text(app))
    assert ":gray-badge[No answer]" in shown_text(app)
    assert not app.info
    assert len(app.get("vega_lite_chart")) == 1


def test_default_page_shows_a_probability_and_a_threshold_that_read_differently(
    diagnosis: ModuleType, panel: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    shares = {
        "no_fault": DEFAULT_CASE_PROBABILITY,
        "registration_noise": 1.0 - DEFAULT_CASE_PROBABILITY,
    }
    classifier = fake_classifier(diagnosis, DEFAULT_CASE_THRESHOLD, shares=shares)
    use_classifier(panel, monkeypatch, classifier)
    app = run_app()

    press(app, DIAGNOSE)

    assert not app.exception
    (warning,) = [note for note in app.warning if panel.NOT_CONFIDENT in note.value]
    reached, needed = re.findall(r"[0-9.]+%", warning.value)
    assert (reached, needed) == ("90.6%", "91.3%")
    assert reached != needed
    candidates = next(text for text in shown_text(app) if text.startswith("1. **"))
    assert "(90.6%)" in candidates
    # Rounded to whole per cent, as the page once did, the two read alike.
    assert f"{DEFAULT_CASE_PROBABILITY:.0%}" == f"{DEFAULT_CASE_THRESHOLD:.0%}"
    assert ":gray-badge[No answer]" in shown_text(app)


@pytest.mark.parametrize(
    ("probability", "threshold", "expected"),
    [
        (DEFAULT_CASE_PROBABILITY, DEFAULT_CASE_THRESHOLD, ("90.6%", "91.3%")),
        (0.9, 0.95, ("90.0%", "95.0%")),
        (0.9126, 0.913, ("91.26%", "91.30%")),
        (0.912999, 0.913, ("91.2999%", "91.3000%")),
        (0.913, 0.913, ("91.300000%", "91.300000%")),
    ],
)
def test_compared_per_cent_takes_the_decimals_that_tell_the_two_values_apart(
    panel: ModuleType, probability: float, threshold: float, expected: tuple[str, str]
) -> None:
    assert panel.compared_per_cent(probability, threshold) == expected
    assert (panel.COMPARED_DECIMALS, panel.MOST_COMPARED_DECIMALS) == (1, 6)


@pytest.fixture
def note_of(
    model: ModuleType, diagnosis: ModuleType, panel: ModuleType, bench: Any
) -> Callable[[tuple[str, str], float], str | None]:
    """Return a function that gives the note of the page for a confused pair.

    It takes the pair and the threshold of a stand-in classifier that gives
    the first fault of the pair 0.6, the second 0.3 and 'no fault' 0.1.
    """
    inputs = panel_inputs(model, bench, model.nominal_settings(SEED))

    def note(pair: tuple[str, str], threshold: float) -> str | None:
        answer, other = pair
        classifier = fake_classifier(
            diagnosis,
            threshold,
            shares={answer: 0.6, other: 0.3, "no_fault": 0.1},
            confused=pair,
        )
        summary = diagnosis.diagnosis_summary(
            classifier,
            diagnosis.survey_diagnosis(classifier, inputs),
            inputs.results["settings"],
        )
        shown: str | None = panel.group_note(summary)
        return shown

    return note


def either_answered(pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Return ``pairs`` with each also the other way round: answer, then other."""
    return [*pairs, *(pair[::-1] for pair in pairs)]


def test_pairs_of_the_group_notes_are_faults_of_the_catalogue_and_do_not_overlap(
    wording: ModuleType,
) -> None:
    assert {frozenset(pair) for pair in SAME_IN_KIND} == wording.SAME_IN_KIND_PAIRS
    assert {frozenset(pair) for pair in SEPARABLE} == wording.SEPARABLE_PAIRS
    named = [key for pair in (*SAME_IN_KIND, *SEPARABLE) for key in pair]
    assert set(named) <= set(FAULT_KEYS)
    assert len(set(named)) == len(named)


@pytest.mark.parametrize("pair", either_answered(SAME_IN_KIND))
def test_group_note_calls_a_pair_that_is_equivalent_in_kind_a_limit_of_the_survey(
    wording: ModuleType,
    note_of: Callable[[tuple[str, str], float], str | None],
    pair: tuple[str, str],
) -> None:
    note = note_of(pair, THRESHOLD)

    other = wording.FAULT_WORDING[pair[1]].label
    assert note is not None
    assert note.startswith(
        f"A node survey cannot tell the answer apart from: **{other}**. "
        "Together they have a probability of 90%, so read the answer as one "
        "of these. This is a limit of the survey and not of the classifier"
    )
    assert "equivalent in kind" in note
    assert "weakness" not in note
    assert note.endswith("See `docs/model_card.md`.")


@pytest.mark.parametrize("pair", either_answered(SEPARABLE))
def test_group_note_calls_the_pair_of_one_camera_a_weakness_of_the_classifier(
    wording: ModuleType,
    note_of: Callable[[tuple[str, str], float], str | None],
    pair: tuple[str, str],
) -> None:
    note = note_of(pair, THRESHOLD)

    other = wording.FAULT_WORDING[pair[1]].label
    assert note is not None
    assert note.startswith(
        f"This classifier confuses the answer with: **{other}**. Together "
        "they have a probability of 90%, so read the answer as one of these. "
        "This is a weakness of the classifier and not a limit of the survey"
    )
    assert "survey cannot" not in note
    assert "equivalent in kind" not in note
    assert "holds information on which of the two faults it is" in note
    assert note.endswith("See `docs/model_card.md`.")


def test_group_note_claims_nothing_about_a_group_that_the_model_card_does_not_examine(
    wording: ModuleType, note_of: Callable[[tuple[str, str], float], str | None]
) -> None:
    note = note_of(UNEXAMINED, THRESHOLD)

    other = wording.FAULT_WORDING[UNEXAMINED[1]].label
    assert note == (
        f"This classifier does not reliably tell its answer apart from: "
        f"**{other}**. Together they have a probability of 90%, so read the "
        "answer as one of these. Whether a node survey could tell them apart "
        "was not examined for this group."
    )
    assert note_of(UNEXAMINED, 0.95) is None
    assert note_of(TOOL_PAIR, 0.95) is None


def test_diagnosis_panel_shows_the_note_of_a_pair_that_only_the_classifier_confuses(
    wording: ModuleType,
    diagnosis: ModuleType,
    panel: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shift, tilt = SEPARABLE[0]
    classifier = fake_classifier(
        diagnosis,
        THRESHOLD,
        shares={shift: 0.6, tilt: 0.3, "no_fault": 0.1},
        confused=(shift, tilt),
    )
    use_classifier(panel, monkeypatch, classifier)
    app = run_app()
    app.selectbox(key="fault").set_value(shift).run()

    press(app, DIAGNOSE)

    assert not app.exception
    assert ":green-badge[Right]" in shown_text(app)
    (note,) = app.info
    assert note.value.startswith(
        "This classifier confuses the answer with: "
        f"**{wording.FAULT_WORDING[tilt].label}**."
    )
    assert "survey cannot" not in note.value


def test_diagnosis_panel_says_in_plain_words_when_the_survey_cannot_be_taken(
    panel: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    def lost(_classifier: Any, _inputs: Any) -> Any:
        raise ValueError("fiducial 0 is imaged off the detector of camera 0")

    monkeypatch.setattr(panel, "survey_diagnosis", lost)
    app = run_app()

    press(app, DIAGNOSE)

    assert not app.exception
    assert any("survey could not be taken" in error.value for error in app.error)
    assert any("fiducial 0 is imaged off" in note.value for note in app.caption)
    assert not app.get("vega_lite_chart")
    assert app.metric[0].value.endswith(" mm")


class ScriptedStream:
    """An open answer: scripted pieces, an error if any, then its stop reason."""

    def __init__(
        self, pieces: list[str], stop_reason: str, error: Exception | None
    ) -> None:
        self.pieces = pieces
        self.stop_reason = stop_reason
        self.error = error

    def __iter__(self) -> Iterator[SimpleNamespace]:
        """Yield each piece as a text event of the stream, then raise the error."""
        for piece in self.pieces:
            yield SimpleNamespace(type="text", text=piece, replayed=None)
        if self.error is not None:
            raise self.error

    def __enter__(self) -> "ScriptedStream":
        """Open the stream."""
        return self

    def __exit__(self, *_error: object) -> None:
        """Close the stream; an error inside it is not swallowed."""

    def get_final_message(self) -> SimpleNamespace:
        """Return the finished message, which holds the stop reason."""
        return SimpleNamespace(stop_reason=self.stop_reason)


class ScriptedClient:
    """Stands in for the SDK client: records each request, answers from a script."""

    def __init__(
        self,
        pieces: list[str],
        stop_reason: str = "end_turn",
        error: Exception | None = None,
    ) -> None:
        self.pieces = pieces
        self.stop_reason = stop_reason
        self.error = error
        self.requests: list[dict[str, Any]] = []
        self.closed = 0
        self.beta = SimpleNamespace(messages=self)

    def stream(self, **request: Any) -> ScriptedStream:
        """Record ``request`` and open the scripted answer to it."""
        self.requests.append(request)
        return ScriptedStream(self.pieces, self.stop_reason, self.error)

    def close(self) -> None:
        """Count that the page has closed the client."""
        self.closed += 1


class UnclosableClient(ScriptedClient):
    """A scripted client whose connections cannot be closed."""

    def close(self) -> None:
        """Count the attempt and fail, with a text that must not be logged."""
        super().close()
        raise RuntimeError(LEAKED_TEXT)


def use_assistant(monkeypatch: pytest.MonkeyPatch, client: Any) -> list[str]:
    """Give the page a made-up key and ``client``; return the keys clients got."""
    keys: list[str] = []

    def make(api_key: str) -> ScriptedClient:
        keys.append(api_key)
        return client

    monkeypatch.setattr(assistant, "resolve_api_key", lambda _root: FAKE_KEY)
    monkeypatch.setattr(assistant, "make_client", make)
    return keys


def sent_results(request: dict[str, Any]) -> Any:
    """Return the results document that ``request`` carries, parsed."""
    block = request["messages"][0]["content"][0]["text"]
    document = block.split("<results>\n", 1)[1].rsplit("\n</results>", 1)[0]
    return json.loads(document)


def spoken(app: AppTest) -> list[list[str]]:
    return [[text.value for text in message.markdown] for message in app.chat_message]


def test_assistant_panel_without_a_key_says_how_to_turn_it_on_and_makes_no_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    roots: list[Path] = []
    monkeypatch.setattr(assistant, "resolve_api_key", roots.append)

    app = run_app()

    assert not app.exception
    assert roots == [REPO_ROOT]
    notes = [note.value for note in app.caption]
    (off,) = [note for note in notes if "assistant is off" in note]
    assert "`ANTHROPIC_API_KEY`" in off
    assert "`token.txt`" in off
    assert "git-ignored" in off
    assert EXPLAIN not in [button.label for button in app.button]
    assert not app.chat_input
    assert not app.chat_message
    assert not any("language model" in note for note in notes)


def test_assistant_panel_streams_an_answer_about_the_results_on_the_page(
    model: ModuleType, bench: Any, panel: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = ScriptedClient(["The dose landed ", "close to plan."])
    keys = use_assistant(monkeypatch, client)
    nominal = model.nominal_settings(0)
    results = model.results_summary(bench, nominal, model.evaluate(bench, nominal))
    app = run_app()
    assert (keys, client.requests) == ([], [])

    press(app, EXPLAIN)

    assert not app.exception
    assert keys == [FAKE_KEY]
    assert client.closed == 1
    first = client.requests[0]["messages"]
    assert sent_results(client.requests[0]) == {**results, "diagnosis": None}
    assert first[0]["content"][1]["text"] == assistant.DEFAULT_QUESTION
    assert spoken(app) == [
        [assistant.DEFAULT_QUESTION],
        ["The dose landed close to plan."],
    ]
    caution = " ".join(note.value for note in app.caption)
    assert "generated by a language model from the numbers on this page" in caution
    assert "may be wrong" in caution
    assert "not clinical advice" in caution

    app.chat_input[0].set_value("Why did it pass?").run()
    follow_up = client.requests[1]["messages"]
    assert [message["role"] for message in follow_up] == ["user", "assistant", "user"]
    assert follow_up[1]["content"] == "The dose landed close to plan."
    assert follow_up[2]["content"] == "Why did it pass?"
    assert sent_results(client.requests[1]) == sent_results(client.requests[0])
    assert len(app.chat_message) == 4
    kept = app.session_state._state.filtered_state
    assert len(kept[CONVERSATION_KEY]["turns"]) == 2
    assert FAKE_KEY not in repr(kept)
    assert FAKE_KEY not in repr([*shown_text(app), caution])

    press(app, DIAGNOSE)
    assert not app.chat_message
    press(app, EXPLAIN)
    diagnosed = sent_results(client.requests[2])
    assert diagnosed["diagnosis"] == app.session_state[panel.DIAGNOSIS_KEY]["summary"]
    assert diagnosed["diagnosis"]["ranked"][0]["key"] == "tool_tilt"
    assert len(client.requests[2]["messages"]) == 1

    press(app, "New random draw")
    assert not app.exception
    assert not app.chat_message
    assert len(client.requests) == client.closed == 3


def test_a_declined_answer_is_kept_as_the_refusal_message_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = ScriptedClient(["An unfinished "], stop_reason="refusal")
    use_assistant(monkeypatch, client)
    app = run_app()

    press(app, EXPLAIN)
    app.run()

    assert not app.exception
    assert len(client.requests) == 1
    assert spoken(app) == [[assistant.DEFAULT_QUESTION], [assistant.REFUSAL_MESSAGE]]


def kept_turns(app: AppTest) -> list[tuple[str, str]]:
    """Return the questions and answers that the page keeps in its session."""
    turns: list[tuple[str, str]] = app.session_state[CONVERSATION_KEY]["turns"]
    return turns


def assert_only_the_failure_sentence(app: AppTest) -> None:
    """Check that the assistant's failure is one sentence and nothing else failed."""
    sentence = assistant.UNEXPECTED_FAILURE_MESSAGE
    assert not app.exception
    assert not app.error
    assert not any("simulator reported" in note.value for note in app.caption)
    assert spoken(app)[-1][-1] == sentence
    assert kept_turns(app) == [(assistant.DEFAULT_QUESTION, sentence)]


# What the address of the service answers when it is not the service: a
# stream with an event that is not JSON, an empty body, a network's login page.
NOT_AN_ANSWER = [
    pytest.param(
        {"content-type": "text/event-stream"},
        b"event: message_start\ndata: {not json\n\n",
        id="malformed-event",
    ),
    pytest.param({"content-type": "text/event-stream"}, b"", id="empty-body"),
    pytest.param({"content-type": "text/html"}, b"<html>log in</html>", id="html"),
]


@pytest.mark.parametrize(("headers", "body"), NOT_AN_ANSWER)
def test_response_that_is_not_an_answer_gives_one_plain_sentence_in_the_panel(
    monkeypatch: pytest.MonkeyPatch, headers: dict[str, str], body: bytes
) -> None:
    def respond(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, headers=headers, content=body)

    transport = httpx2.MockTransport(respond)
    client = anthropic.Anthropic(
        api_key=FAKE_KEY,
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=transport),
    )
    use_assistant(monkeypatch, client)
    app = run_app()

    press(app, EXPLAIN)

    assert_only_the_failure_sentence(app)
    assert spoken(app) == [
        [assistant.DEFAULT_QUESTION],
        [assistant.UNEXPECTED_FAILURE_MESSAGE],
    ]
    assert client.is_closed()


def test_error_in_mid_answer_that_is_not_of_the_sdk_ends_it_with_the_plain_sentence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = ScriptedClient(["Half an answ"], error=ValueError("not of the SDK"))
    use_assistant(monkeypatch, client)
    app = run_app()

    press(app, EXPLAIN)

    assert_only_the_failure_sentence(app)
    assert spoken(app)[-1] == ["Half an answ", assistant.UNEXPECTED_FAILURE_MESSAGE]
    assert client.closed == 1

    app.run()

    assert_only_the_failure_sentence(app)
    assert spoken(app)[-1] == [assistant.UNEXPECTED_FAILURE_MESSAGE]
    assert len(client.requests) == 1


def panel_log(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    """Return what the assistant panel has logged."""
    return [record for record in caplog.records if record.name == PANEL_LOGGER]


def test_error_of_closing_the_client_leaves_a_complete_answer_as_it_is(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    client = UnclosableClient(["The dose landed ", "close to plan."])
    use_assistant(monkeypatch, client)
    app = run_app()

    press(app, EXPLAIN)

    answer = "The dose landed close to plan."
    assert not app.exception
    assert not app.error
    assert client.closed == 1
    assert spoken(app) == [[assistant.DEFAULT_QUESTION], [answer]]
    assert kept_turns(app) == [(assistant.DEFAULT_QUESTION, answer)]
    (record,) = panel_log(caplog)
    assert record.levelno == logging.WARNING
    assert "closing the client failed" in record.getMessage()
    assert "builtins.RuntimeError" in record.getMessage()
    assert record.exc_info is None
    assert LEAKED_TEXT not in caplog.text


def test_unexpected_failure_is_logged_by_its_type_and_never_by_its_message(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    client = ScriptedClient(["Half an answ"], error=ValueError(LEAKED_TEXT))
    use_assistant(monkeypatch, client)
    app = run_app()
    assert not panel_log(caplog)

    press(app, EXPLAIN)

    assert_only_the_failure_sentence(app)
    (record,) = panel_log(caplog)
    assert record.levelno == logging.ERROR
    assert "builtins.ValueError" in record.getMessage()
    assert "not logged" in record.getMessage()
    assert record.exc_info is None
    assert LEAKED_TEXT not in caplog.text
    assert FAKE_KEY not in caplog.text


def test_failure_of_an_unclosable_client_is_logged_as_the_failure_and_the_closing(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    client = UnclosableClient(["Half an answ"], error=KeyError(LEAKED_TEXT))
    use_assistant(monkeypatch, client)
    app = run_app()

    press(app, EXPLAIN)

    assert_only_the_failure_sentence(app)
    closing, failure = panel_log(caplog)
    assert "builtins.RuntimeError" in closing.getMessage()
    assert "builtins.KeyError" in failure.getMessage()
    assert LEAKED_TEXT not in caplog.text


def test_answer_without_any_text_is_shown_and_kept_as_one_plain_sentence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    use_assistant(monkeypatch, ScriptedClient([]))
    app = run_app()

    press(app, EXPLAIN)

    assert not app.exception
    assert spoken(app) == [[assistant.DEFAULT_QUESTION], [assistant.NO_TEXT_MESSAGE]]
    assert kept_turns(app) == [(assistant.DEFAULT_QUESTION, assistant.NO_TEXT_MESSAGE)]


def test_results_that_cannot_be_sent_leave_one_plain_sentence_in_the_panel(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def not_json(_results: Any) -> str:
        raise ValueError(LEAKED_TEXT)

    monkeypatch.setattr(assistant, "resolve_api_key", lambda _root: FAKE_KEY)
    monkeypatch.setattr(assistant, "build_context", not_json)

    app = run_app()

    assert not app.exception
    assert not app.error
    notes = [note.value for note in app.caption]
    assert assistant.UNEXPECTED_FAILURE_MESSAGE in notes
    assert not any("simulator reported" in note for note in notes)
    assert EXPLAIN not in [button.label for button in app.button]
    assert not app.chat_input
    (record,) = panel_log(caplog)
    assert "builtins.ValueError" in record.getMessage()
    assert LEAKED_TEXT not in caplog.text


@pytest.mark.usefixtures("app_modules")
def test_script_draws_no_page_when_a_worker_process_imports_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def drawn(**_settings: Any) -> None:
        raise AssertionError("the page was drawn in a worker process")

    monkeypatch.setattr(st, "set_page_config", drawn)

    imported = runpy.run_path(str(SCRIPT_PATH), run_name="__mp_main__")

    assert callable(imported["main"])
    with pytest.raises(AssertionError, match="worker process"):
        imported["main"]()
