"""The explorer data: the export script, its settings and the answer recorder.

Both scripts are loaded from their files and run for real. The export reads
a copy of the shipped configuration in which only the numbers of deliveries,
of samples, of fits and of magnitude steps are smaller, so that it runs the
script's own code in seconds; its numbers are compared with the package
called directly on that configuration. The recorder is given a fake client
that replays a scripted answer: no test reaches a service or reads a real
API key.
"""

import base64
import getpass
import hashlib
import importlib.util
import json
import re
import shutil
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import anthropic
import httpx2
import numpy as np
import pytest
import yaml

from radotester import assistant
from radotester.diagnose.evaluate import proportion
from radotester.diagnose.model import diagnose
from radotester.diagnose.settings import load_diagnosis_settings
from radotester.diagnose.study import DiagnosisStudy, diagnosis_study
from radotester.diagnose.survey import node_survey, survey_features
from radotester.dose.e2e import measure_e2e
from radotester.errors.faults import Fault, apply, fault_catalogue, load_faults_config
from radotester.errors.sources import ErrorSource
from radotester.errors.state import MachineState
from radotester.explorer import (
    NO_FAULT_SCENARIO,
    ExplorerConfig,
    StoryConfig,
    StoryExpectation,
    canonical_json,
    encode_film,
    encode_misses,
    film_window,
    load_explorer_config,
    proportion_entry,
    rounded,
    scenario_id,
)
from radotester.montecarlo.budget import (
    draw_error_sample,
    error_budget,
    load_error_budget_config,
    machine_state,
)
from radotester.montecarlo.e2e import draw_error_samples, nominal_run, summarize_totals
from radotester.qa.checks import (
    SuiteNoise,
    ball_target_offset_mm,
    qa_program,
    run_suite,
)
from radotester.qa.result import QATest
from radotester.qa.tolerances import load_qa_config
from radotester.simulation import (
    Simulator,
    delivered_films,
    load_simulator,
    planned_target_pose,
)
from radotester.viz.figures_config import histogram_run_settings, load_figures_config

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_DIR = REPO_ROOT / "app"
EXPORT_PATH = REPO_ROOT / "scripts" / "export_explorer.py"
RECORDER_PATH = REPO_ROOT / "scripts" / "record_assistant_answers.py"
FIGURES_PATH = REPO_ROOT / "scripts" / "make_figures.py"
SHIPPED_DATA_DIR = REPO_ROOT / "docs" / "explorer" / "data"
MODEL_CARD = REPO_ROOT / "docs" / "model_card.md"

# The small networks stop at their iteration limit before they converge.
pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")

# Not a credential: a made-up value that no service accepts.
FAKE_KEY = "sk-fake-key-for-tests-0123456789"
RECORDING_DATE = "2026-12-25"
ANSWER_CHUNKS = ["All five checks pass. ", "The dose lands 0.2 mm off."]
REQUEST = httpx2.Request("POST", "https://service.invalid/v1/messages")

# The exported numbers are rounded to four decimal places: a number may differ
# from the package's own by half a unit of the last place, and by round-off.
ROUNDING = 0.6e-4

# The limits that the task sets on the shipped data, in bytes.
MAX_TOTAL_BYTES = 3_000_000
MAX_FILE_BYTES = 1_500_000

# What the small configuration holds instead of the shipped values, by file,
# section and field, as in the test of the figure script: a few deliveries
# and samples, one magnitude step per fault, two small networks and two node
# counts, all run in the calling process.
SMALL_VALUES: dict[str, dict[str, dict[str, Any]]] = {
    "figures.yaml": {
        "error_budget": {
            "base_sample_count": 2,
            "resample_count": 10,
            "comparison_sample_count": 2,
            "worker_count": 1,
        },
        "e2e_histogram": {"sample_count": 12, "worker_count": 1},
    },
    "coverage.yaml": {
        "run": {
            "paired_trial_count": 1,
            "film_free_trial_count": 2,
            "magnitude_steps": 1,
            "worker_count": 1,
        }
    },
    "diagnosis.yaml": {
        "data": {
            "full": {
                "train_per_class": 6,
                "validation_per_class": 3,
                "test_per_class": 2,
            },
            "worker_count": 1,
        },
        "model": {
            "candidates": [
                {"hidden_layer_sizes": [8], "alpha": 1.0e-4},
                {"hidden_layer_sizes": [12], "alpha": 1.0e-4},
            ],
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

# The stories of the small configuration: the shipped ones name steps that
# its grid of one step does not have, and state what the full model answers.
STORY_FAULT = "encoder_offset_joint_1"
SMALL_STORIES = [
    {"fault": None, "step": 0, "title": "Nothing is broken", "why": "The baseline."},
    {"fault": STORY_FAULT, "step": 1, "title": "A large fault", "why": "It shows."},
]


def load_script(path: Path) -> ModuleType:
    """Return the script at ``path``, loaded from its file as a module."""
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def script() -> Iterator[ModuleType]:
    """Return the export script, and undo what loading it did to the imports.

    The script puts ``app/`` on the import path and imports the dashboard's
    helper modules from it; both are taken back after the tests of this
    module, so that later tests import them as they would have.
    """
    path_before = list(sys.path)
    not_yet_imported = {path.stem for path in APP_DIR.glob("*.py")} - set(sys.modules)
    yield load_script(EXPORT_PATH)
    sys.path[:] = path_before
    for name in not_yet_imported:
        sys.modules.pop(name, None)


@pytest.fixture(scope="module")
def recorder() -> ModuleType:
    # The recorder calls a paid service and is kept out of the repository, so
    # a fresh clone does not have it and its tests are skipped there.
    if not RECORDER_PATH.exists():
        pytest.skip("scripts/record_assistant_answers.py is not in this copy")
    return load_script(RECORDER_PATH)


def read_yaml(path: Path) -> dict[str, Any]:
    """Return the content of the YAML file at ``path``."""
    content: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return content


@pytest.fixture(scope="module")
def small_config_dir(
    config_dir: Path, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """Return a copy of the shipped configuration with the small values."""
    copy = tmp_path_factory.mktemp("small") / "configs"
    shutil.copytree(config_dir, copy)
    for name, sections in SMALL_VALUES.items():
        content = read_yaml(copy / name)
        for section, values in sections.items():
            content[section].update(values)
        (copy / name).write_text(yaml.safe_dump(content), encoding="utf-8")
    explorer = read_yaml(copy / "explorer.yaml")
    explorer["stories"] = SMALL_STORIES
    (copy / "explorer.yaml").write_text(yaml.safe_dump(explorer), encoding="utf-8")
    return copy


@pytest.fixture(scope="module")
def exported(
    script: ModuleType, small_config_dir: Path, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """Return the folder that the export of the small configuration wrote."""
    out_dir = tmp_path_factory.mktemp("export") / "data"
    script.export(small_config_dir, out_dir)
    return out_dir


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def scenarios(exported: Path) -> dict[str, Any]:
    document: dict[str, Any] = read_json(exported / "scenarios.json")
    return document


@pytest.fixture(scope="module")
def small_explorer(small_config_dir: Path) -> ExplorerConfig:
    return load_explorer_config(small_config_dir / "explorer.yaml")


@pytest.fixture(scope="module")
def small_simulator(small_config_dir: Path) -> Simulator:
    return load_simulator(small_config_dir)


@pytest.fixture(scope="module")
def small_faults(
    small_config_dir: Path, small_simulator: Simulator
) -> tuple[Fault, ...]:
    """Return the fault catalogue of the small configuration, in its fixed order."""
    config = load_faults_config(small_config_dir / "faults.yaml")
    return fault_catalogue(config, small_simulator.room.arm)


@pytest.fixture(scope="module")
def small_study(small_config_dir: Path, small_simulator: Simulator) -> DiagnosisStudy:
    """Return the classifier study as the package runs the small configuration."""
    return diagnosis_study(small_simulator, load_diagnosis_settings(small_config_dir))


def by_id(scenarios: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {scenario["id"]: scenario for scenario in scenarios["scenarios"]}


def file_texts(folder: Path) -> dict[str, str]:
    """Return the text of every file below ``folder``, by its relative path."""
    return {
        path.relative_to(folder).as_posix(): path.read_text(encoding="utf-8")
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


# --- The settings and the encodings -------------------------------------------


def plain(text: str) -> str:
    """Return ``text`` without markdown emphasis and with single spaces."""
    return " ".join(re.sub(r"[*`]", "", text).split())


def test_shipped_settings_hold_the_seeds_of_the_dashboard_and_of_the_figures(
    config_dir: Path, script: ModuleType
) -> None:
    config = load_explorer_config(config_dir / "explorer.yaml")

    figures = load_script(FIGURES_PATH)
    assert config.figure_seed == figures.SEED
    assert config.scenario_seed == script.dashboard_model.FIRST_SEED
    assert len(config.stories) == 6
    assert all(story.expect is not None for story in config.stories)


def test_sources_of_the_tests_are_quoted_from_the_tolerance_file(
    config_dir: Path,
) -> None:
    config = load_explorer_config(config_dir / "explorer.yaml")
    lines = (config_dir / "qa_tolerances.yaml").read_text(encoding="utf-8").splitlines()
    comments = plain(
        " ".join(line.strip().lstrip("#") for line in lines if line.strip()[:1] == "#")
    )

    quoted = [
        config.interval_note,
        *(report.citation for report in config.reports),
        *(passage for passages in config.test_sources.values() for passage in passages),
    ]
    missing = [passage for passage in quoted if plain(passage) not in comments]
    assert missing == []


def test_statements_on_the_classifier_are_quoted_from_the_model_card(
    config_dir: Path,
) -> None:
    config = load_explorer_config(config_dir / "explorer.yaml")
    card = plain(MODEL_CARD.read_text(encoding="utf-8"))

    quoted = [
        passage
        for statement in config.classifier_statements
        for passage in statement.passages
    ]
    assert quoted
    missing = [passage for passage in quoted if plain(passage) not in card]
    assert missing == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda c: c["stories"].append(dict(c["stories"][0])), "same scenario"),
        (lambda c: c["stories"][0].update(step=2), "step zero"),
        (lambda c: c["stories"][1].update(step=0), "step zero"),
        (lambda c: c["test_sources"].pop("delivery_qa"), "delivery_qa"),
        (lambda c: c["films"].update(levels_per_unit=256), "levels_per_unit"),
        (lambda c: c.update(unknown=1), "unknown"),
    ],
)
def test_settings_that_do_not_fit_are_rejected(
    config_dir: Path, tmp_path: Path, change: Any, message: str
) -> None:
    content = read_yaml(config_dir / "explorer.yaml")
    change(content)
    written = tmp_path / "explorer.yaml"
    written.write_text(yaml.safe_dump(content), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_explorer_config(written)


def test_scenario_is_named_by_its_fault_and_step() -> None:
    assert scenario_id(None, 0) == NO_FAULT_SCENARIO
    assert scenario_id("tool_offset", 3) == "tool_offset-03"
    assert scenario_id("tool_offset", 10) == "tool_offset-10"


def test_rounding_gives_plain_values_with_a_fixed_number_of_decimals() -> None:
    value = {
        "a": np.float64(0.123456),
        "b": (np.int64(3), True, np.bool_(False), None, "text"),
        "c": [-0.00001, 2.5],
    }

    assert rounded(value, 4) == {
        "a": 0.1235,
        "b": [3, True, False, None, "text"],
        "c": [0.0, 2.5],
    }
    assert str(rounded(-0.00001, 4)) == "0.0"
    assert rounded(0.123456, None) == 0.123456


@pytest.mark.parametrize(
    "value", [float("nan"), float("inf"), {1: "a"}, {"a": object()}, {"a": {2.5}}]
)
def test_rounding_refuses_what_json_does_not_hold(value: object) -> None:
    with pytest.raises(ValueError, match=r"cannot be written|must be a string"):
        rounded(value, 4)


def test_canonical_json_depends_on_the_content_alone() -> None:
    first = canonical_json({"b": 1.00004, "a": [1, 2]}, 4)
    second = canonical_json({"a": (1, 2), "b": np.float64(1.0)}, 4)

    assert first == second == '{"a":[1,2],"b":1.0}\n'


def test_film_is_written_one_byte_per_pixel(small_simulator: Simulator) -> None:
    film = small_simulator.dose.films[0]
    window = film_window(film, 30.0)
    centres_mm = film.pixel_centres_mm[window]
    fraction = np.linspace(0.0, 1.2, 12).reshape(3, 4)

    counts = np.frombuffer(base64.b64decode(encode_film(fraction, 200)), np.uint8)

    assert (centres_mm[0], centres_mm[-1]) == (-30.0, 30.0)
    assert counts.reshape(3, 4).tolist() == np.rint(fraction * 200).tolist()
    with pytest.raises(ValueError, match="does not fit one byte"):
        encode_film(np.array([[1.3]]), 200)
    with pytest.raises(ValueError, match="does not fit one byte"):
        encode_film(np.array([[-0.1]]), 200)
    with pytest.raises(ValueError, match="does not fit film"):
        film_window(film, film.half_width_mm + film.pixel_mm)
    with pytest.raises(ValueError, match="does not fit film"):
        film_window(film, 30.0 + film.pixel_mm / 2)


def test_misses_are_written_as_whole_steps_node_after_node() -> None:
    miss_mm = np.array([[0.123, -0.456], [1.0, 0.004]])

    assert encode_misses(miss_mm, 0.01) == [12, -46, 100, 0]


def test_proportion_is_written_with_its_counts_and_interval() -> None:
    share = proportion(3, 4, 0.95)

    assert proportion_entry(share) == {
        "successes": 3,
        "total": 4,
        "value": 0.75,
        "low": share.low,
        "high": share.high,
    }
    assert proportion_entry(proportion(0, 0, 0.95))["value"] is None


# --- The export ---------------------------------------------------------------


def test_export_writes_one_file_per_part_and_one_film_file_per_fault(
    exported: Path, small_faults: tuple[Fault, ...]
) -> None:
    expected = {
        "meta.json",
        "scenarios.json",
        "coverage.json",
        "classifier.json",
        "budget.json",
        "assistant_documents.json",
        "assistant_answers.json",
        "films/no_fault.json",
        *(f"films/{fault.key}.json" for fault in small_faults),
    }

    assert set(file_texts(exported)) == expected


def test_second_export_writes_the_same_bytes(
    script: ModuleType, exported: Path, small_config_dir: Path, tmp_path: Path
) -> None:
    script.export(small_config_dir, tmp_path / "again")

    first = {name: text.encode() for name, text in file_texts(exported).items()}
    again = {
        name: text.encode() for name, text in file_texts(tmp_path / "again").items()
    }
    assert first == again


def test_exported_files_name_no_folder_and_no_user(
    exported: Path, small_config_dir: Path
) -> None:
    forbidden = [
        str(REPO_ROOT),
        str(Path.home()),
        str(small_config_dir.parent),
        getpass.getuser(),
        "/Users/",
        "/home/",
        "/tmp",
    ]

    for name, text in file_texts(exported).items():
        assert [word for word in forbidden if word in text] == [], name


def test_every_scenario_has_five_readings_and_an_answer(
    scenarios: dict[str, Any],
    small_faults: tuple[Fault, ...],
    small_explorer: ExplorerConfig,
) -> None:
    listed = scenarios["scenarios"]

    assert [scenario["id"] for scenario in listed] == [
        NO_FAULT_SCENARIO,
        *(scenario_id(fault.key, 1) for fault in small_faults),
    ]
    for scenario in listed:
        readings = scenario["qa"]
        assert [reading["test"] for reading in readings] == [t.value for t in QATest]
        answer = scenario["classifier"]
        probabilities = [entry["probability"] for entry in answer["top"]]
        assert len(answer["top"]) == small_explorer.top_class_count
        assert probabilities == sorted(probabilities, reverse=True)
        assert answer["top"][0]["key"] == answer["group"][0]
        assert answer["verdict"] in {"right", "same_group", "wrong", "no_answer"}
        assert len(scenario["survey"]["beam"]) == 2 * scenarios["survey"]["node_count"]
        assert len(scenario["survey"]["laser"]) == len(scenario["survey"]["beam"])


def test_scenario_of_a_fault_has_its_largest_magnitude_at_the_last_step(
    scenarios: dict[str, Any], small_faults: tuple[Fault, ...]
) -> None:

    for fault in small_faults:
        scenario = by_id(scenarios)[scenario_id(fault.key, 1)]
        assert scenario["fault"] == fault.key
        assert scenario["magnitude"] == fault.max_magnitude
        assert scenario["unit"] == fault.unit


def test_machine_without_a_fault_passes_all_five_tests(
    scenarios: dict[str, Any],
) -> None:
    scenario = by_id(scenarios)[NO_FAULT_SCENARIO]

    assert scenario["fault"] is None
    assert scenario["failed_tests"] == []
    assert [reading["passed"] for reading in scenario["qa"]] == [True] * len(QATest)
    assert scenario["end_to_end"]["passed"] is True
    assert scenario["classifier"]["injected"] == "no_fault"


def test_films_decode_to_the_stated_shape(
    exported: Path, scenarios: dict[str, Any], small_simulator: Simulator
) -> None:
    rows, cols = scenarios["films"]["shape"]
    names = [plane["name"] for plane in scenarios["films"]["planes"]]
    seen = set()

    for path in scenarios["film_files"].values():
        document = read_json(exported / path)
        assert document["encoding"] == scenarios["films"]
        encoded = [*document["scenarios"].values(), document.get("planned")]
        for films in filter(None, encoded):
            assert list(films) == names
            for text in films.values():
                assert len(base64.b64decode(text)) == rows * cols
        seen.update(document["scenarios"])
    assert seen == set(by_id(scenarios))
    assert [rows, cols] == [61, 61]
    assert names == [film.name for film in small_simulator.dose.films]


def test_planned_films_are_those_of_the_simulator(
    exported: Path, scenarios: dict[str, Any], small_simulator: Simulator
) -> None:
    encoding = scenarios["films"]
    planned = read_json(exported / "films" / "no_fault.json")["planned"]

    for film, dose in zip(
        small_simulator.dose.films, small_simulator.planned_films, strict=True
    ):
        window = film_window(film, encoding["view_half_width_mm"])
        fraction = dose[window, window] / small_simulator.planned_max
        counts = np.frombuffer(base64.b64decode(planned[film.name]), np.uint8)
        shown = counts.reshape(encoding["shape"]) / encoding["levels_per_unit"]
        assert np.max(np.abs(shown - fraction)) <= 0.5 / encoding["levels_per_unit"]
        assert shown.max() > encoding["isodose_level"]


@pytest.mark.parametrize("fault_key", [None, STORY_FAULT, "registration_noise"])
def test_scenario_agrees_with_the_package_called_directly(
    scenarios: dict[str, Any],
    small_config_dir: Path,
    small_simulator: Simulator,
    small_study: DiagnosisStudy,
    fault_key: str | None,
) -> None:
    simulator = small_simulator
    tolerance = ROUNDING
    scenario = by_id(scenarios)[scenario_id(fault_key, 1)]
    budget = error_budget(load_error_budget_config(small_config_dir / "errors.yaml"))
    program = qa_program(
        simulator, load_qa_config(small_config_dir / "qa_tolerances.yaml")
    )
    streams = [
        np.random.default_rng(child)
        for child in np.random.SeedSequence(scenarios["seed"]).spawn(4)
    ]
    sample_rng, ball_target_rng, fault_rng, survey_rng = streams
    sample = draw_error_sample(sample_rng, simulator)
    state = machine_state(sample, budget, tuple(ErrorSource))
    if fault_key is not None:
        fault_config = load_faults_config(small_config_dir / "faults.yaml")
        faults = fault_catalogue(fault_config, simulator.room.arm)
        fault = next(fault for fault in faults if fault.key == fault_key)
        state = apply(fault, state, fault.max_magnitude, fault_rng)
    noise = SuiteNoise(simulator.draw_noise(ball_target_rng), sample.noise)
    reference = MachineState.nominal(len(simulator.room.imaging.cameras))
    baseline_mm = ball_target_offset_mm(program, reference, noise.ball_target)

    results = run_suite(program, state, noise, baseline_mm)
    films = delivered_films(simulator, state, noise.delivery, planned_target_pose())
    e2e = measure_e2e(
        simulator.dose.films, simulator.planned_films, films, simulator.dose.metric
    )
    config = load_diagnosis_settings(small_config_dir).config
    survey = node_survey(
        simulator.room,
        state,
        simulator.draw_noise(survey_rng),
        config.survey.measurement_noise_mm,
        survey_rng,
    )
    answer = diagnose(small_study.diagnoser, survey_features(survey))

    assert [reading["passed"] for reading in scenario["qa"]] == [
        result.passed for result in results
    ]
    assert [reading["value"] for reading in scenario["qa"]] == pytest.approx(
        [result.value for result in results], abs=tolerance
    )
    assert scenario["end_to_end"]["total_mm"] == pytest.approx(
        e2e.total_mm, abs=tolerance
    )
    assert scenario["end_to_end"]["offset_mm"] == pytest.approx(
        e2e.offset_mm.tolist(), abs=tolerance
    )
    assert scenario["end_to_end"]["blur_mm"] == pytest.approx(
        e2e.penumbra_mm, abs=tolerance
    )
    step_mm = scenarios["survey"]["miss_step_mm"]
    assert scenario["survey"]["beam"] == encode_misses(survey.beam_miss_mm, step_mm)
    assert scenario["survey"]["laser"] == encode_misses(survey.laser_miss_mm, step_mm)
    assert scenario["survey"]["stereo_gap_mm"] == pytest.approx(
        survey.stereo_gap_mm.tolist(), abs=tolerance
    )
    top = scenario["classifier"]["top"]
    assert [entry["key"] for entry in top] == list(answer.keys[: len(top)])
    assert [entry["probability"] for entry in top] == pytest.approx(
        list(answer.probabilities[: len(top)]), abs=tolerance
    )
    assert scenario["classifier"]["abstains"] == answer.abstains
    assert scenario["classifier"]["group_probability"] == pytest.approx(
        answer.group_probability, abs=tolerance
    )
    assert sorted(scenario["classifier"]["group"]) == sorted(answer.group)


def test_film_offsets_are_the_in_plane_parts_of_the_end_to_end_offset(
    scenarios: dict[str, Any], small_explorer: ExplorerConfig
) -> None:
    tolerance = 2 * 10.0**-small_explorer.float_decimals

    for scenario in scenarios["scenarios"]:
        e2e = scenario["end_to_end"]
        x_mm, y_mm, z_mm = e2e["offset_mm"]
        axial, sagittal = (
            e2e["film_offsets_mm"]["axial"],
            e2e["film_offsets_mm"]["sagittal"],
        )
        assert axial[0] == pytest.approx(x_mm, abs=tolerance)
        assert sagittal[0] == pytest.approx(y_mm, abs=tolerance)
        assert (axial[1] + sagittal[1]) / 2 == pytest.approx(z_mm, abs=tolerance)


def test_meta_names_every_test_fault_and_node(
    exported: Path, scenarios: dict[str, Any], small_simulator: Simulator
) -> None:
    meta = read_json(exported / "meta.json")

    assert [test["key"] for test in meta["tests"]] == [test.value for test in QATest]
    assert all(test["sources"] for test in meta["tests"])
    assert [test["settings"]["interval_days"] for test in meta["tests"]] == [
        test["interval_days"] for test in meta["tests"]
    ]
    assert meta["tests"][2]["settings"]["preferred_mm"] < meta["tests"][2]["tolerance"]
    assert {test["passes"] for test in meta["tests"]} == {"below", "above"}
    assert [fault["key"] for fault in meta["faults"]] == [
        scenario["fault"] for scenario in scenarios["scenarios"][1:]
    ]
    assert all(len(fault["magnitudes"]) == 2 for fault in meta["faults"])
    assert meta["nodes"]["count"] == len(small_simulator.room.nodes)
    assert np.allclose(
        meta["nodes"]["source_mm"], small_simulator.room.nodes.source_mm, atol=1e-4
    )
    assert "Not clinical software" in meta["disclaimer"]
    assert meta["classifier_model"]["set_sizes"] == {
        "train": 108,
        "validation": 54,
        "test": 36,
    }


def test_classifier_file_holds_the_study_of_the_package(
    exported: Path, small_study: DiagnosisStudy
) -> None:
    document = read_json(exported / "classifier.json")
    accuracy = small_study.scores.network.accuracy

    assert document["models"]["network"]["accuracy"]["successes"] == accuracy.successes
    assert document["models"]["network"]["accuracy"]["total"] == accuracy.total
    assert document["confusion"] == small_study.confusion.tolist()
    assert [share["successes"] for share in document["recall"]] == np.diag(
        small_study.confusion
    ).tolist()
    assert [entry["key"] for entry in document["classes"]] == list(
        small_study.diagnoser.class_keys
    )
    assert document["abstention"]["threshold"] == pytest.approx(
        small_study.abstention.threshold, abs=1e-4
    )
    assert len(document["statements"]) == 6
    assert all(statement["text"] for statement in document["statements"])


def test_coverage_file_counts_failures_out_of_its_trials(exported: Path) -> None:
    document = read_json(exported / "coverage.json")
    trials = np.array(document["trial_counts"])

    assert document["tests"] == [test.value for test in QATest]
    assert document["paired_trial_count"] == 1
    assert trials.tolist() == [2, 1, 2, 2, 1]
    for fault in document["faults"]:
        failed = np.array(fault["failed"])
        probability = np.array(fault["probability"])
        assert failed.shape == (2, len(QATest))
        assert np.allclose(probability, failed / trials, atol=1e-4)
        assert np.all(np.array(fault["low"]) <= probability + 1e-4)
        assert np.all(np.array(fault["high"]) >= probability - 1e-4)
        assert fault["magnitudes"][0] == 0.0
        assert len(fault["passed_all"]) == 2
    assert sorted(document["slip_order"]) == sorted(
        fault["key"] for fault in document["faults"]
    )


def test_histogram_is_that_of_the_package_with_the_figure_seed(
    exported: Path,
    small_config_dir: Path,
    small_simulator: Simulator,
    small_explorer: ExplorerConfig,
) -> None:
    histogram = read_json(exported / "budget.json")["histogram"]
    settings = load_figures_config(small_config_dir / "figures.yaml").e2e_histogram
    budget = error_budget(load_error_budget_config(small_config_dir / "errors.yaml"))
    tolerance_mm = load_qa_config(
        small_config_dir / "qa_tolerances.yaml"
    ).end_to_end.tolerance_mm

    rng = np.random.default_rng(small_explorer.figure_seed)
    samples = draw_error_samples(rng, small_simulator, settings.sample_count)
    run = nominal_run(
        small_simulator, samples, budget, histogram_run_settings(settings)
    )
    summary = summarize_totals(run.total_mm, tolerance_mm)

    assert histogram["sample_count"] == sum(histogram["counts"]) == 12
    assert histogram["mean_mm"] == pytest.approx(summary.mean_mm, abs=1e-4)
    assert histogram["percentile_95_mm"] == pytest.approx(
        summary.upper_percentile_mm, abs=1e-4
    )
    assert histogram["tolerance_mm"] == tolerance_mm
    assert len(histogram["edges_mm"]) == len(histogram["counts"]) + 1
    assert histogram["edges_mm"][-1] >= tolerance_mm


def test_budget_file_holds_one_value_per_source_and_three_films(
    exported: Path, scenarios: dict[str, Any]
) -> None:
    document = read_json(exported / "budget.json")
    alone, sobol = document["alone"], document["sobol"]
    blur = document["systematic_vs_random"]
    rows, cols = blur["films"]["shape"]

    assert alone["sources"] == sobol["sources"] == [s.value for s in ErrorSource]
    assert alone["root_sum_square_mm"] == pytest.approx(
        float(np.sqrt(np.sum(np.square(alone["rms_mm"])))), abs=1e-3
    )
    assert len(sobol["offset"]["total_order"]) == len(ErrorSource)
    assert list(blur["cases"]) == ["plan", "random", "systematic"]
    for case in blur["cases"].values():
        assert len(base64.b64decode(case["film"])) == rows * cols
        assert len(case["profile"]) == round(
            2 * -blur["profile_start_mm"] / blur["profile_step_mm"] + 1
        )
    assert blur["cases"]["plan"]["shift_mm"] == pytest.approx(0.0, abs=1e-3)
    assert blur["cases"]["systematic"]["shift_mm"] > blur["cases"]["random"]["shift_mm"]
    assert blur["cases"]["random"]["blur_mm"] > blur["cases"]["plan"]["blur_mm"]
    assert blur["films"] == scenarios["films"]


def test_documents_for_the_assistant_are_those_of_the_dashboard(
    script: ModuleType,
    exported: Path,
    small_config_dir: Path,
    small_study: DiagnosisStudy,
) -> None:
    documents = read_json(exported / "assistant_documents.json")
    work = script.load_workbench(small_config_dir)
    classifier = script.survey_classifier(work, small_study)
    model, panel = script.dashboard_model, script.dashboard_diagnosis
    fault = model.fault_of(work.bench.faults, STORY_FAULT)
    all_settings = [
        script.scenario_settings(work, None, 0.0),
        script.scenario_settings(work, fault, fault.max_magnitude),
    ]

    assert [story["scenario"] for story in documents] == [
        NO_FAULT_SCENARIO,
        scenario_id(STORY_FAULT, 1),
    ]
    for story, settings in zip(documents, all_settings, strict=True):
        evaluation = model.evaluate(work.bench, settings)
        results = model.results_summary(work.bench, settings, evaluation)
        tried = evaluation.trial
        inputs = model.PanelInputs(
            work.bench.simulator, settings, tried.state, tried.noise, results
        )
        diagnosis = panel.diagnosis_summary(
            classifier, panel.survey_diagnosis(classifier, inputs), results["settings"]
        )
        expected = panel.with_diagnosis(results, diagnosis)
        assert assistant.build_context(story["document"]) == assistant.build_context(
            expected
        )


def test_story_that_no_longer_fits_its_scenario_stops_the_export(
    script: ModuleType, scenarios: dict[str, Any]
) -> None:
    entry = by_id(scenarios)[NO_FAULT_SCENARIO]
    record = script.ScenarioRecord(entry, None, {})
    found = StoryExpectation(failed_tests=(), verdict=entry["classifier"]["verdict"])
    other = StoryExpectation(
        failed_tests=(QATest.BALL_TARGET,), verdict=entry["classifier"]["verdict"]
    )

    def story(expect: StoryExpectation | None) -> StoryConfig:
        return StoryConfig(fault=None, step=0, title="Calm", why="None.", expect=expect)

    script.check_story(story(None), record)
    script.check_story(story(found), record)
    with pytest.raises(ValueError, match="no longer fits its scenario no_fault"):
        script.check_story(story(other), record)


def test_story_of_a_scenario_that_does_not_exist_stops_the_export(
    script: ModuleType,
    small_config_dir: Path,
    small_study: DiagnosisStudy,
    tmp_path: Path,
) -> None:
    copy = tmp_path / "configs"
    shutil.copytree(small_config_dir, copy)
    explorer = read_yaml(copy / "explorer.yaml")
    explorer["stories"][1]["step"] = 2
    (copy / "explorer.yaml").write_text(yaml.safe_dump(explorer), encoding="utf-8")

    with pytest.raises(ValueError, match=r"do not exist.*encoder_offset_joint_1-02"):
        script.scenario_files(script.load_workbench(copy), small_study)


def test_export_never_changes_the_recorded_answers(
    script: ModuleType, tmp_path: Path
) -> None:
    texts = {"meta.json": "{}\n", "films/no_fault.json": "{}\n"}

    first = script.write_files(tmp_path, texts)
    answers = tmp_path / "assistant_answers.json"
    assert answers in first
    assert answers.read_text(encoding="utf-8") == "[]\n"

    answers.write_text('[{"scenario":"no_fault"}]\n', encoding="utf-8")
    second = script.write_files(tmp_path, texts)
    assert answers not in second
    assert answers.read_text(encoding="utf-8") == '[{"scenario":"no_fault"}]\n'
    assert (tmp_path / "films" / "no_fault.json").read_text(encoding="utf-8") == "{}\n"


# --- The shipped data ---------------------------------------------------------


def test_shipped_data_are_small_and_name_no_folder_and_no_user() -> None:
    texts = file_texts(SHIPPED_DATA_DIR)
    sizes = {name: len(text.encode()) for name, text in texts.items()}
    forbidden = [str(Path.home()), getpass.getuser(), "/Users/", "/home/", "/tmp"]

    assert "scenarios.json" in texts
    assert sum(sizes.values()) <= MAX_TOTAL_BYTES
    assert max(sizes.values()) <= MAX_FILE_BYTES
    for name, text in texts.items():
        json.loads(text)
        assert [word for word in forbidden if word in text] == [], name


def test_shipped_stories_are_those_of_the_settings(config_dir: Path) -> None:
    config = load_explorer_config(config_dir / "explorer.yaml")
    scenarios = read_json(SHIPPED_DATA_DIR / "scenarios.json")
    documents = read_json(SHIPPED_DATA_DIR / "assistant_documents.json")
    known = by_id(scenarios)

    expected = [story.scenario for story in config.stories]
    assert [story["scenario"] for story in scenarios["stories"]] == expected
    assert [story["scenario"] for story in documents] == expected
    for story in config.stories:
        assert story.expect is not None
        scenario = known[story.scenario]
        assert scenario["failed_tests"] == [t.value for t in story.expect.failed_tests]
        assert scenario["classifier"]["verdict"] == story.expect.verdict


def test_shipped_answers_are_about_the_shipped_documents() -> None:
    answers = read_json(SHIPPED_DATA_DIR / "assistant_answers.json")
    documents = {
        story["scenario"]: assistant.build_context(story["document"])
        for story in read_json(SHIPPED_DATA_DIR / "assistant_documents.json")
    }

    for entry in answers:
        sent = documents[entry["scenario"]]
        assert entry["document_sha256"] == hashlib.sha256(sent.encode()).hexdigest()
        assert (entry["answer"] is None) != (entry["failure"] is None)


# --- The recorder -------------------------------------------------------------


def text_event(text: str) -> SimpleNamespace:
    """Return the stream event that carries one piece of text of the answer."""
    return SimpleNamespace(type="text", text=text, replayed=None)


def block_start(kind: str) -> SimpleNamespace:
    """Return the stream event that opens a content block of ``kind``."""
    block = SimpleNamespace(type=kind)
    return SimpleNamespace(type="content_block_start", content_block=block)


@dataclass
class Script:
    """What the fake service does: the answer it streams and how it ends.

    ``events`` replaces the events that the stream would make of ``chunks``.
    """

    chunks: Sequence[str] = ()
    stop_reason: str | None = "end_turn"
    error_on_open: Exception | None = None
    error_in_stream: Exception | None = None
    events: Sequence[SimpleNamespace] | None = None


class FakeStream:
    """An open stream that replays the script."""

    def __init__(self, script: Script) -> None:
        self._script = script

    def __iter__(self) -> Iterator[SimpleNamespace]:
        """Yield the scripted events, then raise the scripted error if any."""
        if self._script.events is not None:
            yield from self._script.events
        else:
            yield SimpleNamespace(type="message_start")
            yield block_start("text")
            yield from (text_event(chunk) for chunk in self._script.chunks)
            yield SimpleNamespace(type="content_block_stop")
        if self._script.error_in_stream is not None:
            raise self._script.error_in_stream

    def get_final_message(self) -> SimpleNamespace:
        """Return a final message with the scripted stop reason."""
        return SimpleNamespace(stop_reason=self._script.stop_reason)


@dataclass
class FakeMessages:
    """The Messages resource: records each request and opens a fake stream."""

    script: Script
    requests: list[dict[str, Any]] = field(default_factory=list)

    @contextmanager
    def stream(self, **request: Any) -> Iterator[FakeStream]:
        """Record ``request``, raise the scripted error if any, open the stream."""
        self.requests.append(request)
        if self.script.error_on_open is not None:
            raise self.script.error_on_open
        yield FakeStream(self.script)


class FakeClient:
    """A client with only what the recorder uses; it reaches no service."""

    def __init__(self, script: Script) -> None:
        self.messages = FakeMessages(script)
        self.beta = SimpleNamespace(messages=self.messages)
        self.closed = False

    def close(self) -> None:
        """Note that the recorder closed the client."""
        self.closed = True


@dataclass
class Factory:
    """Stands in for ``make_client``: hands out one fake client, notes the keys."""

    client: FakeClient
    keys: list[str] = field(default_factory=list)

    def __call__(self, api_key: str) -> FakeClient:
        """Note ``api_key`` and return the fake client."""
        self.keys.append(api_key)
        return self.client


STORIES: list[dict[str, Any]] = [
    {
        "scenario": "no_fault",
        "title": "Nothing is broken",
        "document": {"end_to_end": {"total_mm": 0.2185, "passed": True}},
    },
    {
        "scenario": "tool_offset-05",
        "title": "A pair <the network> confuses",
        "document": {"end_to_end": {"total_mm": 0.41, "passed": True}},
    },
]


@pytest.fixture
def project(
    recorder: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """Return a temporary project folder that the recorder takes for its own.

    It holds a data folder with two stories and no API key; the environment
    holds no key either, so no test can pick up a real one.
    """
    monkeypatch.delenv(assistant.API_KEY_VARIABLE, raising=False)
    monkeypatch.setattr(recorder, "REPO_ROOT", tmp_path)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "assistant_documents.json").write_text(
        json.dumps(STORIES), encoding="utf-8"
    )
    return tmp_path


def record_arguments(project: Path) -> list[str]:
    return ["--data-dir", str(project / "data"), "--date", RECORDING_DATE]


def test_recorder_writes_one_answer_per_story(
    recorder: ModuleType, project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (project / assistant.API_KEY_FILE).write_text(FAKE_KEY + "\n", encoding="utf-8")
    factory = Factory(FakeClient(Script(chunks=ANSWER_CHUNKS)))

    recorder.main(record_arguments(project), factory)

    written = (project / "data" / "assistant_answers.json").read_text(encoding="utf-8")
    contexts = [assistant.build_context(story["document"]) for story in STORIES]
    assert json.loads(written) == [
        {
            "scenario": story["scenario"],
            "title": story["title"],
            "question": assistant.DEFAULT_QUESTION,
            "model": assistant.MODEL,
            "recorded_on": RECORDING_DATE,
            "document_sha256": hashlib.sha256(context.encode()).hexdigest(),
            "answer": "".join(ANSWER_CHUNKS),
            "failure": None,
        }
        for story, context in zip(STORIES, contexts, strict=True)
    ]
    assert factory.keys == [FAKE_KEY]
    assert factory.client.closed
    requests = factory.client.messages.requests
    assert [request["model"] for request in requests] == [assistant.MODEL] * 2
    for request, context in zip(requests, contexts, strict=True):
        (message,) = request["messages"]
        results, question = message["content"]
        assert context in results["text"]
        assert question["text"] == assistant.DEFAULT_QUESTION
    assert FAKE_KEY not in written
    assert FAKE_KEY not in "".join(capsys.readouterr())


def failure_scripts() -> list[tuple[Script, list[str], str]]:
    """Return scripted endings with the reasons and the text they must leave."""
    handed_over = [block_start("fallback"), block_start("text"), text_event("Sure.")]
    return [
        (
            Script(chunks=["Part of "], stop_reason="refusal"),
            ["The model declined to answer."],
            assistant.REFUSAL_MESSAGE,
        ),
        (
            Script(chunks=["Part of "], stop_reason="max_tokens"),
            ["The answer reached its length limit and was cut short."],
            assistant.TRUNCATION_NOTE,
        ),
        (
            Script(error_on_open=anthropic.APIConnectionError(request=REQUEST)),
            ["The request to the assistant service failed."],
            "could not be reached",
        ),
        (
            Script(
                chunks=["Part of "],
                error_in_stream=anthropic.APITimeoutError(request=REQUEST),
            ),
            ["The request to the assistant service failed."],
            "took too long",
        ),
        (Script(chunks=[]), ["The model returned no text."], assistant.NO_TEXT_MESSAGE),
        (
            Script(events=handed_over),
            [
                "The service handed the question to a substitute model, so the "
                "text is not an answer of the named model."
            ],
            "Sure.",
        ),
        (
            Script(chunks=["Part of "], error_in_stream=RuntimeError("not a stream")),
            [
                "The request to the assistant service failed.",
                "The assistant failed unexpectedly.",
            ],
            assistant.UNEXPECTED_FAILURE_MESSAGE,
        ),
    ]


@pytest.mark.parametrize(("script", "reasons", "shown"), failure_scripts())
def test_recorder_does_not_count_a_failure_as_an_answer(
    recorder: ModuleType,
    project: Path,
    script: Script,
    reasons: list[str],
    shown: str,
) -> None:
    (project / assistant.API_KEY_FILE).write_text(FAKE_KEY + "\n", encoding="utf-8")
    factory = Factory(FakeClient(script))

    with pytest.raises(SystemExit, match="No answer was recorded for: no_fault"):
        recorder.main(record_arguments(project), factory)

    entries = read_json(project / "data" / "assistant_answers.json")
    assert [entry["scenario"] for entry in entries] == ["no_fault", "tool_offset-05"]
    for entry in entries:
        assert entry["answer"] is None
        assert entry["failure"]["reasons"] == reasons
        assert shown in entry["failure"]["shown"]
    assert factory.client.closed


def test_recorder_stops_with_a_plain_message_without_a_key(
    recorder: ModuleType, project: Path
) -> None:
    factory = Factory(FakeClient(Script(chunks=ANSWER_CHUNKS)))

    with pytest.raises(SystemExit) as stopped:
        recorder.main(record_arguments(project), factory)

    assert stopped.value.code == assistant.UNAVAILABLE_MESSAGE
    assert factory.keys == []
    assert not (project / "data" / "assistant_answers.json").exists()


def test_dry_run_prints_the_documents_and_sends_nothing(
    recorder: ModuleType, project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (project / assistant.API_KEY_FILE).write_text(FAKE_KEY + "\n", encoding="utf-8")
    factory = Factory(FakeClient(Script(chunks=ANSWER_CHUNKS)))

    recorder.main(["--data-dir", str(project / "data"), "--dry-run"], factory)

    printed = capsys.readouterr().out
    for story in STORIES:
        assert assistant.build_context(story["document"]) in printed
        assert f"scenario: {story['scenario']}" in printed
    assert assistant.DEFAULT_QUESTION in printed
    assert "2 request(s) would be sent; nothing was sent." in printed
    assert FAKE_KEY not in printed
    assert factory.keys == []
    assert factory.client.messages.requests == []
    assert not (project / "data" / "assistant_answers.json").exists()


@pytest.mark.parametrize("date", [None, "25.12.2026", "2026-13-01"])
def test_recorder_needs_the_date_of_the_recording(
    recorder: ModuleType, project: Path, date: str | None
) -> None:
    (project / assistant.API_KEY_FILE).write_text(FAKE_KEY + "\n", encoding="utf-8")
    factory = Factory(FakeClient(Script(chunks=ANSWER_CHUNKS)))
    arguments = ["--data-dir", str(project / "data")]

    with pytest.raises(SystemExit):
        recorder.main(
            arguments if date is None else [*arguments, "--date", date], factory
        )

    assert factory.keys == []
    assert factory.client.messages.requests == []


def test_recorder_needs_the_documents_of_the_export(
    recorder: ModuleType, project: Path
) -> None:
    (project / "data" / "assistant_documents.json").unlink()
    factory = Factory(FakeClient(Script(chunks=ANSWER_CHUNKS)))

    with pytest.raises(SystemExit, match="make explorer-data"):
        recorder.main(record_arguments(project), factory)

    assert factory.keys == []


def test_recorder_takes_the_documents_that_the_export_wrote(
    recorder: ModuleType, exported: Path
) -> None:
    stories = recorder.read_stories(exported)
    client = FakeClient(Script(chunks=ANSWER_CHUNKS))

    entries = recorder.record(stories, client, RECORDING_DATE)

    assert [entry["scenario"] for entry in entries] == [
        NO_FAULT_SCENARIO,
        scenario_id(STORY_FAULT, 1),
    ]
    assert all(entry["answer"] == "".join(ANSWER_CHUNKS) for entry in entries)
    assert len(client.messages.requests) == len(stories)


# --- The recorder with the real SDK client, answered in-process ---------------


def server_sent_events(blocks: Sequence[dict[str, object]], stop_reason: str) -> bytes:
    """Return the event stream of an answer of ``blocks``, as the service sends it."""
    message: dict[str, object] = {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": assistant.MODEL,
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 0},
    }
    ending = {"stop_reason": stop_reason, "stop_sequence": None}
    events: list[dict[str, object]] = [
        {"type": "message_start", "message": message},
        *blocks,
        {"type": "message_delta", "delta": ending, "usage": {"output_tokens": 5}},
        {"type": "message_stop"},
    ]
    lines = (
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
    )
    return "".join(lines).encode()


def text_block(index: int, chunks: Sequence[str]) -> list[dict[str, object]]:
    """Return the events of a block of text at ``index`` of the answer."""
    start = {"type": "text", "text": ""}
    return [
        {"type": "content_block_start", "index": index, "content_block": start},
        *(
            {
                "type": "content_block_delta",
                "index": index,
                "delta": {"type": "text_delta", "text": chunk},
            }
            for chunk in chunks
        ),
        {"type": "content_block_stop", "index": index},
    ]


def handover_block(index: int) -> list[dict[str, object]]:
    """Return the events of the block at which a substitute model takes over.

    The fields are those of the SDK's type for this block; no response of
    the service was recorded.
    """
    block = {
        "type": "fallback",
        "from": {"model": assistant.MODEL},
        "to": {"model": "substitute-model-of-the-tests"},
        "trigger": {"type": "refusal", "category": None},
    }
    return [
        {"type": "content_block_start", "index": index, "content_block": block},
        {"type": "content_block_stop", "index": index},
    ]


def sdk_client(response: httpx2.Response) -> anthropic.Anthropic:
    """Return the real SDK client, answered in-process with ``response``."""
    transport = httpx2.MockTransport(lambda _request: response)
    return anthropic.Anthropic(
        api_key=FAKE_KEY,
        max_retries=0,
        http_client=anthropic.DefaultHttpxClient(transport=transport),
    )


def event_stream(
    blocks: Sequence[dict[str, object]], stop_reason: str
) -> httpx2.Response:
    """Return a successful response that streams ``blocks`` as events."""
    return httpx2.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content=server_sent_events(blocks, stop_reason),
    )


def test_recorder_keeps_an_answer_that_the_sdk_streams(recorder: ModuleType) -> None:
    response = event_stream(text_block(0, ANSWER_CHUNKS), "end_turn")

    (entry,) = recorder.record(STORIES[:1], sdk_client(response), RECORDING_DATE)

    assert entry["answer"] == "".join(ANSWER_CHUNKS)
    assert entry["failure"] is None


def test_recorder_sees_a_substitute_model_that_answers_from_the_start(
    recorder: ModuleType,
) -> None:
    blocks = [*handover_block(0), *text_block(1, ANSWER_CHUNKS)]
    response = event_stream(blocks, "end_turn")

    (entry,) = recorder.record(STORIES[:1], sdk_client(response), RECORDING_DATE)

    assert entry["answer"] is None
    assert entry["failure"]["reasons"] == [recorder.SUBSTITUTE_ANSWERED]
    assert entry["failure"]["shown"] == "".join(ANSWER_CHUNKS)


def test_recorder_records_a_rejected_key_as_a_failure(recorder: ModuleType) -> None:
    error = {"type": "authentication_error", "message": f"invalid key {FAKE_KEY}"}
    response = httpx2.Response(401, json={"type": "error", "error": error})

    (entry,) = recorder.record(STORIES[:1], sdk_client(response), RECORDING_DATE)

    assert entry["answer"] is None
    assert entry["failure"]["reasons"] == [recorder.SERVICE_FAILED]
    assert FAKE_KEY not in json.dumps(entry)
