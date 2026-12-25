"""Compute the data behind the explorer page and write it as JSON files.

The static page of ``docs/explorer/`` installs nothing and computes nothing:
every number it shows is computed here, from the configuration files and the
seeds they hold, and written into ``docs/explorer/data/``. Two runs on the
same machine write the same bytes: keys are sorted, real numbers are rounded
to a fixed number of decimal places, and no file holds a time, a path or the
name of a computer. ``docs/explorer/DATA.md`` describes every file.

The parts, in the order in which they are computed:

* the classifier study of ``diagnosis.yaml``, whose full model answers the
  scenarios;
* the scenarios: one machine at the nominal error budget, without a fault
  and with every fault at every magnitude of the grid of ``coverage.yaml``,
  each computed as the dashboard computes its page;
* the coverage analysis of ``coverage.yaml``;
* the error budget study, the end-to-end histogram and the comparison of a
  systematic with a random error, as ``scripts/make_figures.py`` runs them.

The answers of the plain-language assistant are not computed here: they are
recorded by ``scripts/record_assistant_answers.py``, which is kept out of the
repository because it calls a paid service, and this script never changes
their file. Lengths in mm; a probability is a fraction of one.
"""

import argparse
import importlib.metadata
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from radotester.coverage.analysis import (
    CoverageAnalysis,
    coverage_analysis,
    load_coverage_study,
)
from radotester.coverage.config import CoverageRunConfig, load_coverage_config
from radotester.coverage.detection import fault_magnitudes
from radotester.coverage.dosimetry import DoseEffect, FaultSlip, ranked
from radotester.diagnose.dataset import NO_FAULT_CLASS, NO_FAULT_KEY, NO_FAULT_LABEL
from radotester.diagnose.evaluate import proportion, wilson_interval
from radotester.diagnose.model import diagnose
from radotester.diagnose.settings import DiagnosisSettings, load_diagnosis_settings
from radotester.diagnose.study import DiagnosisStudy, ModelScore, diagnosis_study
from radotester.diagnose.survey import NodeSurvey, node_survey, survey_features
from radotester.dose.film import isodose_centroid_mm
from radotester.dose.model import FilmPlane
from radotester.errors.faults import Fault
from radotester.errors.sources import ErrorSource
from radotester.explorer import (
    NO_FAULT_SCENARIO,
    ExplorerConfig,
    StoryConfig,
    canonical_json,
    encode_film,
    encode_misses,
    film_window,
    load_explorer_config,
    proportion_entry,
    scenario_id,
)
from radotester.montecarlo.budget import BUDGET_SOURCES
from radotester.montecarlo.e2e import draw_error_samples, nominal_run, summarize_totals
from radotester.montecarlo.sensitivity import BudgetStudy, SobolIndices, budget_study
from radotester.montecarlo.systematic_random import (
    Delivery,
    DeliveryComparison,
    compare_deliveries,
)
from radotester.qa.checks import PER_CENT
from radotester.qa.result import QATest
from radotester.simulation import planned_target_pose
from radotester.transforms import FloatArray
from radotester.viz.figures_config import (
    FiguresConfig,
    histogram_run_settings,
    load_figures_config,
    study_settings,
)

# The helper modules of the dashboard are plain modules beside its script.
# Streamlit finds them because it puts the folder of the script on the import
# path; this script does the same, so that a scenario is computed by the very
# functions that compute the page of the dashboard.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import dashboard_diagnosis
import dashboard_model
import dashboard_wording

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
OUT_DIR = REPO_ROOT / "docs" / "explorer" / "data"

PACKAGE = "radotester"
EXPLORER_FILE = "explorer.yaml"
COVERAGE_FILE = "coverage.yaml"
FIGURES_FILE = "figures.yaml"

# The files written, by the part of the page each is for. The films of the
# scenarios are written one file per fault into the folder of films, so that
# the page loads those of the fault it shows.
META_FILE = "meta.json"
SCENARIOS_FILE = "scenarios.json"
COVERAGE_OUT_FILE = "coverage.json"
CLASSIFIER_FILE = "classifier.json"
BUDGET_FILE = "budget.json"
DOCUMENTS_FILE = "assistant_documents.json"
FILM_DIR = "films"
JSON_SUFFIX = ".json"

# The recorded answers of the assistant. This script writes the file once,
# without any answer, and never again.
ANSWERS_FILE = "assistant_answers.json"
NO_ANSWERS = "[]\n"

# How a test passes: a length strictly below its limit, the passing rate of
# the delivery QA strictly above it (radotester.qa.result.QAResult).
PASSES_BELOW = "below"
PASSES_ABOVE = "above"

# Entries of the dashboard's summary of one QA test that say the same for
# every machine; the page reads them once, from the list of tests.
READING_WORDS = ("label", "technical", "interval", "interval_days")

# The three cases of the systematic against random comparison, by the name
# of the delivery in ``DeliveryComparison``.
BLUR_CASES = ("plan", "systematic", "random")

ROOM_FRAME_NOTE = (
    "Room frame, mm: the origin is the planned target centre, +z points up, "
    "+y toward the head end of the couch and +x to the side. Every beam is "
    "aimed from its source position at the origin."
)
MODEL_NOTE = (
    "The answers come from the network of the classifier study, fitted on "
    "the full training set of configs/diagnosis.yaml. Its numbers here were "
    "measured on held-out simulated surveys. The dashboard trains a smaller "
    "network at start-up; docs/model_card.md gives its numbers."
)
SCHEME_NOTE = (
    "One machine is drawn from the nominal error budget with the scenario "
    "seed, exactly as the dashboard draws its machine for that seed with "
    "every slider at 1. Every scenario uses that machine, the same noise of "
    "its two deliveries and the same noise of its node survey; only the "
    "fault and its magnitude differ. The direction, sign or choice that a "
    "fault leaves open is drawn from the seed too, and is the same at every "
    "magnitude of that fault. This is one example machine: the coverage "
    "analysis says how often a result occurs over many machines."
)
FILM_ORDER_NOTE = (
    "One byte per pixel, row after row. Rows run along the v axis of the "
    "film and columns along its u axis, both from -view_half_width_mm to "
    "+view_half_width_mm in steps of pixel_mm; draw row 0 at the bottom to "
    "have +v point up. A byte divided by levels_per_unit is the dose as a "
    "fraction of the largest planned dose in the target."
)
SURVEY_LAYOUT_NOTE = (
    "beam and laser each hold 2 values per node, node after node in the "
    "order of the nodes of meta.json: the miss along the x and then along "
    "the y axis of that beam's own source frame, both across the beam, in "
    "units of miss_step_mm. beam is the miss of the image-guided radiation "
    "beam from the centre of a ball target, laser the miss of the alignment "
    "laser from a fixed point without imaging; both include the survey's "
    "measurement noise. stereo_gap_mm holds, per fiducial, the signed "
    "distance in mm between its two X-ray lines of sight, averaged over the "
    "acquisitions."
)
COVERAGE_NOTES = {
    "detection": (
        "A test detects a fault at a magnitude when it fails, or cannot be "
        "read, in at least the fraction detection_level of its trials."
    ),
    "trials": (
        "Every trial is its own machine drawn from the nominal error budget. "
        "The first paired_trial_count trials run all five tests on the same "
        "machine with the same noise; the tests that need no film have "
        "further trials, so the trial counts differ between the tests."
    ),
    "undecided": (
        "An entry is undecided when another run with other random draws "
        "could give another entry. Where a test detects the fault, that is "
        "when the Wilson interval of its share of failed trials, at "
        "confidence_level, contains detection_level at the smallest "
        "detectable magnitude or at the step of the grid below it. Where a "
        "test does not detect the fault, it is when that interval contains "
        "detection_level at the magnitude of its highest probability."
    ),
    "days": (
        "days_at_largest is the delay until the next run of the most "
        "frequent test that detects the fault at its largest magnitude. It "
        "is not the longest time that a fault can stay unnoticed: the "
        "occurrences that this test misses can stay unnoticed longer."
    ),
    "slip": (
        "Each fault is taken at the largest magnitude of its grid at which "
        "no single test detects it. 'passed' describes the paired trials "
        "that pass all five tests there and 'all_trials' every paired "
        "trial. These are sample values of this run, not bounds. In a trial "
        "that passes the end-to-end test the dose shift lies below the "
        "tolerance of that test by construction."
    ),
}

Document = dict[str, Any]
ResultT = TypeVar("ResultT")


@dataclass(frozen=True, eq=False)
class Workbench:
    """Everything read once from the configuration files of one export.

    Attributes
    ----------
    config_dir
        The folder of the configuration files.
    explorer
        Seeds, encodings, stories and quoted passages of ``explorer.yaml``.
    bench
        The simulator, the nominal error budget (mm, rad, px), the QA tests
        and the fault catalogue, as the dashboard loads them.
    coverage
        The run of the coverage analysis; its number of magnitude steps is
        the grid of the scenarios too.
    figures
        The runs of the error budget study, of the end-to-end histogram and
        of the systematic against random comparison.
    diagnosis
        Sizes, candidates and levels of the classifier study.
    """

    config_dir: Path
    explorer: ExplorerConfig
    bench: dashboard_model.Bench
    coverage: CoverageRunConfig
    figures: FiguresConfig
    diagnosis: DiagnosisSettings


def load_workbench(config_dir: Path) -> Workbench:
    """Read the configuration files in ``config_dir`` and assemble the workbench."""
    return Workbench(
        config_dir,
        load_explorer_config(config_dir / EXPLORER_FILE),
        dashboard_model.load_bench(config_dir),
        load_coverage_config(config_dir / COVERAGE_FILE).run,
        load_figures_config(config_dir / FIGURES_FILE),
        load_diagnosis_settings(config_dir),
    )


def magnitude_grid(work: Workbench) -> FloatArray:
    """Return the grid of magnitudes of each fault, each in the fault's unit.

    Shape (n_faults, steps + 1), the grid of the coverage analysis: step
    zero is no fault and the last step the largest magnitude of the fault.
    """
    return fault_magnitudes(work.bench.faults, work.coverage.magnitude_steps)


# --- The scenarios ----------------------------------------------------------------


def survey_classifier(
    work: Workbench, study: DiagnosisStudy
) -> dashboard_diagnosis.SurveyClassifier:
    """Return the full model of ``study`` as the diagnosis panel takes a classifier."""
    config = work.diagnosis.config
    return dashboard_diagnosis.SurveyClassifier(
        study.diagnoser, config.survey.measurement_noise_mm, config.data.lower_fraction
    )


def scenario_settings(
    work: Workbench, fault: Fault | None, magnitude: float
) -> dashboard_model.Settings:
    """Return the sidebar of the dashboard that one scenario stands for.

    Every error source is at its nominal size and the seed is the scenario
    seed; ``magnitude`` is in the unit of ``fault`` and is ignored without
    one.
    """
    nominal = dashboard_model.nominal_settings(work.explorer.scenario_seed)
    if fault is None:
        return nominal
    return dashboard_model.Settings(
        nominal.scales, nominal.seed, fault.key, float(magnitude)
    )


def scenario_survey(
    work: Workbench,
    classifier: dashboard_diagnosis.SurveyClassifier,
    inputs: dashboard_model.PanelInputs,
) -> NodeSurvey:
    """Return the node survey that the diagnosis panel takes of ``inputs``, mm.

    The localisation noise and then the measurement noise are drawn from the
    survey stream of the seed, as ``dashboard_diagnosis.survey_diagnosis``
    draws them, so the classifier's answer to this survey is the answer of
    that function.

    Raises
    ------
    ValueError
        If the survey cannot be taken, as ``node_survey`` states.
    """
    streams = dashboard_model.seed_streams(inputs.settings.seed)
    rng = streams[dashboard_diagnosis.SURVEY_STREAM]
    simulator = work.bench.simulator
    noise = simulator.draw_noise(rng)
    return node_survey(
        simulator.room, inputs.state, noise, classifier.measurement_noise_mm, rng
    )


def film_offsets_mm(
    work: Workbench, evaluation: dashboard_model.Evaluation
) -> Document | None:
    """Return the offset of the delivered dose on each film, by film name, mm.

    The two numbers of a film are the components along its u and its v axis
    of the centroid of the delivered dose less that of the planned dose, as
    the end-to-end test reads them; ``None`` when that test could not be
    read.
    """
    if evaluation.films is None or evaluation.e2e is None:
        return None
    simulator = work.bench.simulator
    level = simulator.dose.metric.isodose_level
    return {
        film.name: (
            isodose_centroid_mm(film, delivered, level)
            - isodose_centroid_mm(film, planned, level)
        ).tolist()
        for film, planned, delivered in zip(
            simulator.dose.films, simulator.planned_films, evaluation.films, strict=True
        )
    }


def encoded_films(work: Workbench, doses: Sequence[FloatArray]) -> Document:
    """Return the doses of the analysis films as text, by film name.

    ``doses`` holds the dose on each analysis film, shape (rows, cols) each;
    the view of ``explorer.yaml`` is cut out of each and written as
    ``encode_film`` states, relative to the largest planned dose in the
    target.

    Raises
    ------
    ValueError
        If the view does not fit a film or a dose does not fit one byte.
    """
    simulator = work.bench.simulator
    settings = work.explorer.films
    encoded = {}
    for film, dose in zip(simulator.dose.films, doses, strict=True):
        window = film_window(film, settings.view_half_width_mm)
        fraction = dose[window, window] / simulator.planned_max
        encoded[film.name] = encode_film(fraction, settings.levels_per_unit)
    return encoded


def film_encoding(work: Workbench) -> Document:
    """Return how the films are written, and what a page needs to draw them."""
    simulator = work.bench.simulator
    dose = simulator.dose
    settings = work.explorer.films
    films = dose.films
    window = film_window(films[0], settings.view_half_width_mm)
    side = window.stop - window.start
    level = dose.metric.isodose_level
    return {
        "planes": [
            {
                "name": film.name,
                "u_axis": film.u_axis.tolist(),
                "v_axis": film.v_axis.tolist(),
                "planned_centroid_uv_mm": isodose_centroid_mm(
                    film, planned, level
                ).tolist(),
            }
            for film, planned in zip(films, simulator.planned_films, strict=True)
        ],
        "shape": [side, side],
        "pixel_mm": films[0].pixel_mm,
        "view_half_width_mm": settings.view_half_width_mm,
        "film_half_width_mm": films[0].half_width_mm,
        "levels_per_unit": settings.levels_per_unit,
        "isodose_level": level,
        "target_radius_mm": dose.ball.radius_mm,
        "order": FILM_ORDER_NOTE,
    }


def answer_entry(work: Workbench, summary: Document) -> Document:
    """Return the classifier's answer as the page shows it, from its summary.

    ``summary`` is what ``dashboard_diagnosis.diagnosis_summary`` returns;
    the most probable classes are kept with their probabilities, and the
    group of the first of them, that class included.
    """
    top = summary["ranked"][: work.explorer.top_class_count]
    first = summary["ranked"][0]["key"]
    return {
        "top": [
            {"key": entry["key"], "probability": entry["probability"]} for entry in top
        ],
        "group": [first, *(entry["key"] for entry in summary["confused_with"])],
        "group_probability": summary["group_probability"],
        "abstains": summary["abstains"],
        "injected": summary["injected"]["key"],
        "verdict": summary["verdict"],
        "within_training_range": summary["within_training_range"],
    }


@dataclass(frozen=True, eq=False)
class ScenarioRecord:
    """One scenario: what the page shows of it and what the assistant is given.

    Attributes
    ----------
    entry
        The scenario as it is written into the scenario file: its settings,
        the end-to-end result in mm, the five QA tests, the node survey and
        the classifier's answer.
    films
        The delivered dose on each analysis film as text, by film name, or
        ``None`` when the delivery failed.
    document
        The results document of the dashboard for this machine, with the
        diagnosis: what the assistant is given.
    """

    entry: Document
    films: Document | None
    document: Document


def scenario_record(
    work: Workbench,
    classifier: dashboard_diagnosis.SurveyClassifier,
    fault: Fault | None,
    step: int,
    magnitude: float,
) -> ScenarioRecord:
    """Return the scenario of ``fault`` at ``magnitude``, step ``step`` of its grid.

    The machine, its films, its end-to-end result and its five QA tests are
    those of ``dashboard_model.evaluate`` for the settings of the scenario;
    the classifier's answer is that of the diagnosis panel. A survey that
    cannot be taken leaves the survey and the answer empty.
    """
    bench = work.bench
    settings = scenario_settings(work, fault, magnitude)
    evaluation = dashboard_model.evaluate(bench, settings)
    results = dashboard_model.results_summary(bench, settings, evaluation)
    tried = evaluation.trial
    inputs = dashboard_model.PanelInputs(
        bench.simulator, settings, tried.state, tried.noise, results
    )
    survey_entry: Document | None = None
    diagnosis: Document | None = None
    try:
        survey = scenario_survey(work, classifier, inputs)
    except ValueError:
        pass
    else:
        step_mm = work.explorer.survey.miss_step_mm
        survey_entry = {
            "beam": encode_misses(survey.beam_miss_mm, step_mm),
            "laser": encode_misses(survey.laser_miss_mm, step_mm),
            "stereo_gap_mm": survey.stereo_gap_mm.tolist(),
        }
        answer = diagnose(classifier.diagnoser, survey_features(survey))
        diagnosis = dashboard_diagnosis.diagnosis_summary(
            classifier, answer, results["settings"]
        )
    readings = [
        {key: value for key, value in reading.items() if key not in READING_WORDS}
        for reading in results["qa"]
    ]
    entry = {
        "id": scenario_id(None if fault is None else fault.key, step),
        "fault": None if fault is None else fault.key,
        "step": step,
        "magnitude": 0.0 if fault is None else float(magnitude),
        "unit": None if fault is None else fault.unit,
        "end_to_end": {
            **results["end_to_end"],
            "film_offsets_mm": film_offsets_mm(work, evaluation),
        },
        "qa": readings,
        "failed_tests": [
            reading["test"] for reading in readings if not reading["passed"]
        ],
        "survey": survey_entry,
        "classifier": None if diagnosis is None else answer_entry(work, diagnosis),
    }
    films = None if evaluation.films is None else encoded_films(work, evaluation.films)
    document = dashboard_diagnosis.with_diagnosis(results, diagnosis)
    return ScenarioRecord(entry, films, document)


def check_story(story: StoryConfig, record: ScenarioRecord) -> None:
    """Check that the scenario of ``story`` shows what the story expects.

    Raises
    ------
    ValueError
        If the tests that fail, or the verdict on the classifier's answer,
        are not those that the story states.
    """
    if story.expect is None:
        return
    entry = record.entry
    answer = entry["classifier"]
    found = (entry["failed_tests"], None if answer is None else answer["verdict"])
    failed = [test.value for test in story.expect.failed_tests]
    expected = (failed, story.expect.verdict)
    if found != expected:
        raise ValueError(
            f"the story '{story.title}' no longer fits its scenario {entry['id']}: "
            f"it expects the failed tests and the verdict {expected}, and the "
            f"scenario shows {found}; choose another scenario in {EXPLORER_FILE}"
        )


@dataclass(frozen=True, eq=False)
class ScenarioFiles:
    """The files of the scenarios, each as a document, by file name.

    Attributes
    ----------
    scenarios
        The scenario file: how the scenarios were made and every scenario
        without its films.
    films
        The film files by their path below the data folder: one per fault
        and one for the machine without a fault, which also holds the
        planned films.
    documents
        For every story, the results document that the assistant is given.
    """

    scenarios: Document
    films: dict[str, Document]
    documents: list[Document]


def film_file(fault_key: str | None) -> str:
    """Return the path, below the data folder, of the films of one fault."""
    name = NO_FAULT_SCENARIO if fault_key is None else fault_key
    return f"{FILM_DIR}/{name}{JSON_SUFFIX}"


def scenario_files(work: Workbench, study: DiagnosisStudy) -> ScenarioFiles:
    """Compute every scenario and return the documents of its files.

    The scenarios are the machine without a fault and, for every fault of
    the catalogue, every magnitude of its grid above zero, in this order.

    Raises
    ------
    ValueError
        If a story names a scenario that does not exist or that no longer
        shows what the story expects, or a film cannot be written.
    """
    classifier = survey_classifier(work, study)
    bench = work.bench
    encoding = film_encoding(work)
    fault_free = scenario_record(work, classifier, None, 0, 0.0)
    records = {fault_free.entry["id"]: fault_free}
    films: dict[str, Document] = {
        film_file(None): {
            "encoding": encoding,
            "fault": None,
            "planned": encoded_films(work, bench.simulator.planned_films),
            "scenarios": {fault_free.entry["id"]: fault_free.films},
        }
    }
    for fault, magnitudes in zip(bench.faults, magnitude_grid(work), strict=True):
        of_fault = [
            scenario_record(work, classifier, fault, step, float(magnitude))
            for step, magnitude in enumerate(magnitudes[1:], start=1)
        ]
        records.update({record.entry["id"]: record for record in of_fault})
        films[film_file(fault.key)] = {
            "encoding": encoding,
            "fault": fault.key,
            "scenarios": {record.entry["id"]: record.films for record in of_fault},
        }
    stories = work.explorer.stories
    unknown = [story.scenario for story in stories if story.scenario not in records]
    if unknown:
        raise ValueError(f"the stories name scenarios that do not exist: {unknown}")
    for story in stories:
        check_story(story, records[story.scenario])
    return ScenarioFiles(
        scenarios_document(work, classifier, [r.entry for r in records.values()]),
        films,
        [
            {
                "scenario": story.scenario,
                "title": story.title,
                "document": records[story.scenario].document,
            }
            for story in stories
        ],
    )


def scenarios_document(
    work: Workbench,
    classifier: dashboard_diagnosis.SurveyClassifier,
    entries: Sequence[Document],
) -> Document:
    """Return the scenario file: how the scenarios were made, then ``entries``."""
    bench = work.bench
    diagnoser = classifier.diagnoser
    metric = bench.simulator.dose.metric
    return {
        "about": dashboard_wording.DISCLAIMER,
        "seed": work.explorer.scenario_seed,
        "scheme": SCHEME_NOTE,
        "end_to_end": {
            "tolerance_mm": bench.program.config.end_to_end.tolerance_mm,
            "planned_blur_mm": bench.planned_blur_mm,
            "blur_levels": list(metric.penumbra_levels),
        },
        "films": film_encoding(work),
        "film_files": {
            NO_FAULT_SCENARIO: film_file(None),
            **{fault.key: film_file(fault.key) for fault in bench.faults},
        },
        "survey": {
            "miss_step_mm": work.explorer.survey.miss_step_mm,
            "measurement_noise_mm": classifier.measurement_noise_mm,
            "node_count": len(bench.simulator.room.nodes),
            "layout": SURVEY_LAYOUT_NOTE,
        },
        "classifier": {
            "about": dashboard_diagnosis.DIAGNOSIS_NOTE,
            "model": MODEL_NOTE,
            "answer_threshold": diagnoser.threshold,
            "lower_fraction": classifier.lower_fraction,
            "groups": [
                [diagnoser.class_keys[k] for k in group]
                for group in diagnoser.groups
                if len(group) > 1
            ],
        },
        "stories": [
            {"scenario": story.scenario, "title": story.title, "why": story.why}
            for story in work.explorer.stories
        ],
        "scenarios": list(entries),
    }


# --- The page as a whole ----------------------------------------------------------


def qa_test_entries(work: Workbench) -> list[Document]:
    """Return the five QA tests: names, limit, interval in days and sources.

    ``settings`` of a test is its section of ``configs/qa_tolerances.yaml``
    as it stands there, which also holds the preferred level of the tests
    that have two levels.
    """
    config = work.bench.program.config
    limits = dashboard_model.qa_limits(config)
    entries = []
    for test in QATest:
        wording = dashboard_wording.TEST_WORDING[test]
        tolerance, unit = limits[test]
        section = getattr(config, test.value)
        interval_days = float(section.interval_days)
        entries.append(
            {
                "key": test.value,
                "label": wording.label,
                "explanation": wording.tooltip,
                "tolerance": tolerance,
                "unit": unit,
                "passes": PASSES_ABOVE if unit == PER_CENT else PASSES_BELOW,
                "interval_days": interval_days,
                "interval": dashboard_wording.interval_text(interval_days),
                "settings": section.model_dump(mode="json"),
                "sources": list(work.explorer.test_sources[test]),
            }
        )
    return entries


def fault_entries(work: Workbench) -> list[Document]:
    """Return the faults of the catalogue: names, unit and grid of magnitudes."""
    return [
        {
            "key": fault.key,
            "label": dashboard_wording.FAULT_WORDING[fault.key].label,
            "explanation": dashboard_wording.FAULT_WORDING[fault.key].tooltip,
            "technical": fault.label,
            "unit": fault.unit,
            "unit_wording": dashboard_wording.FAULT_UNIT_WORDING[fault.unit],
            "max_magnitude": fault.max_magnitude,
            "magnitudes": magnitudes.tolist(),
            "source": fault.source.value,
        }
        for fault, magnitudes in zip(
            work.bench.faults, magnitude_grid(work), strict=True
        )
    ]


def source_entries(work: Workbench) -> list[Document]:
    """Return the error sources with their nominal standard deviations.

    Each value is in the unit shown beside it: mm, mrad or px.
    """
    budget = work.bench.budget
    entries = []
    for source in ErrorSource:
        wording = dashboard_wording.SOURCE_WORDING[source]
        values = []
        for name, owner in BUDGET_SOURCES.items():
            if owner is source:
                factor, unit = dashboard_wording.SHOWN_UNITS[name.rpartition("_")[2]]
                values.append(
                    {
                        "quantity": dashboard_wording.BUDGET_WORDING[name],
                        "value": factor * getattr(budget, name),
                        "unit": unit,
                    }
                )
        entries.append(
            {
                "key": source.value,
                "label": wording.label,
                "explanation": wording.tooltip,
                "nominal": dashboard_wording.nominal_values(budget, source),
                "values": values,
            }
        )
    return entries


def model_entry(work: Workbench, study: DiagnosisStudy) -> Document:
    """Return which classifier answers the scenarios, with its held-out numbers."""
    train, validation, test = study.set_sizes
    answers = study.answers
    return {
        "about": MODEL_NOTE,
        "seed": work.diagnosis.config.seed,
        "class_count": len(study.diagnoser.class_keys),
        "set_sizes": {"train": train, "validation": validation, "test": test},
        "exact": proportion_entry(study.scores.network.accuracy),
        "group": proportion_entry(study.group_accuracy),
        "top_two": proportion_entry(study.scores.network.top_two),
        "answer_threshold": study.abstention.threshold,
        "answered": proportion_entry(study.abstention.answered),
        "right_group_among_answered": proportion_entry(study.abstention.accuracy),
        "no_fault_unanswered": proportion_entry(answers.unanswered[NO_FAULT_CLASS]),
        "no_fault_calls_right": proportion_entry(answers.no_fault_calls),
        "no_fault_answers_right": proportion_entry(answers.no_fault_answers),
    }


def meta_document(work: Workbench, study: DiagnosisStudy) -> Document:
    """Return what the page says about the simulator, its tests and its faults."""
    bench = work.bench
    room = bench.simulator.room
    program = bench.program
    explorer = work.explorer
    return {
        "package": {
            "name": PACKAGE,
            "version": importlib.metadata.version(PACKAGE),
            "summary": importlib.metadata.metadata(PACKAGE)["Summary"],
        },
        "introduction": dashboard_wording.INTRODUCTION,
        "disclaimer": dashboard_wording.DISCLAIMER,
        "seeds": {
            "scenario": explorer.scenario_seed,
            "figure": explorer.figure_seed,
            "coverage": work.coverage.root_seed,
            "classifier": work.diagnosis.config.seed,
        },
        "float_decimals": explorer.float_decimals,
        "reports": [
            {"name": report.name, "citation": report.citation}
            for report in explorer.reports
        ],
        "interval_note": explorer.interval_note,
        "tests": qa_test_entries(work),
        "faults": fault_entries(work),
        "no_fault": {
            "key": NO_FAULT_KEY,
            "label": dashboard_wording.NO_FAULT_WORDING.label,
            "explanation": dashboard_wording.NO_FAULT_WORDING.tooltip,
            "technical": NO_FAULT_LABEL,
        },
        "error_sources": source_entries(work),
        "nodes": {
            "frame": ROOM_FRAME_NOTE,
            "count": len(room.nodes),
            "source_to_target_mm": room.node_config.source_to_target_mm,
            "source_mm": room.nodes.source_mm.tolist(),
            "ball_target_nodes": list(program.ball_target_nodes),
            "laser_coincidence_node": program.config.laser_coincidence.node,
        },
        "classifier_model": model_entry(work, study),
    }


# --- The coverage analysis --------------------------------------------------------


def effect_entry(effect: DoseEffect | None) -> Document | None:
    """Return the effect of some deliveries on the dose as plain data, or ``None``."""
    if effect is None:
        return None
    return {
        "delivery_count": effect.delivery_count,
        "shift_mm": effect.shift_mm,
        "largest_shift_mm": effect.largest_shift_mm,
        "blur_rise_mm": effect.blur_rise_mm,
        "coverage_loss_points": effect.coverage_loss_points,
        "largest_coverage_loss_points": effect.largest_coverage_loss_points,
        "unreadable_count": effect.unreadable_count,
    }


def slip_entry(slipped: FaultSlip) -> Document:
    """Return one fault at the magnitude that no single test detects, as plain data."""
    return {
        "magnitude": slipped.magnitude,
        "range_end": slipped.range_end,
        "best_detection": slipped.best_detection,
        "passed_count": slipped.passed_count,
        "passed": effect_entry(slipped.passed),
        "all_trials": effect_entry(slipped.all_trials),
    }


def coverage_document(analysis: CoverageAnalysis) -> Document:
    """Return the coverage analysis as plain data, one entry per fault.

    Per fault, the arrays ``failed``, ``unreadable``, ``probability``,
    ``low`` and ``high`` have one row per magnitude of its grid and one
    column per test; ``low`` and ``high`` are the ends of the Wilson
    interval of ``probability`` at the confidence level of the analysis.
    ``passed_all`` counts, per magnitude, the paired trials in which all
    five tests pass.
    """
    table, matrix, slip = analysis.table, analysis.matrix, analysis.slip_through
    confidence = matrix.confidence_level
    faults = []
    for row, (fault, covered, slipped) in enumerate(
        zip(analysis.faults, matrix.faults, slip.faults, strict=True)
    ):
        failed = table.failed_count[row]
        intervals = np.array(
            [
                [
                    wilson_interval(int(count), trials, confidence)
                    for count, trials in zip(of_tests, table.trial_counts, strict=True)
                ]
                for of_tests in failed
            ]
        )
        faults.append(
            {
                "key": fault.key,
                "unit": fault.unit,
                "magnitudes": table.magnitudes[row].tolist(),
                "failed": failed.tolist(),
                "unreadable": table.unreadable_count[row].tolist(),
                "probability": table.detection_probability[row].tolist(),
                "low": intervals[..., 0].tolist(),
                "high": intervals[..., 1].tolist(),
                "passed_all": table.suite_passed[:, row].sum(axis=0).tolist(),
                "smallest_detectable": list(covered.smallest_detectable),
                "highest_probability": list(covered.highest_probability),
                "undecided": list(covered.undecided),
                "days_at_largest": covered.days_at_largest,
                "days_undecided": covered.days_undecided,
                "slip": slip_entry(slipped),
            }
        )
    return {
        "notes": COVERAGE_NOTES,
        "tests": [test.value for test in matrix.tests],
        "trial_counts": list(matrix.trial_counts),
        "paired_trial_count": slip.trial_count,
        "interval_days": list(matrix.interval_days),
        "detection_level": matrix.detection_level,
        "confidence_level": confidence,
        "false_alarm": {
            "count": list(matrix.false_alarm_count),
            "rate": list(matrix.false_alarm_rate),
            "upper_bound": list(matrix.false_alarm_bound),
        },
        "end_to_end_tolerance_mm": slip.end_to_end_tolerance_mm,
        "fault_free": effect_entry(slip.fault_free),
        "slip_order": [slipped.key for slipped in ranked(slip.faults)],
        "faults": faults,
    }


# --- The classifier study ---------------------------------------------------------


def score_entry(score: ModelScore) -> Document:
    """Return the accuracies of one model on the test set as plain data."""
    return {
        "accuracy": proportion_entry(score.accuracy),
        "balanced_accuracy": score.balanced_accuracy,
        "top_two": proportion_entry(score.top_two),
    }


def pair_entries(work: Workbench, study: DiagnosisStudy) -> list[Document]:
    """Return the groups of several classes, each with what separates its members.

    ``right_member`` is the share of the test surveys of the group, among
    those called a class of it, that are called their own class;
    ``network_forced`` the same share when the network is made to choose
    within the group, and ``gap_probe`` that of boosted trees on the stereo
    gaps. ``confused`` counts the test surveys of the group that are called
    another class of it, and ``group_accuracy_without`` is the group-level
    accuracy when those count as wrong.

    Raises
    ------
    ValueError
        If the probes of ``study`` are not those of its groups.
    """
    keys = study.diagnoser.class_keys
    groups = [group for group in study.diagnoser.groups if len(group) > 1]
    if [probe.group for probe in study.probes] != groups:
        raise ValueError("the gap probes of the study are not those of its groups")
    overall = study.group_accuracy
    level = work.diagnosis.config.evaluation.confidence_level
    entries = []
    for group, probe, right in zip(
        groups, study.probes, study.answers.right_member, strict=True
    ):
        confused = int(
            sum(study.confusion[a, b] for a in group for b in group if a != b)
        )
        entries.append(
            {
                "classes": [keys[k] for k in group],
                "right_member": proportion_entry(right),
                "network_forced": proportion_entry(probe.network),
                "gap_probe": proportion_entry(probe.probe),
                "confused": confused,
                "group_accuracy_without": proportion_entry(
                    proportion(overall.successes - confused, overall.total, level)
                ),
            }
        )
    return entries


def statement_entries(work: Workbench, class_keys: Sequence[str]) -> list[Document]:
    """Return the quoted statements of the model card, each as one text.

    Raises
    ------
    ValueError
        If a statement names a class that the classifier does not have.
    """
    entries = []
    for statement in work.explorer.classifier_statements:
        unknown = [key for key in statement.classes if key not in class_keys]
        if unknown:
            raise ValueError(
                f"the statement '{statement.title}' names unknown classes: {unknown}"
            )
        entries.append(
            {
                "title": statement.title,
                "classes": list(statement.classes),
                "text": " ".join(statement.passages),
            }
        )
    return entries


def classifier_document(work: Workbench, study: DiagnosisStudy) -> Document:
    """Return the classifier study as plain data: every share with its interval.

    Everything is measured on the test set of the study unless its name says
    validation. Lists per class follow ``classes``; the confusion matrix has
    one row per true class and one column per class named.
    """
    config = work.diagnosis.config
    diagnoser = study.diagnoser
    keys = diagnoser.class_keys
    train, validation, test = study.set_sizes
    scores = study.scores
    answers = study.answers
    curve = study.node_curve
    shares = [proportion_entry(share) for share in answers.unanswered]
    return {
        "about": dashboard_diagnosis.DIAGNOSIS_NOTE,
        "seed": config.seed,
        "confidence_level": config.evaluation.confidence_level,
        "set_sizes": {"train": train, "validation": validation, "test": test},
        "classes": [
            {
                "key": key,
                "label": dashboard_diagnosis.class_wording(key).label,
                "technical": label,
            }
            for key, label in zip(keys, diagnoser.class_labels, strict=True)
        ],
        "models": {
            "network": score_entry(scores.network),
            "network_other_stereo": score_entry(scores.other_stereo),
            "logistic_absolute": score_entry(scores.logistic_absolute),
            "logistic_linear": score_entry(scores.logistic),
            "majority": score_entry(scores.majority),
        },
        "reads_stereo_gaps": config.survey.include_stereo,
        "epochs": answers.epochs,
        "group_accuracy": proportion_entry(study.group_accuracy),
        "pairs": pair_entries(work, study),
        "confusion": study.confusion.astype(np.int64).tolist(),
        "recall": [proportion_entry(share) for share in study.recall],
        "precision": [proportion_entry(share) for share in study.precision],
        "abstention": {
            "threshold": study.abstention.threshold,
            "target_accuracy": config.evaluation.abstention_target_accuracy,
            "answered": proportion_entry(study.abstention.answered),
            "right_group": proportion_entry(study.abstention.accuracy),
            "validation_answered": proportion_entry(
                study.validation_abstention.answered
            ),
            "validation_right_group": proportion_entry(
                study.validation_abstention.accuracy
            ),
            "unanswered": shares,
            "no_fault_calls_right": proportion_entry(answers.no_fault_calls),
            "no_fault_answers_right": proportion_entry(answers.no_fault_answers),
        },
        "node_curve": {
            "node_counts": list(curve.node_counts),
            "even": [proportion_entry(share) for share in curve.even],
            "ranked": [proportion_entry(share) for share in curve.ranked],
            "random": [proportion_entry(share) for share in curve.random],
            "random_low": list(curve.random_low),
            "random_high": list(curve.random_high),
            "random_draw_count": config.evaluation.random_draw_count,
            "chance": curve.chance,
        },
        "by_fault_size": {
            "fraction_edges": list(config.evaluation.fraction_bin_edges),
            "exact": [proportion_entry(share) for share in study.by_fraction],
            "group": [proportion_entry(share) for share in study.by_fraction_group],
        },
        "calibration": {
            "expected_error": study.calibration.expected_error,
            "stated": study.calibration.confidence.tolist(),
            "observed": study.calibration.accuracy.tolist(),
            "counts": study.calibration.counts.astype(np.int64).tolist(),
        },
        "statements": statement_entries(work, keys),
    }


# --- The error budget -------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class BudgetResults:
    """The three computations behind the error budget part of the page.

    Attributes
    ----------
    study
        Sobol indices of each error source, and each source alone against
        all together.
    total_mm
        Total end-to-end offset of each delivery of the histogram, shape
        (n,), mm.
    comparison
        The plan and the two deliveries with a systematic and a random
        registration error of one length.
    """

    study: BudgetStudy
    total_mm: FloatArray
    comparison: DeliveryComparison


def run_budget(work: Workbench) -> BudgetResults:
    """Run the error budget study, the histogram and the blur comparison.

    Each is run as its builder in ``scripts/make_figures.py`` runs it: from
    the settings of ``figures.yaml`` and a generator freshly seeded with the
    figure seed, so the numbers are those of the project's figures.
    """
    simulator, budget = work.bench.simulator, work.bench.budget
    figures = work.figures
    seed = work.explorer.figure_seed
    study = budget_study(
        simulator,
        budget,
        study_settings(figures.error_budget),
        np.random.default_rng(seed),
    )
    histogram = figures.e2e_histogram
    samples = draw_error_samples(
        np.random.default_rng(seed), simulator, histogram.sample_count
    )
    run = nominal_run(simulator, samples, budget, histogram_run_settings(histogram))
    blur = figures.systematic_vs_random
    comparison = compare_deliveries(
        simulator,
        blur.magnitude_mm,
        np.array(blur.direction),
        planned_target_pose(),
        np.random.default_rng(seed),
    )
    return BudgetResults(study, run.total_mm, comparison)


def sobol_entry(indices: SobolIndices) -> Document:
    """Return the Sobol indices of one output, one value per error source.

    A ``*_conf`` entry is the half-width of the confidence interval of the
    index beside it.
    """
    return {
        "first_order": indices.first_order.tolist(),
        "first_order_conf": indices.first_order_conf.tolist(),
        "total_order": indices.total_order.tolist(),
        "total_order_conf": indices.total_order_conf.tolist(),
    }


def histogram_entry(work: Workbench, total_mm: FloatArray) -> Document:
    """Return the histogram of total end-to-end offsets and its summary, mm.

    The bins are those of the end-to-end histogram figure: of the width of
    ``figures.yaml``, from zero to one bin beyond the larger of the largest
    offset and the end-to-end tolerance.
    """
    width_mm = work.figures.e2e_histogram.bin_width_mm
    tolerance_mm = work.bench.program.config.end_to_end.tolerance_mm
    summary = summarize_totals(total_mm, tolerance_mm)
    reach_mm = max(float(np.max(total_mm)), tolerance_mm)
    bin_count = int(np.ceil(reach_mm / width_mm)) + 1
    edges_mm = np.arange(bin_count + 1) * width_mm
    counts, _ = np.histogram(total_mm, bins=edges_mm)
    return {
        "sample_count": summary.sample_count,
        "bin_width_mm": width_mm,
        "edges_mm": edges_mm.tolist(),
        "counts": counts.tolist(),
        "mean_mm": summary.mean_mm,
        "sd_mm": summary.sd_mm,
        "median_mm": summary.median_mm,
        "percentile_95_mm": summary.upper_percentile_mm,
        "tolerance_mm": summary.tolerance_mm,
        "fraction_above": summary.fraction_above,
        "count_above": int(np.sum(total_mm > tolerance_mm)),
    }


def analysis_dose(
    display: FilmPlane, analysis: FilmPlane, dose: FloatArray
) -> FloatArray:
    """Return a dose given on a display film at the pixels of the analysis film.

    Both films lie in one plane through the target centre, and every pixel
    centre of the analysis film is a pixel centre of the display film, so
    the dose is picked, not interpolated; shape (rows, cols) of the analysis
    film.

    Raises
    ------
    ValueError
        If the pixel centres of the analysis film are not among those of the
        display film.
    """
    stride = round(analysis.pixel_mm / display.pixel_mm)
    picked_mm = display.pixel_centres_mm[::stride]
    wanted_mm = analysis.pixel_centres_mm
    if picked_mm.shape != wanted_mm.shape or not np.allclose(picked_mm, wanted_mm):
        raise ValueError(
            f"the pixels of film {analysis.name} at {analysis.pixel_mm} mm are not "
            f"among those of its display film at {display.pixel_mm} mm"
        )
    picked: FloatArray = dose[::stride, ::stride]
    return picked


def blur_entry(work: Workbench, comparison: DeliveryComparison) -> Document:
    """Return the systematic against random comparison: three films and profiles.

    Each case holds its end-to-end shift and blur in mm, the dose profile
    along the first axis of the film through the target centre, at the pixel
    size of the display film, and the film itself at the analysis pixel
    size, written as the films of the scenarios are. Doses are fractions of
    the largest planned dose in the target.

    Raises
    ------
    ValueError
        If ``figures.yaml`` names a film that the dose model does not have.
    """
    settings = work.figures.systematic_vs_random
    dose = comparison.dose
    names = [film.name for film in dose.display_films]
    if settings.film not in names:
        raise ValueError(f"no film is named {settings.film}: the films are {names}")
    index = names.index(settings.film)
    display, analysis = dose.display_films[index], dose.films[index]
    view_mm = settings.view_half_width_mm
    along = film_window(display, view_mm)
    centre_row = display.pixel_centres_mm.size // 2
    cut = film_window(analysis, work.explorer.films.view_half_width_mm)
    levels = work.explorer.films.levels_per_unit
    cases = {}
    for name in BLUR_CASES:
        delivery: Delivery = getattr(comparison, name)
        fraction = delivery.films[index] / comparison.reference_max
        shown = analysis_dose(display, analysis, fraction)[cut, cut]
        cases[name] = {
            "shift_mm": delivery.result.total_mm,
            "offset_mm": delivery.result.offset_mm.tolist(),
            "blur_mm": delivery.result.penumbra_mm,
            "profile": fraction[centre_row, along].tolist(),
            "film": encode_film(shown, levels),
        }
    return {
        "magnitude_mm": comparison.magnitude_mm,
        "bias_mm": comparison.bias_mm.tolist(),
        "film": settings.film,
        "blur_levels": list(dose.metric.penumbra_levels),
        "profile_start_mm": -view_mm,
        "profile_step_mm": display.pixel_mm,
        "films": film_encoding(work),
        "cases": cases,
    }


def budget_document(work: Workbench, results: BudgetResults) -> Document:
    """Return the error budget part of the page as plain data, lengths in mm."""
    sensitivity = results.study.sensitivity
    comparison = results.study.comparison
    return {
        "about": dashboard_wording.DISCLAIMER,
        "seed": work.explorer.figure_seed,
        "alone": {
            "sample_count": comparison.sample_count,
            "sources": [source.value for source in comparison.sources],
            "rms_mm": comparison.source_rms_mm.tolist(),
            "all_together_rms_mm": comparison.full_rms_mm,
            "root_sum_square_mm": comparison.rss_mm,
        },
        "sobol": {
            "sources": [source.value for source in sensitivity.sources],
            "evaluation_count": sensitivity.evaluation_count,
            "confidence_level": sensitivity.confidence_level,
            "offset": sobol_entry(sensitivity.offset),
            "blur": sobol_entry(sensitivity.penumbra),
        },
        "histogram": histogram_entry(work, results.total_mm),
        "systematic_vs_random": blur_entry(work, results.comparison),
    }


# --- The export -------------------------------------------------------------------


def timed(label: str, compute: Callable[[], ResultT]) -> ResultT:
    """Return ``compute()`` and print how long the part ``label`` took, in s."""
    started_s = time.perf_counter()
    result = compute()
    print(f"{label}: {time.perf_counter() - started_s:.1f} s", flush=True)
    return result


def export_documents(config_dir: Path) -> dict[str, str]:
    """Compute every data file from ``config_dir`` and return its text by path.

    The paths are relative to the data folder. Every file is one line of
    JSON as ``canonical_json`` writes it, with the real numbers rounded to
    the decimal places of ``explorer.yaml``; the results documents for the
    assistant alone keep their numbers as the dashboard hands them over.

    Raises
    ------
    ValueError
        If a configuration does not fit the export, as the functions of the
        parts state.
    """
    work = timed("configuration and simulator", lambda: load_workbench(config_dir))
    simulator = work.bench.simulator
    study = timed(
        "classifier study", lambda: diagnosis_study(simulator, work.diagnosis)
    )
    scenarios = timed("scenarios", lambda: scenario_files(work, study))
    analysis = timed(
        "coverage analysis",
        lambda: coverage_analysis(
            load_coverage_study(simulator, config_dir), work.coverage
        ),
    )
    budget = timed("error budget", lambda: run_budget(work))
    rounded_files: dict[str, Document] = {
        META_FILE: meta_document(work, study),
        SCENARIOS_FILE: scenarios.scenarios,
        **scenarios.films,
        COVERAGE_OUT_FILE: coverage_document(analysis),
        CLASSIFIER_FILE: classifier_document(work, study),
        BUDGET_FILE: budget_document(work, budget),
    }
    decimals = work.explorer.float_decimals
    texts = {
        path: canonical_json(document, decimals)
        for path, document in rounded_files.items()
    }
    texts[DOCUMENTS_FILE] = canonical_json(scenarios.documents, None)
    return texts


def write_files(out_dir: Path, texts: dict[str, str]) -> list[Path]:
    """Write every text of ``texts`` below ``out_dir`` and return the paths written.

    The file of the recorded answers of the assistant is created, without
    any answer, only when it does not exist yet; a file that exists is left
    as it is.
    """
    written = []
    for name, text in sorted(texts.items()):
        path = out_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        written.append(path)
    answers = out_dir / ANSWERS_FILE
    if not answers.exists():
        answers.write_text(NO_ANSWERS, encoding="utf-8", newline="\n")
        written.append(answers)
    return written


def export(config_dir: Path, out_dir: Path) -> list[Path]:
    """Compute the data of the explorer from ``config_dir`` and write it to ``out_dir``.

    Returns the paths of the files written.

    Raises
    ------
    ValueError
        As ``export_documents``.
    """
    return write_files(out_dir, export_documents(config_dir))


def main(arguments: Sequence[str]) -> None:
    """Export the data of the explorer and report the files written."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    options = parser.parse_args(arguments)
    started_s = time.perf_counter()
    written = export(options.config_dir, options.out_dir)
    for path in written:
        print(f"wrote {path} ({path.stat().st_size} bytes)")
    total = sum(path.stat().st_size for path in written)
    print(
        f"{len(written)} file(s), {total} bytes, written to {options.out_dir} "
        f"in {time.perf_counter() - started_s:.0f} s"
    )


if __name__ == "__main__":
    main(sys.argv[1:])
