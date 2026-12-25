"""What the dashboard computes: one machine from the sidebar, and its results.

The sidebar holds a scale per error source, a seed and an optional fault. From
them come one machine state, the noise of its deliveries, the end-to-end
result and the five QA tests, and a plain summary of all of it. Nothing here
draws or touches the page. Lengths in mm and angles in rad; a fault takes its
magnitude in its own unit; a scale is a multiple of a nominal standard
deviation and has no unit.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from dashboard_wording import (
    DISCLAIMER,
    SOURCE_WORDING,
    TEST_WORDING,
    fault_wording,
    interval_text,
    nominal_values,
)

from radotester.dose.e2e import E2EResult, measure_e2e
from radotester.errors.faults import Fault, apply, fault_catalogue, load_faults_config
from radotester.errors.sources import ErrorSource
from radotester.errors.state import MachineState
from radotester.montecarlo.budget import (
    BUDGET_SOURCES,
    ErrorBudget,
    ErrorSample,
    draw_error_sample,
    error_budget,
    load_error_budget_config,
    machine_state,
)
from radotester.qa.checks import (
    MILLIMETRES,
    PER_CENT,
    QAProgram,
    SuiteNoise,
    ball_target_check,
    ball_target_offset_mm,
    delivery_qa_check,
    end_to_end_check,
    laser_coincidence_check,
    path_verification_check,
    qa_program,
    run_suite,
)
from radotester.qa.result import QAResult, QATest
from radotester.qa.tolerances import QAConfig, load_qa_config
from radotester.simulation import (
    FilmDoses,
    Simulator,
    delivered_films,
    load_simulator,
    planned_target_pose,
)
from radotester.viz.figures_config import load_figures_config

ERRORS_FILE = "errors.yaml"
QA_FILE = "qa_tolerances.yaml"
FAULTS_FILE = "faults.yaml"
FIGURES_FILE = "figures.yaml"

# A slider value of one is the nominal budget.
NOMINAL_SCALE = 1.0
# Largest slider value, in nominal standard deviations.
# Source: this project's choice for the dashboard; "a few times nominal".
MAX_SCALE = 5.0
FIRST_SEED = 0

# Independent random streams made from the seed: the draw of every error
# source with the noise of the film delivery, the noise of the ball-target
# delivery, the direction, sign or choice a fault leaves open, and the noise
# of the node survey that the diagnosis panel takes.
STREAM_NAMES = ("sample", "ball_target", "fault", "survey")

Summary = dict[str, Any]


@dataclass(frozen=True)
class Settings:
    """Everything the sidebar holds; hashable, so results can be cached on it.

    Attributes
    ----------
    scales
        Multiple of the nominal standard deviation of each error source, in
        the order of ``ErrorSource``; zero switches a source off.
    seed
        Seed of the random draw of the machine and of its noise.
    fault_key
        Key of the injected fault, or ``None`` for a machine without a fault.
    fault_magnitude
        Size of the fault in the fault's own unit; ignored without a fault.

    Raises
    ------
    ValueError
        If there is not one scale per error source, or a scale is negative.
    """

    scales: tuple[float, ...]
    seed: int
    fault_key: str | None
    fault_magnitude: float

    def __post_init__(self) -> None:
        """Check the scales against the error sources."""
        if len(self.scales) != len(ErrorSource) or min(self.scales) < 0.0:
            raise ValueError(
                f"expected {len(ErrorSource)} scales of zero or more, got {self.scales}"
            )


def nominal_settings(seed: int) -> Settings:
    """Return the settings of the nominal budget with no fault, for ``seed``."""
    return Settings((NOMINAL_SCALE,) * len(ErrorSource), seed, None, 0.0)


@dataclass(frozen=True, eq=False)
class Bench:
    """Everything loaded once and shared by every setting of the sidebar.

    Attributes
    ----------
    simulator
        The room, the plan and the dose model.
    budget
        The nominal standard deviation of every error quantity (mm, rad, px).
    program
        The five QA tests with their tolerances in mm and intervals in days.
    faults
        The fault catalogue, in its fixed order.
    planned_blur_mm
        Blur metric of the planned films themselves, mm.
    film_tick_step_mm
        Distance between neighbouring ticks on the axes of a drawn film, mm:
        that of the planned dose figure of ``figures.yaml``.
    """

    simulator: Simulator
    budget: ErrorBudget
    program: QAProgram
    faults: tuple[Fault, ...]
    planned_blur_mm: float
    film_tick_step_mm: float


def load_bench(config_dir: Path) -> Bench:
    """Read the configuration files in ``config_dir`` and assemble the bench."""
    simulator = load_simulator(config_dir)
    dose = simulator.dose
    planned = measure_e2e(
        dose.films, simulator.planned_films, simulator.planned_films, dose.metric
    )
    return Bench(
        simulator,
        error_budget(load_error_budget_config(config_dir / ERRORS_FILE)),
        qa_program(simulator, load_qa_config(config_dir / QA_FILE)),
        fault_catalogue(
            load_faults_config(config_dir / FAULTS_FILE), simulator.room.arm
        ),
        planned.penumbra_mm,
        load_figures_config(config_dir / FIGURES_FILE).dose_plan.tick_step_mm,
    )


def slider_budget(budget: ErrorBudget, scales: Sequence[float]) -> ErrorBudget:
    """Return ``budget`` with each source multiplied by its own scale.

    ``scales`` holds one factor per error source, in the order of
    ``ErrorSource``; every standard deviation of a source (mm, rad or px) is
    multiplied by the factor of that source.
    """
    factor = dict(zip(ErrorSource, scales, strict=True))
    scaled = {
        name: factor[source] * getattr(budget, name)
        for name, source in BUDGET_SOURCES.items()
    }
    return replace(budget, **scaled)


def seed_streams(seed: int) -> dict[str, np.random.Generator]:
    """Return the independent generators of ``seed``, named as ``STREAM_NAMES``."""
    children = np.random.SeedSequence(seed).spawn(len(STREAM_NAMES))
    return {
        name: np.random.default_rng(child)
        for name, child in zip(STREAM_NAMES, children, strict=True)
    }


def drawn_sample(simulator: Simulator, seed: int) -> ErrorSample:
    """Return the unit-variance draw of every error source that ``seed`` gives."""
    return draw_error_sample(seed_streams(seed)["sample"], simulator)


def fault_of(faults: Sequence[Fault], key: str) -> Fault:
    """Return the fault of ``faults`` whose key is ``key``.

    Raises
    ------
    KeyError
        If no fault has that key.
    """
    by_key = {fault.key: fault for fault in faults}
    return by_key[key]


@dataclass(frozen=True, eq=False)
class Trial:
    """The machine of one setting of the sidebar and the noise of its deliveries.

    Attributes
    ----------
    state
        How the machine differs from the nominal one (mm, rad, px), the fault
        included.
    noise
        Unit-variance draws of the ball-target delivery and of the film
        delivery.
    """

    state: MachineState
    noise: SuiteNoise


def trial(bench: Bench, settings: Settings) -> Trial:
    """Return the machine and the noise that ``settings`` stand for.

    The machine is ``machine_state`` of the sample of the seed, every source
    active, at the nominal budget scaled source by source; the fault, if one
    is set, is added to it with a direction drawn from the seed, the same at
    every magnitude. The film delivery uses the noise of the sample.

    Raises
    ------
    KeyError
        If the fault key of ``settings`` is not in the catalogue.
    """
    streams = seed_streams(settings.seed)
    simulator = bench.simulator
    sample = drawn_sample(simulator, settings.seed)
    budget = slider_budget(bench.budget, settings.scales)
    state = machine_state(sample, budget, tuple(ErrorSource))
    if settings.fault_key is not None:
        fault = fault_of(bench.faults, settings.fault_key)
        state = apply(fault, state, settings.fault_magnitude, streams["fault"])
    noise = SuiteNoise(simulator.draw_noise(streams["ball_target"]), sample.noise)
    return Trial(state, noise)


@dataclass(frozen=True)
class Reading:
    """One QA test on one machine: its result, or why there is none.

    Attributes
    ----------
    test
        Which test was run.
    result
        The result, or ``None`` when the test could not be read.
    problem
        The simulator's reason when there is no result, otherwise ``None``.
    """

    test: QATest
    result: QAResult | None
    problem: str | None


@dataclass(frozen=True, eq=False)
class Evaluation:
    """Everything computed for one setting of the sidebar.

    Attributes
    ----------
    trial
        The machine and the noise of its deliveries.
    films
        Dose of the film delivery on each analysis film, shape (rows, cols)
        each, or ``None`` when the delivery itself failed.
    e2e
        The end-to-end offset and blur in mm read from ``films``, or ``None``
        when they could not be read.
    e2e_problem
        The simulator's reason when there is no end-to-end result.
    qa
        The five QA tests, in the order of ``QATest``.
    """

    trial: Trial
    films: FilmDoses | None
    e2e: E2EResult | None
    e2e_problem: str | None
    qa: tuple[Reading, ...]


@dataclass(frozen=True, eq=False)
class PanelInputs:
    """What the diagnosis panel and the assistant panel are given.

    Attributes
    ----------
    simulator
        The room, the plan and the dose model.
    settings
        What the sidebar holds: the inputs behind everything else here.
    state
        The machine now on the page (mm, rad, px), the fault included.
    noise
        Unit-variance draws of the two deliveries behind the results.
    results
        Everything the page shows, as ``results_summary`` returns it.
    """

    simulator: Simulator
    settings: Settings
    state: MachineState
    noise: SuiteNoise
    results: Summary


def _attempt(test: QATest, check: Callable[[], QAResult]) -> Reading:
    """Return the reading of ``check``, with its reason if it cannot be read."""
    try:
        return Reading(test, check(), None)
    except (ValueError, ArithmeticError) as error:
        return Reading(test, None, str(error))


def suite_readings(program: QAProgram, tried: Trial) -> tuple[Reading, ...]:
    """Return the five QA tests on the machine of ``tried``, in ``QATest`` order.

    The results are those of ``run_suite`` with the ball-target baseline of
    the error-free machine. When a delivery cannot be localised or a film
    cannot be read, the tests concerned are recorded as unreadable, each with
    the simulator's reason, and the others still give their results.
    """
    state, noise = tried.state, tried.noise
    reference = MachineState.nominal(len(program.simulator.room.imaging.cameras))
    baseline_mm = ball_target_offset_mm(program, reference, noise.ball_target)
    try:
        results = run_suite(program, state, noise, baseline_mm)
    except (ValueError, ArithmeticError):
        checks: dict[QATest, Callable[[], QAResult]] = {
            QATest.BALL_TARGET: partial(
                ball_target_check, program, state, noise.ball_target, baseline_mm
            ),
            QATest.END_TO_END: partial(
                end_to_end_check, program, state, noise.delivery
            ),
            QATest.LASER_COINCIDENCE: partial(laser_coincidence_check, program, state),
            QATest.PATH_VERIFICATION: partial(path_verification_check, program, state),
            QATest.DELIVERY_QA: partial(
                delivery_qa_check, program, state, noise.delivery
            ),
        }
        return tuple(_attempt(test, checks[test]) for test in QATest)
    return tuple(Reading(result.test, result, None) for result in results)


def evaluate(bench: Bench, settings: Settings) -> Evaluation:
    """Return the machine of ``settings`` with its films, end-to-end result and QA.

    The end-to-end result is read from the same film delivery, to a phantom
    at its planned pose, as the end-to-end test of the suite. A delivery that
    fails, or films that cannot be read, are recorded with the simulator's
    reason; nothing is raised for them.

    Raises
    ------
    KeyError
        If the fault key of ``settings`` is not in the catalogue.
    """
    tried = trial(bench, settings)
    simulator = bench.simulator
    readings = suite_readings(bench.program, tried)
    try:
        films = delivered_films(
            simulator, tried.state, tried.noise.delivery, planned_target_pose()
        )
    except (ValueError, ArithmeticError) as error:
        return Evaluation(tried, None, None, str(error), readings)
    dose = simulator.dose
    try:
        e2e = measure_e2e(dose.films, simulator.planned_films, films, dose.metric)
    except (ValueError, ArithmeticError) as error:
        return Evaluation(tried, films, None, str(error), readings)
    return Evaluation(tried, films, e2e, None, readings)


def qa_limits(config: QAConfig) -> dict[QATest, tuple[float, str]]:
    """Return the acceptable limit of each QA test and its unit, mm or %."""
    return {
        QATest.BALL_TARGET: (config.ball_target.tolerance_mm, MILLIMETRES),
        QATest.END_TO_END: (config.end_to_end.tolerance_mm, MILLIMETRES),
        QATest.LASER_COINCIDENCE: (config.laser_coincidence.acceptable_mm, MILLIMETRES),
        QATest.PATH_VERIFICATION: (config.path_verification.node_mm, MILLIMETRES),
        QATest.DELIVERY_QA: (config.delivery_qa.pass_percent, PER_CENT),
    }


def settings_summary(bench: Bench, settings: Settings) -> Summary:
    """Return ``settings`` as plain data, each entry with its everyday name."""
    sources = [
        {
            "source": source.value,
            "label": SOURCE_WORDING[source].label,
            "technical": SOURCE_WORDING[source].tooltip,
            "scale": float(scale),
            "nominal": nominal_values(bench.budget, source),
        }
        for source, scale in zip(ErrorSource, settings.scales, strict=True)
    ]
    fault = None
    if settings.fault_key is not None:
        injected = fault_of(bench.faults, settings.fault_key)
        wording = fault_wording(injected)
        fault = {
            "key": injected.key,
            "label": wording.label,
            "technical": injected.label,
            "explanation": wording.tooltip,
            "magnitude": float(settings.fault_magnitude),
            "unit": injected.unit,
            "max_magnitude": float(injected.max_magnitude),
            "source": injected.source.value,
        }
    return {"seed": int(settings.seed), "error_sources": sources, "fault": fault}


def e2e_summary(bench: Bench, evaluation: Evaluation) -> Summary:
    """Return the end-to-end result as plain data, lengths in mm.

    An unreadable test is recorded as such, with the simulator's reason, and
    counts as not passed.
    """
    e2e = evaluation.e2e
    tolerance_mm = bench.program.config.end_to_end.tolerance_mm
    return {
        "readable": e2e is not None,
        "offset_mm": None if e2e is None else [float(x) for x in e2e.offset_mm],
        "total_mm": None if e2e is None else e2e.total_mm,
        "tolerance_mm": float(tolerance_mm),
        "passed": e2e is not None and e2e.total_mm < tolerance_mm,
        "blur_mm": None if e2e is None else float(e2e.penumbra_mm),
        "planned_blur_mm": float(bench.planned_blur_mm),
        "blur_levels": [float(x) for x in bench.simulator.dose.metric.penumbra_levels],
        "problem": evaluation.e2e_problem,
    }


def reading_summary(config: QAConfig, reading: Reading) -> Summary:
    """Return one QA test as plain data, with its everyday name and interval.

    The value and the limit are in ``unit``, mm or %; the interval is in days.
    An unreadable test is recorded as such, with the simulator's reason, and
    counts as not passed.
    """
    test, result = reading.test, reading.result
    wording = TEST_WORDING[test]
    tolerance, unit = qa_limits(config)[test]
    interval_days = float(getattr(config, test.value).interval_days)
    return {
        "test": test.value,
        "label": wording.label,
        "technical": wording.tooltip,
        "interval_days": interval_days,
        "interval": interval_text(interval_days),
        "readable": result is not None,
        "value": None if result is None else float(result.value),
        "unit": unit,
        "tolerance": float(tolerance),
        "passed": result is not None and bool(result.passed),
        "within_preferred": None if result is None else result.within_preferred,
        "rms_mm": None if result is None else result.rms_mm,
        "rms_tolerance_mm": None if result is None else result.rms_tolerance_mm,
        "problem": reading.problem,
    }


def results_summary(
    bench: Bench, settings: Settings, evaluation: Evaluation
) -> Summary:
    """Return everything the page shows as one plain, JSON-serialisable dict.

    Keys: ``about`` (what this simulation is not), ``settings`` (seed, one
    entry per error source with its scale, and the fault or ``None``),
    ``end_to_end`` (offset, total, tolerance and blur in mm, and the verdict)
    and ``qa`` (the five tests in the order of ``QATest``).
    """
    config = bench.program.config
    return {
        "about": DISCLAIMER,
        "settings": settings_summary(bench, settings),
        "end_to_end": e2e_summary(bench, evaluation),
        "qa": [reading_summary(config, reading) for reading in evaluation.qa],
    }
