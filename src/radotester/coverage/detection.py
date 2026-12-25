"""Detection probability of every fault by every QA test, by Monte Carlo.

A trial is one machine drawn from the error budget, the noise of one run of
the QA suite and the baseline of the daily check taken on that machine. Each
fault is put on the machine of the trial at every magnitude of its grid, in
the one way drawn for that trial, and the suite is run on the result. The
detection probability of a fault at a magnitude by a test is the fraction of
the trials in which that test fails or cannot be read.

Lengths in mm and angles in rad inside the machine state; the magnitude of a
fault is in the unit the fault names.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import IntEnum
from functools import partial

import numpy as np
from numpy.typing import NDArray

from radotester.errors.faults import Fault, apply
from radotester.errors.sources import ErrorSource
from radotester.errors.state import MachineState
from radotester.montecarlo.budget import ErrorBudget, draw_error_sample, machine_state
from radotester.montecarlo.parallel import RunSettings, map_chunks
from radotester.qa.checks import (
    QAProgram,
    SuiteNoise,
    ball_target_check,
    ball_target_offset_mm,
    delivery_qa_check,
    draw_suite_noise,
    end_to_end_check,
    laser_coincidence_check,
    path_verification_check,
    run_suite,
)
from radotester.qa.result import QAResult, QATest
from radotester.transforms import FloatArray, freeze_fields

# Streams of random numbers of one trial: one for the machine and its noise,
# then one per fault of the study, in the order of its faults.
BACKGROUND_STREAM = 0
FIRST_FAULT_STREAM = 1

OutcomeArray = NDArray[np.int8]

# One result per test in the order of ``QATest``; ``None`` for a test that
# could not be read.
SuiteReading = tuple[QAResult | None, ...]
SuiteFunction = Callable[[MachineState, SuiteNoise, FloatArray], SuiteReading]


class Outcome(IntEnum):
    """What one QA test said in one trial.

    A test that cannot be read (the target is not localised, or the dose
    does not lie on the films) counts as a detection, as it would be flagged
    on a real machine, and is recorded apart from a test that fails its limit.
    """

    PASSED = 0
    FAILED = 1
    UNREADABLE = 2


def _attempt(check: Callable[[], QAResult]) -> QAResult | None:
    """Return the result of ``check``, or ``None`` when it cannot be read."""
    try:
        return check()
    except ValueError:
        return None


def read_suite(
    program: QAProgram,
    state: MachineState,
    noise: SuiteNoise,
    baseline_offset_mm: FloatArray,
) -> SuiteReading:
    """Return the results of the five QA tests on one state, unreadable ones marked.

    The results are those of ``radotester.qa.checks.run_suite`` for the same
    arguments. Where a delivery fails or its films cannot be read, each test
    is run on its own instead and the tests that cannot be read are ``None``.

    Parameters
    ----------
    program
        The simulator, the tolerances and the settings of the tests.
    state
        How the real machine differs from the nominal one (mm, rad, px).
    noise
        Unit-variance draws of the two deliveries of the suite.
    baseline_offset_mm
        The ball-target offset of the reference state, shape (3,), mm.
    """
    try:
        return run_suite(program, state, noise, baseline_offset_mm)
    except ValueError:
        checks = (
            partial(
                ball_target_check, program, state, noise.ball_target, baseline_offset_mm
            ),
            partial(end_to_end_check, program, state, noise.delivery),
            partial(laser_coincidence_check, program, state),
            partial(path_verification_check, program, state),
            partial(delivery_qa_check, program, state, noise.delivery),
        )
        return tuple(_attempt(check) for check in checks)


def suite_outcomes(reading: SuiteReading) -> list[int]:
    """Return the ``Outcome`` of each test of ``reading``, in its order."""
    return [
        Outcome.UNREADABLE
        if result is None
        else (Outcome.PASSED if result.passed else Outcome.FAILED)
        for result in reading
    ]


@dataclass(frozen=True, eq=False)
class CoverageStudy:
    """What every trial of the coverage analysis is run with.

    Attributes
    ----------
    program
        The simulator and the QA tests with their tolerances (mm) and
        intervals (days).
    budget
        Standard deviations (mm, rad, px) of the machine the faults are put
        on: every error source is active in every trial.
    faults
        The faults studied. The way fault i occurs in a trial is drawn from
        stream i of that trial, so it depends on the place of the fault here.
    suite
        Runs the five tests on a state with the noise of a suite run and the
        baseline offset of the ball-target check, shape (3,) in mm, and
        returns one result per test in the order of ``QATest``, ``None`` for
        a test that could not be read.
    root_seed
        Seed of every random draw: trial t depends on it and on t alone.
    """

    program: QAProgram
    budget: ErrorBudget
    faults: tuple[Fault, ...]
    suite: SuiteFunction
    root_seed: int


def coverage_study(
    program: QAProgram, budget: ErrorBudget, faults: Sequence[Fault], root_seed: int
) -> CoverageStudy:
    """Return the study of ``faults`` on ``program`` with its own suite of tests.

    The machine of every trial is drawn from ``budget`` (mm, rad, px) and the
    suite is ``read_suite`` on ``program``.
    """
    return CoverageStudy(
        program, budget, tuple(faults), partial(read_suite, program), root_seed
    )


@dataclass(frozen=True, eq=False)
class Trial:
    """One trial: a machine without any fault and one run of the suite on it.

    Attributes
    ----------
    background
        The machine drawn from the error budget, before any fault.
    noise
        Unit-variance draws of the two deliveries of the suite run of this
        trial, used on the machine with and without a fault.
    baseline_offset_mm
        Offset of the ball-target check on ``background``, measured with
        noise draws of its own as on an earlier day, target frame, shape
        (3,), mm.
    """

    background: MachineState
    noise: SuiteNoise
    baseline_offset_mm: FloatArray

    def __post_init__(self) -> None:
        """Freeze the baseline and check its shape."""
        freeze_fields(self, {"baseline_offset_mm": (3,)})


def _stream(study: CoverageStudy, index: int, stream: int) -> np.random.Generator:
    """Return the generator of one stream of trial ``index``, freshly seeded."""
    seed = np.random.SeedSequence(study.root_seed, spawn_key=(index, stream))
    return np.random.default_rng(seed)


def draw_trial(study: CoverageStudy, index: int) -> Trial:
    """Return trial ``index`` of ``study``; it depends on the root seed and the index.

    Raises
    ------
    ValueError
        If the target cannot be localised on the machine without a fault, so
        that the ball-target check has no baseline.
    """
    program = study.program
    rng = _stream(study, index, BACKGROUND_STREAM)
    sample = draw_error_sample(rng, program.simulator)
    background = machine_state(sample, study.budget, tuple(ErrorSource))
    noise = draw_suite_noise(program, rng)
    baseline_offset_mm = ball_target_offset_mm(program, background, sample.noise)
    return Trial(background, noise, baseline_offset_mm)


def faulty_state(
    study: CoverageStudy, index: int, trial: Trial, fault: int, magnitude: float
) -> MachineState:
    """Return the machine of a trial with one fault of the study added.

    Parameters
    ----------
    study
        The faults and the root seed.
    index
        Number of the trial.
    trial
        Trial ``index`` of ``study``, as ``draw_trial`` returns it.
    fault
        Place of the fault in ``study.faults``.
    magnitude
        Size of the fault in the unit the fault names, zero or positive.

    Returns
    -------
    The background of the trial with the fault. The direction, sign or choice
    that the fault leaves open is drawn anew from the fault's own stream of
    the trial, so it is the same at every magnitude. A magnitude of zero
    returns the background itself.
    """
    rng = _stream(study, index, FIRST_FAULT_STREAM + fault)
    return apply(study.faults[fault], trial.background, magnitude, rng)


@dataclass(frozen=True, eq=False)
class Sweep:
    """A study and the magnitudes at which each of its faults is tried.

    Attributes
    ----------
    study
        The faults, the tests and the machine they are put on.
    magnitudes
        For each fault of the study, in its unit, shape (n_faults,
        n_magnitudes).
    """

    study: CoverageStudy
    magnitudes: FloatArray

    def __post_init__(self) -> None:
        """Freeze the magnitudes and check that there is one row per fault."""
        freeze_fields(self, {"magnitudes": (len(self.study.faults), -1)})


def trial_outcomes(sweep: Sweep, index: int) -> OutcomeArray:
    """Return the ``Outcome`` of every test for every fault and magnitude of a trial.

    Shape (n_faults, n_magnitudes, n_tests). The machine without a fault is
    run once and stands for every fault at magnitude zero.

    Raises
    ------
    ValueError
        As ``draw_trial``.
    """
    study = sweep.study
    trial = draw_trial(study, index)
    fault_free = suite_outcomes(
        study.suite(trial.background, trial.noise, trial.baseline_offset_mm)
    )
    outcomes = []
    for fault, magnitudes in enumerate(sweep.magnitudes):
        for magnitude in magnitudes:
            state = faulty_state(study, index, trial, fault, float(magnitude))
            outcomes.append(
                fault_free
                if state is trial.background
                else suite_outcomes(
                    study.suite(state, trial.noise, trial.baseline_offset_mm)
                )
            )
    shape = (*sweep.magnitudes.shape, len(fault_free))
    return np.array(outcomes, dtype=np.int8).reshape(shape)


def _outcomes_of_chunk(sweep: Sweep, indices: Sequence[int]) -> OutcomeArray:
    """Return ``trial_outcomes`` of every trial of a chunk, stacked in its order."""
    return np.stack([trial_outcomes(sweep, index) for index in indices])


def fault_magnitudes(faults: Sequence[Fault], steps: int) -> FloatArray:
    """Return the grid of magnitudes of each fault, each in the fault's unit.

    Shape (n_faults, steps + 1): evenly spaced from zero to the largest
    magnitude of interest of the fault.
    """
    largest = np.array([fault.max_magnitude for fault in faults])
    grid: FloatArray = np.linspace(np.zeros(len(faults)), largest, steps + 1, axis=1)
    return grid


@dataclass(frozen=True, eq=False)
class DetectionTable:
    """How often each test fails for each fault at each magnitude of its grid.

    Attributes
    ----------
    fault_keys
        Key of each fault, in the order of the rows.
    tests
        The tests, in the order of the last axis.
    magnitudes
        Grid of each fault in the fault's unit, shape (n_faults,
        n_magnitudes); every row starts at zero.
    trial_count
        Number of trials behind every probability.
    detection_probability
        Fraction of the trials in which the test failed or could not be
        read, shape (n_faults, n_magnitudes, n_tests).
    unreadable_fraction
        Fraction of the trials in which the test could not be read, a part
        of ``detection_probability``, same shape.

    Raises
    ------
    ValueError
        If a shape does not match or a grid does not start at zero.
    """

    fault_keys: tuple[str, ...]
    tests: tuple[QATest, ...]
    magnitudes: FloatArray
    trial_count: int
    detection_probability: FloatArray
    unreadable_fraction: FloatArray

    def __post_init__(self) -> None:
        """Freeze the arrays and check them against the faults and the tests."""
        freeze_fields(self, {"magnitudes": (len(self.fault_keys), -1)})
        shape = (*self.magnitudes.shape, len(self.tests))
        freeze_fields(
            self, dict.fromkeys(("detection_probability", "unreadable_fraction"), shape)
        )
        if np.any(self.magnitudes[:, 0]):
            raise ValueError("the grid of every fault must start at magnitude zero")

    @property
    def false_alarm_rate(self) -> FloatArray:
        """Fraction of the trials in which each test fails without any fault.

        Shape (n_tests,). It is the detection probability at magnitude zero,
        which is the same for every fault.
        """
        rate: FloatArray = self.detection_probability[0, 0]
        return rate


def detection_table(
    study: CoverageStudy, magnitudes: FloatArray, trial_count: int, run: RunSettings
) -> DetectionTable:
    """Return the detection probabilities of ``study`` over ``trial_count`` trials.

    Parameters
    ----------
    study
        The faults, the tests and the machine they are put on.
    magnitudes
        Grid of each fault in the fault's unit, shape (n_faults,
        n_magnitudes), every row starting at zero, as ``fault_magnitudes``
        returns it.
    trial_count
        Number of trials, at least one; trial t is the same in every run.
    run
        Worker processes and trials per chunk. The table is the same, bit
        for bit, whatever they are. With more than one worker ``study`` must
        be picklable.

    Raises
    ------
    ValueError
        If the grid does not hold one row per fault starting at zero, or as
        ``draw_trial``.
    """
    sweep = Sweep(study, magnitudes)
    chunks = map_chunks(_outcomes_of_chunk, sweep, range(trial_count), run)
    outcomes = np.concatenate(chunks)
    return DetectionTable(
        fault_keys=tuple(fault.key for fault in study.faults),
        tests=tuple(QATest),
        magnitudes=sweep.magnitudes,
        trial_count=trial_count,
        detection_probability=np.mean(outcomes != Outcome.PASSED, axis=0),
        unreadable_fraction=np.mean(outcomes == Outcome.UNREADABLE, axis=0),
    )
