"""Detection probability of every fault by every QA test, by Monte Carlo.

A trial is one machine drawn from the error budget, the noise of one run of
the QA suite and the baseline of the daily check taken on that machine. Each
fault is put on the machine of the trial at every magnitude of its grid, in
the one way drawn for that trial, and tests are run on the result. The
detection probability of a fault at a magnitude by a test is the fraction of
the trials of that test in which it fails or cannot be read.

The tests do not all have the same number of trials. In the first trials,
the paired ones, all five tests are run on the same machine with the same
noise, so that it is known which occurrences of a fault pass the whole
suite. The trials after them run only the tests that need no film, which
cost a small fraction of a film delivery, so that their probabilities are
known more precisely.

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
from radotester.transforms import BoolArray, FloatArray, freeze_fields

# Streams of random numbers of one trial: one for the machine and its noise,
# then one per fault of the study, in the order of its faults.
BACKGROUND_STREAM = 0
FIRST_FAULT_STREAM = 1

# The tests that deliver no dose to film: the ball-target check aims two
# image-guided beams and the other two read the laser axis without imaging.
# The end-to-end test and the delivery QA read the films of a delivery of the
# whole plan.
FILM_FREE_TESTS = (
    QATest.BALL_TARGET,
    QATest.LASER_COINCIDENCE,
    QATest.PATH_VERIFICATION,
)

OutcomeArray = NDArray[np.int8]
CountArray = NDArray[np.int64]

# One result per test asked for, in the order asked; ``None`` for a test that
# could not be read.
SuiteReading = tuple[QAResult | None, ...]
SuiteFunction = Callable[
    [MachineState, SuiteNoise, FloatArray, Sequence[QATest]], SuiteReading
]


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
    tests: Sequence[QATest],
) -> SuiteReading:
    """Return the results of some QA tests on one state, unreadable ones marked.

    Each result is what the function of that test in ``radotester.qa.checks``
    returns for the same state and draws, so a test gives the same result
    whichever other tests are asked for with it. All five tests in the order
    of ``QATest`` are run as ``run_suite`` runs them, on the films of one
    delivery; where that delivery fails or its films cannot be read, and for
    any other choice of tests, each test is run on its own and the tests
    that cannot be read are ``None``.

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
    tests
        The tests to run, in the order of the results.
    """
    if tuple(tests) == tuple(QATest):
        try:
            return run_suite(program, state, noise, baseline_offset_mm)
        except ValueError:
            pass
    checks = {
        QATest.BALL_TARGET: partial(
            ball_target_check, program, state, noise.ball_target, baseline_offset_mm
        ),
        QATest.END_TO_END: partial(end_to_end_check, program, state, noise.delivery),
        QATest.LASER_COINCIDENCE: partial(laser_coincidence_check, program, state),
        QATest.PATH_VERIFICATION: partial(path_verification_check, program, state),
        QATest.DELIVERY_QA: partial(delivery_qa_check, program, state, noise.delivery),
    }
    return tuple(_attempt(checks[test]) for test in tests)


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
        Runs the tests asked for on a state with the noise of a suite run
        and the baseline offset of the ball-target check, shape (3,) in mm,
        and returns one result per test in the order asked, ``None`` for a
        test that could not be read. The result of a test must not depend on
        the other tests asked for with it.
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


def trial_outcomes(sweep: Sweep, index: int, tests: Sequence[QATest]) -> OutcomeArray:
    """Return the ``Outcome`` of some tests for every fault and magnitude of a trial.

    Shape (n_faults, n_magnitudes, len(tests)), the tests in the order of
    ``tests``. The machine without a fault is run once and stands for every
    fault at magnitude zero.

    Raises
    ------
    ValueError
        As ``draw_trial``.
    """
    study = sweep.study
    trial = draw_trial(study, index)
    fault_free = suite_outcomes(
        study.suite(trial.background, trial.noise, trial.baseline_offset_mm, tests)
    )
    outcomes = []
    for fault, magnitudes in enumerate(sweep.magnitudes):
        for magnitude in magnitudes:
            state = faulty_state(study, index, trial, fault, float(magnitude))
            outcomes.append(
                fault_free
                if state is trial.background
                else suite_outcomes(
                    study.suite(state, trial.noise, trial.baseline_offset_mm, tests)
                )
            )
    shape = (*sweep.magnitudes.shape, len(tests))
    return np.array(outcomes, dtype=np.int8).reshape(shape)


@dataclass(frozen=True, eq=False)
class SweepTests:
    """What a worker needs to run some tests on the trials of a chunk.

    Attributes
    ----------
    sweep
        The study and the magnitudes of each of its faults.
    tests
        The tests to run in each trial, in the order of the outcomes.
    """

    sweep: Sweep
    tests: tuple[QATest, ...]


def _outcomes_of_chunk(task: SweepTests, indices: Sequence[int]) -> OutcomeArray:
    """Return ``trial_outcomes`` of every trial of a chunk, stacked in its order."""
    return np.stack(
        [trial_outcomes(task.sweep, index, task.tests) for index in indices]
    )


def _outcomes(
    sweep: Sweep, tests: Sequence[QATest], trials: range, run: RunSettings
) -> OutcomeArray:
    """Return the outcomes of ``tests`` in ``trials``, one trial per row.

    Shape (len(trials), n_faults, n_magnitudes, len(tests)).
    """
    empty = np.empty((0, *sweep.magnitudes.shape, len(tests)), dtype=np.int8)
    task = SweepTests(sweep, tuple(tests))
    chunks = map_chunks(_outcomes_of_chunk, task, trials, run)
    return np.concatenate([empty, *chunks])


def fault_magnitudes(faults: Sequence[Fault], steps: int) -> FloatArray:
    """Return the grid of magnitudes of each fault, each in the fault's unit.

    Shape (n_faults, steps + 1): evenly spaced from zero to the largest
    magnitude of interest of the fault.
    """
    largest = np.array([fault.max_magnitude for fault in faults])
    grid: FloatArray = np.linspace(np.zeros(len(faults)), largest, steps + 1, axis=1)
    return grid


@dataclass(frozen=True)
class TrialCounts:
    """How many trials are run, and with which tests.

    Attributes
    ----------
    paired
        Number of paired trials, the first ones: all five tests are run on
        the same machine with the same noise. They are the trials behind the
        two film tests.
    film_free
        Number of trials behind each test of ``FILM_FREE_TESTS``, the paired
        ones included: the trials after the paired ones run those tests
        alone.

    Raises
    ------
    ValueError
        If there is no paired trial, or fewer trials of the film-free tests
        than paired ones.
    """

    paired: int
    film_free: int

    def __post_init__(self) -> None:
        """Check that the paired trials are a non-empty part of the others."""
        if not 1 <= self.paired <= self.film_free:
            raise ValueError(
                "expected at least one paired trial and no fewer trials of the "
                f"film-free tests, got {self.paired} and {self.film_free}"
            )

    def of_tests(self, tests: Sequence[QATest]) -> tuple[int, ...]:
        """Return the number of trials behind each of ``tests``, in their order."""
        return tuple(
            self.film_free if test in FILM_FREE_TESTS else self.paired for test in tests
        )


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
    trial_counts
        Number of trials behind each test, in the order of ``tests``.
    failed_count
        Number of the trials of each test in which it failed or could not be
        read, shape (n_faults, n_magnitudes, n_tests).
    unreadable_count
        Number of the trials of each test in which it could not be read, a
        part of ``failed_count``, same shape.
    suite_passed
        Whether all the tests passed in each paired trial, shape (n_paired,
        n_faults, n_magnitudes): the occurrences of a fault that the whole
        suite lets through.

    Raises
    ------
    ValueError
        If a shape does not match, a grid does not start at zero or a count
        is not between zero and the number of trials of its test.
    """

    fault_keys: tuple[str, ...]
    tests: tuple[QATest, ...]
    magnitudes: FloatArray
    trial_counts: tuple[int, ...]
    failed_count: CountArray
    unreadable_count: CountArray
    suite_passed: BoolArray

    def __post_init__(self) -> None:
        """Freeze the arrays and check them against the faults and the tests."""
        freeze_fields(self, {"magnitudes": (len(self.fault_keys), -1)})
        grid = self.magnitudes.shape
        if np.any(self.magnitudes[:, 0]):
            raise ValueError("the grid of every fault must start at magnitude zero")
        if len(self.trial_counts) != len(self.tests):
            raise ValueError(
                f"expected a trial count for each of {len(self.tests)} tests, "
                f"got {len(self.trial_counts)}"
            )
        for name in ("failed_count", "unreadable_count"):
            counts = np.array(getattr(self, name), dtype=np.int64)
            if counts.shape != (*grid, len(self.tests)):
                raise ValueError(
                    f"{name} must have shape {(*grid, len(self.tests))}, "
                    f"got {counts.shape}"
                )
            if np.any(counts < 0) or np.any(counts > np.array(self.trial_counts)):
                raise ValueError(
                    f"{name} must lie between zero and the trials of each test"
                )
            counts.setflags(write=False)
            object.__setattr__(self, name, counts)
        passed = np.array(self.suite_passed, dtype=np.bool_)
        if passed.shape[1:] != grid:
            raise ValueError(
                f"suite_passed must have shape (n_paired, {grid[0]}, {grid[1]}), "
                f"got {passed.shape}"
            )
        passed.setflags(write=False)
        object.__setattr__(self, "suite_passed", passed)

    @property
    def detection_probability(self) -> FloatArray:
        """Fraction of the trials of each test in which it failed or was unreadable.

        Shape (n_faults, n_magnitudes, n_tests).
        """
        probability: FloatArray = self.failed_count / np.array(self.trial_counts)
        return probability

    @property
    def unreadable_fraction(self) -> FloatArray:
        """Fraction of the trials of each test in which it could not be read.

        A part of ``detection_probability``, same shape.
        """
        fraction: FloatArray = self.unreadable_count / np.array(self.trial_counts)
        return fraction

    @property
    def false_alarm_count(self) -> tuple[int, ...]:
        """Number of the trials of each test in which it fails without any fault.

        It is the count at magnitude zero, which is the same for every fault.
        """
        return tuple(int(count) for count in self.failed_count[0, 0])

    @property
    def false_alarm_rate(self) -> FloatArray:
        """Fraction of the trials of each test in which it fails without any fault.

        Shape (n_tests,). It is the detection probability at magnitude zero,
        which is the same for every fault.
        """
        rate: FloatArray = self.detection_probability[0, 0]
        return rate


def detection_table(
    study: CoverageStudy, magnitudes: FloatArray, trials: TrialCounts, run: RunSettings
) -> DetectionTable:
    """Return how often each test of ``study`` fails, over the trials of ``trials``.

    Trials 0 to ``trials.paired`` - 1 run all five tests; the trials from
    there to ``trials.film_free`` - 1 run the tests of ``FILM_FREE_TESTS``
    alone. Trial t is the same in every run and for every choice of counts,
    so a larger count adds trials to those of a smaller one.

    Parameters
    ----------
    study
        The faults, the tests and the machine they are put on.
    magnitudes
        Grid of each fault in the fault's unit, shape (n_faults,
        n_magnitudes), every row starting at zero, as ``fault_magnitudes``
        returns it.
    trials
        Number of paired trials and of trials of the film-free tests.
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
    tests = tuple(QATest)
    paired = _outcomes(sweep, tests, range(trials.paired), run)
    film_free = _outcomes(
        sweep, FILM_FREE_TESTS, range(trials.paired, trials.film_free), run
    )
    failed = np.sum(paired != Outcome.PASSED, axis=0)
    unreadable = np.sum(paired == Outcome.UNREADABLE, axis=0)
    columns = [tests.index(test) for test in FILM_FREE_TESTS]
    failed[..., columns] += np.sum(film_free != Outcome.PASSED, axis=0)
    unreadable[..., columns] += np.sum(film_free == Outcome.UNREADABLE, axis=0)
    return DetectionTable(
        fault_keys=tuple(fault.key for fault in study.faults),
        tests=tests,
        magnitudes=sweep.magnitudes,
        trial_counts=trials.of_tests(tests),
        failed_count=failed,
        unreadable_count=unreadable,
        suite_passed=np.all(paired == Outcome.PASSED, axis=-1),
    )
