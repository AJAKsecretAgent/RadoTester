"""The coverage matrix: how small a fault each test finds, and how soon.

A test detects a fault at a magnitude when its detection probability there
reaches the detection level. A probability is a fraction of a finite number
of trials, so a result that rests on a fraction whose confidence interval
contains the level is marked as undecided: another run of the analysis with
other random draws could give the other answer. Magnitudes are in the unit
each fault names, intervals and times in days.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from radotester.coverage.detection import CountArray, DetectionTable
from radotester.diagnose.evaluate import wilson_interval
from radotester.qa.result import QATest
from radotester.qa.tolerances import QAConfig
from radotester.transforms import BoolArray, FloatArray


def suite_intervals_days(config: QAConfig) -> tuple[float, ...]:
    """Return the interval in days at which each test is run, in ``QATest`` order."""
    return tuple(float(getattr(config, test.value).interval_days) for test in QATest)


def detected(detection_probability: FloatArray, level: float) -> BoolArray:
    """Return where a detection probability reaches ``level``, same shape."""
    reached: BoolArray = detection_probability >= level
    return reached


def smallest_detectable(
    magnitudes: FloatArray, detection_probability: FloatArray, level: float
) -> tuple[float | None, ...]:
    """Return the smallest magnitude of one fault that each test detects.

    Parameters
    ----------
    magnitudes
        Grid of the fault in its unit, increasing, shape (n_magnitudes,).
    detection_probability
        Of each test at each magnitude, shape (n_magnitudes, n_tests).
    level
        Detection probability from which a test counts as detecting.

    Returns
    -------
    For each test the smallest magnitude of the grid at which it detects the
    fault, in the fault's unit, or ``None`` when it detects it nowhere on
    the grid.
    """
    reached = detected(detection_probability, level)
    return tuple(
        float(magnitudes[np.argmax(of_test)]) if np.any(of_test) else None
        for of_test in reached.T
    )


def level_undecided(
    failed_count: int, trial_count: int, level: float, confidence: float
) -> bool:
    """Return whether ``failed_count`` of ``trial_count`` trials leaves the level open.

    That is the case when the Wilson score interval of the fraction, at the
    confidence level ``confidence``, contains ``level``: the trials do not
    tell whether the detection probability lies above or below it.

    Raises
    ------
    ValueError
        If the counts are not ``0 <= failed_count <= trial_count`` with at
        least one trial.
    """
    low, high = wilson_interval(failed_count, trial_count, confidence)
    return low <= level <= high


def cell_undecided(
    failed_count: CountArray, trial_count: int, level: float, confidence: float
) -> bool:
    """Return whether the result of one test for one fault is undecided.

    ``failed_count`` holds the number of the ``trial_count`` trials that the
    test fails at each magnitude of the fault's grid, shape (n_magnitudes,).
    Where the test detects the fault, its smallest detectable magnitude is
    undecided when the level is open, as ``level_undecided`` states, at that
    magnitude or at the step of the grid below it: the true smallest
    detectable magnitude may then lie a step or more to either side. Where
    the test does not detect the fault, the result is undecided when the
    level is open at the magnitude of its highest detection probability.
    """
    reached = detected(failed_count / trial_count, level)
    if np.any(reached):
        first = int(np.argmax(reached))
        steps = range(max(first - 1, 0), first + 1)
    else:
        highest = int(np.argmax(failed_count))
        steps = range(highest, highest + 1)
    return any(
        level_undecided(int(failed_count[step]), trial_count, level, confidence)
        for step in steps
    )


def time_to_detection_days(
    detection_probability: FloatArray, interval_days: Sequence[float], level: float
) -> float | None:
    """Return the delay in days until a test next run detects one fault.

    It is the interval of the most frequent test that detects the fault at
    this magnitude, that is, fails in at least the fraction ``level`` of its
    occurrences: the delay until that test is next run when the fault
    appears just after a run of it. It bounds the delay only for the
    occurrences that this test catches. The others pass it; where the miss
    comes from the way the fault occurred (its direction, for instance) and
    not from noise, they pass it again at later runs and stay unnoticed
    until a less frequent test catches them, or for good.
    ``detection_probability`` holds one value per test, shape (n_tests,),
    and ``interval_days`` the interval of each test.

    Returns
    -------
    The interval in days, or ``None`` when no test detects the fault.
    """
    reached = detected(detection_probability, level)
    intervals = [
        interval
        for interval, found in zip(interval_days, reached, strict=True)
        if found
    ]
    return min(intervals, default=None)


def time_undecided(
    reached: Sequence[bool], open_level: Sequence[bool], interval_days: Sequence[float]
) -> bool:
    """Return whether the time to detection of one fault is undecided.

    For each test, ``reached`` says whether it detects the fault at the
    magnitude in question, ``open_level`` whether its level is open there as
    ``level_undecided`` states, and ``interval_days`` how often it is run.
    The time to detection is undecided when a more frequent test than the
    one it is read from might detect the fault too, or when every test it
    could be read from might not detect the fault after all.
    """
    intervals = [
        interval
        for interval, found in zip(interval_days, reached, strict=True)
        if found
    ]
    days = min(intervals, default=np.inf)
    faster_open = any(
        is_open and interval < days
        for is_open, interval in zip(open_level, interval_days, strict=True)
    )
    holders_open = [
        is_open
        for is_open, found, interval in zip(
            open_level, reached, interval_days, strict=True
        )
        if found and interval == days
    ]
    return faster_open or (bool(holders_open) and all(holders_open))


def largest_below_level_index(detection_probability: FloatArray, level: float) -> int:
    """Return the place on its grid of the largest magnitude no test detects.

    That is the last magnitude at which no single test reaches the detection
    level. A test can still fail there in most of the trials: the magnitude
    is below the level, not unnoticed. ``detection_probability`` has shape
    (n_magnitudes, n_tests).

    Raises
    ------
    ValueError
        If a test reaches the level at every magnitude of the grid, zero
        included: it fails at the detection level without any fault.
    """
    below = ~np.any(detected(detection_probability, level), axis=1)
    if not np.any(below):
        raise ValueError(
            "no magnitude of the grid is below the detection level for every "
            "test: a test fails at the detection level even without a fault"
        )
    return int(np.flatnonzero(below)[-1])


@dataclass(frozen=True)
class FaultCoverage:
    """How the suite covers one fault.

    Attributes
    ----------
    key
        Key of the fault.
    smallest_detectable
        For each test, in the order of the matrix, the smallest magnitude of
        the grid that the test detects, in the fault's unit; ``None`` where
        the test does not detect the fault within its range.
    highest_probability
        For each test, its highest detection probability over the grid of
        the fault: zero where the test fails in no trial at any magnitude,
        and below the detection level, but possibly close to it, where
        ``smallest_detectable`` is ``None``.
    undecided
        For each test, whether its entry above is undecided at its number of
        trials, as ``cell_undecided`` states.
    days_at_largest
        Time to detection in days of the fault at its largest magnitude of
        interest, as ``time_to_detection_days`` states; ``None`` when no
        test detects it there.
    days_undecided
        Whether ``days_at_largest`` is undecided, as ``time_undecided``
        states.
    """

    key: str
    smallest_detectable: tuple[float | None, ...]
    highest_probability: tuple[float, ...]
    undecided: tuple[bool, ...]
    days_at_largest: float | None
    days_undecided: bool


@dataclass(frozen=True)
class CoverageMatrix:
    """Which test finds which fault, how small and how soon.

    Attributes
    ----------
    tests
        The tests, in the order of the columns.
    interval_days
        Interval in days at which each test is run. It is also the time to
        detection of a cell: the delay until the next run of that test,
        which catches at least the fraction ``detection_level`` of the
        occurrences of a fault of that size.
    detection_level
        Detection probability from which a test counts as detecting.
    confidence_level
        Confidence level of the intervals by which a result counts as
        undecided.
    trial_counts
        Number of trials behind the probabilities of each test.
    false_alarm_count
        Number of the trials of each test in which it fails without any
        fault.
    faults
        One row per fault, in the order of the detection table.
    """

    tests: tuple[QATest, ...]
    interval_days: tuple[float, ...]
    detection_level: float
    confidence_level: float
    trial_counts: tuple[int, ...]
    false_alarm_count: tuple[int, ...]
    faults: tuple[FaultCoverage, ...]

    @property
    def false_alarm_rate(self) -> tuple[float, ...]:
        """Fraction of the trials of each test in which it fails without any fault."""
        return tuple(
            count / trials
            for count, trials in zip(
                self.false_alarm_count, self.trial_counts, strict=True
            )
        )

    @property
    def false_alarm_bound(self) -> tuple[float, ...]:
        """Upper end of the interval of the false-alarm rate of each test.

        The Wilson score interval at ``confidence_level`` of the count among
        the trials of the test. A count of zero does not show a rate of
        zero, only a rate below this bound.
        """
        return tuple(
            wilson_interval(count, trials, self.confidence_level)[1]
            for count, trials in zip(
                self.false_alarm_count, self.trial_counts, strict=True
            )
        )


def _fault_coverage(
    table: DetectionTable,
    row: int,
    interval_days: Sequence[float],
    level: float,
    confidence: float,
) -> FaultCoverage:
    """Return the coverage of the fault in row ``row`` of ``table``."""
    probability = table.detection_probability[row]
    failed = table.failed_count[row]
    counts = table.trial_counts
    open_at_largest = [
        level_undecided(int(count), trials, level, confidence)
        for count, trials in zip(failed[-1], counts, strict=True)
    ]
    reached_at_largest = detected(probability[-1], level).tolist()
    return FaultCoverage(
        key=table.fault_keys[row],
        smallest_detectable=smallest_detectable(
            table.magnitudes[row], probability, level
        ),
        highest_probability=tuple(np.max(probability, axis=0).tolist()),
        undecided=tuple(
            cell_undecided(failed[:, test], trials, level, confidence)
            for test, trials in enumerate(counts)
        ),
        days_at_largest=time_to_detection_days(probability[-1], interval_days, level),
        days_undecided=time_undecided(
            reached_at_largest, open_at_largest, interval_days
        ),
    )


def coverage_matrix(
    table: DetectionTable,
    interval_days: Sequence[float],
    level: float,
    confidence: float,
) -> CoverageMatrix:
    """Return the coverage matrix of a detection table.

    Parameters
    ----------
    table
        How often each test fails for every fault at every magnitude.
    interval_days
        Interval in days at which each test of ``table`` is run.
    level
        Detection probability from which a test counts as detecting.
    confidence
        Confidence level, between zero and one, of the intervals by which a
        result counts as undecided.

    Raises
    ------
    ValueError
        If there is not one interval per test.
    """
    if len(interval_days) != len(table.tests):
        raise ValueError(
            f"expected one interval for each of {len(table.tests)} tests, "
            f"got {len(interval_days)}"
        )
    return CoverageMatrix(
        tests=table.tests,
        interval_days=tuple(interval_days),
        detection_level=level,
        confidence_level=confidence,
        trial_counts=table.trial_counts,
        false_alarm_count=table.false_alarm_count,
        faults=tuple(
            _fault_coverage(table, row, interval_days, level, confidence)
            for row in range(len(table.fault_keys))
        ),
    )
