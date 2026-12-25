"""The coverage matrix: how small a fault each test finds, and how soon.

A test detects a fault at a magnitude when its detection probability there
reaches the detection level. Magnitudes are in the unit each fault names,
intervals and times in days.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from radotester.coverage.detection import DetectionTable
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


def time_to_detection_days(
    detection_probability: FloatArray, interval_days: Sequence[float], level: float
) -> float | None:
    """Return how long one fault at one magnitude can stay unnoticed, in days.

    That is the interval of the most frequent test that detects the fault:
    the time until that test is next run when the fault appears just after
    it. ``detection_probability`` holds one value per test, shape (n_tests,),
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


def largest_silent_index(detection_probability: FloatArray, level: float) -> int:
    """Return the place on its grid of the largest silent magnitude of one fault.

    A magnitude is silent when no test detects the fault there.
    ``detection_probability`` has shape (n_magnitudes, n_tests).

    Raises
    ------
    ValueError
        If no magnitude of the grid is silent, which means that a test fails
        at the detection level without any fault.
    """
    silent = ~np.any(detected(detection_probability, level), axis=1)
    if not np.any(silent):
        raise ValueError(
            "no magnitude of the grid passes every test: a test fails at the "
            "detection level even without a fault"
        )
    return int(np.flatnonzero(silent)[-1])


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
    days_at_largest
        Time to detection in days of the fault at its largest magnitude of
        interest; ``None`` when no test detects it there.
    silent_magnitude
        Largest magnitude of the grid, in the fault's unit, at which no test
        detects the fault.
    silent_detection
        Largest detection probability of a single test at
        ``silent_magnitude``: below the detection level, but not zero when
        the suite finds the fault in some of the trials.
    never_detected
        Whether no test detects the fault anywhere on its grid;
        ``silent_magnitude`` is then its largest magnitude of interest.
    """

    key: str
    smallest_detectable: tuple[float | None, ...]
    days_at_largest: float | None
    silent_magnitude: float
    silent_detection: float
    never_detected: bool


@dataclass(frozen=True)
class CoverageMatrix:
    """Which test finds which fault, how small and how soon.

    Attributes
    ----------
    tests
        The tests, in the order of the columns.
    interval_days
        Interval in days at which each test is run. It is also the time to
        detection of a cell: the longest a fault of that size stays
        unnoticed when only that test is counted on.
    detection_level
        Detection probability from which a test counts as detecting.
    trial_count
        Number of trials behind every probability.
    false_alarm_rate
        Fraction of the trials in which each test fails without any fault.
    faults
        One row per fault, in the order of the detection table.
    """

    tests: tuple[QATest, ...]
    interval_days: tuple[float, ...]
    detection_level: float
    trial_count: int
    false_alarm_rate: tuple[float, ...]
    faults: tuple[FaultCoverage, ...]


def _fault_coverage(
    table: DetectionTable, row: int, interval_days: Sequence[float], level: float
) -> FaultCoverage:
    """Return the coverage of the fault in row ``row`` of ``table``."""
    magnitudes = table.magnitudes[row]
    probability = table.detection_probability[row]
    smallest = smallest_detectable(magnitudes, probability, level)
    silent = largest_silent_index(probability, level)
    return FaultCoverage(
        key=table.fault_keys[row],
        smallest_detectable=smallest,
        days_at_largest=time_to_detection_days(probability[-1], interval_days, level),
        silent_magnitude=float(magnitudes[silent]),
        silent_detection=float(np.max(probability[silent])),
        never_detected=all(magnitude is None for magnitude in smallest),
    )


def coverage_matrix(
    table: DetectionTable, interval_days: Sequence[float], level: float
) -> CoverageMatrix:
    """Return the coverage matrix of a detection table.

    Parameters
    ----------
    table
        Detection probability of every fault at every magnitude by every test.
    interval_days
        Interval in days at which each test of ``table`` is run.
    level
        Detection probability from which a test counts as detecting.

    Raises
    ------
    ValueError
        If there is not one interval per test, or a test fails at the
        detection level without any fault.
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
        trial_count=table.trial_count,
        false_alarm_rate=tuple(table.false_alarm_rate.tolist()),
        faults=tuple(
            _fault_coverage(table, row, interval_days, level)
            for row in range(len(table.fault_keys))
        ),
    )
