"""What slips through: the dose delivered when a fault passes every test.

Each fault is taken at one magnitude: the largest of its grid at which no
single test reaches the detection level. A test can still fail there in most
occurrences, so the fault at that magnitude is not unnoticed as such. What
goes unnoticed are the occurrences in which all five tests pass, and the
paired trials of the detection run say which those are: the fault is put on
the machines of those same trials and the plan is delivered with the noise
of the film delivery of that trial. Three numbers describe the delivered
dose against the planned one: how far it moved, how much more blurred it is
and how much of the target ball it no longer covers. They are given for the
occurrences that pass all five tests and, apart, for all occurrences.

The dose shift is the quantity that the end-to-end test measures on the
same delivery, so in an occurrence that passes that test it is below the
tolerance of the test by construction; a second delivery on the same
machine differs from it by the noise of the localisations. A test that
catches a fault catches it only when it is next run: that delay is the time
to detection of ``radotester.coverage.matrix``, not a subject of this
module. Lengths in mm; the target frame is fixed in the phantom.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from radotester.coverage.detection import (
    CoverageStudy,
    DetectionTable,
    Sweep,
    draw_trial,
    faulty_state,
)
from radotester.coverage.matrix import detected, largest_below_level_index
from radotester.delivery import BeamAxis, fixed_beams, tracked_beams
from radotester.dose.e2e import measure_e2e
from radotester.dose.film import film_dose
from radotester.dose.volume import target_coverage
from radotester.errors.imaging import LocalizationNoise
from radotester.errors.state import MachineState
from radotester.montecarlo.parallel import RunSettings, map_chunks
from radotester.simulation import Simulator, planned_target_pose
from radotester.transforms import FloatArray

PERCENTAGE_POINTS = 100.0

# What is measured on one delivery: the length of the end-to-end offset in
# mm, the blur of the films in mm and the covered fraction of the target ball.
MEASURE_COUNT = 3


@dataclass(frozen=True)
class PlanDose:
    """The planned dose as the measures of this module see it.

    Attributes
    ----------
    penumbra_mm
        Blur of the planned films, mm.
    threshold
        The plan's isodose level as an absolute dose, in the unit of the
        beam weights, as ``isodose_threshold`` returns it.
    coverage
        Fraction of the ball target that the plan covers at ``threshold``.
    """

    penumbra_mm: float
    threshold: float
    coverage: float


def isodose_threshold(simulator: Simulator) -> float:
    """Return the plan's isodose level as an absolute dose, in the unit of the weights.

    It is the isodose level of the end-to-end metric times the largest
    planned dose in the ball target.
    """
    return simulator.dose.metric.isodose_level * simulator.planned_max


def plan_dose(simulator: Simulator) -> PlanDose:
    """Return the blur, the isodose threshold and the coverage of the plan."""
    dose = simulator.dose
    room = simulator.room
    planned = measure_e2e(
        dose.films, simulator.planned_films, simulator.planned_films, dose.metric
    )
    nominal = MachineState.nominal(len(room.imaging.cameras))
    threshold = isodose_threshold(simulator)
    coverage = target_coverage(
        dose.beam,
        fixed_beams(room, nominal, BeamAxis.RADIATION),
        simulator.weights,
        dose.ball,
        threshold,
    )
    return PlanDose(planned.penumbra_mm, threshold, coverage)


def delivered_dose(
    simulator: Simulator,
    state: MachineState,
    noise: LocalizationNoise,
    threshold: float,
) -> list[float]:
    """Return the three measures of one image-guided delivery of the plan.

    Parameters
    ----------
    simulator
        The room, the dose model and the plan.
    state
        How the real machine differs from the nominal one (mm, rad, px).
    noise
        Unit-variance draws of the localisations, one acquisition per node.
    threshold
        Absolute dose, in the unit of the beam weights, that a voxel of the
        ball target must reach to count as covered.

    Returns
    -------
    The length of the end-to-end offset in mm, the blur of the films in mm
    and the covered fraction of the ball target; three NaN when the delivery
    cannot be simulated or its films cannot be read.
    """
    dose = simulator.dose
    try:
        T_target_source = tracked_beams(
            simulator.room, state, planned_target_pose(), noise
        )
        films = tuple(
            film_dose(dose.beam, T_target_source, simulator.weights, film)
            for film in dose.films
        )
        result = measure_e2e(dose.films, simulator.planned_films, films, dose.metric)
        covered = target_coverage(
            dose.beam, T_target_source, simulator.weights, dose.ball, threshold
        )
    except ValueError:
        return [np.nan] * MEASURE_COUNT
    return [result.total_mm, result.penumbra_mm, covered]


def trial_doses(sweep: Sweep, index: int) -> FloatArray:
    """Return the measures of the deliveries of one trial.

    Shape (1 + n_faults, 3): the machine of the trial without a fault, then
    with each fault of the study at the one magnitude ``sweep`` holds for it
    (shape (n_faults, 1)); the columns are those of ``delivered_dose``.

    Raises
    ------
    ValueError
        As ``radotester.coverage.detection.draw_trial``.
    """
    study = sweep.study
    simulator = study.program.simulator
    threshold = isodose_threshold(simulator)
    trial = draw_trial(study, index)
    noise = trial.noise.delivery
    fault_free = delivered_dose(simulator, trial.background, noise, threshold)
    rows = [fault_free]
    for fault, magnitude in enumerate(sweep.magnitudes[:, 0]):
        state = faulty_state(study, index, trial, fault, float(magnitude))
        rows.append(
            fault_free
            if state is trial.background
            else delivered_dose(simulator, state, noise, threshold)
        )
    return np.array(rows)


def _doses_of_chunk(sweep: Sweep, indices: Sequence[int]) -> FloatArray:
    """Return ``trial_doses`` of every trial of a chunk, stacked in its order."""
    return np.stack([trial_doses(sweep, index) for index in indices])


@dataclass(frozen=True)
class DoseEffect:
    """Effect on the dose over some deliveries, those that could be read.

    Attributes
    ----------
    delivery_count
        Number of deliveries described, at least one.
    shift_mm
        Mean length of the end-to-end offset of the delivered dose, mm.
    largest_shift_mm
        Largest length of that offset in one delivery, mm.
    blur_rise_mm
        Mean blur of the delivered films less the blur of the plan, mm.
    coverage_loss_points
        Coverage of the ball target by the plan less the mean coverage
        delivered, at the plan's isodose level, in percentage points.
    largest_coverage_loss_points
        The same loss for the delivery that covers the target least, in
        percentage points.
    unreadable_count
        Number of deliveries left out because they could not be read.
    """

    delivery_count: int
    shift_mm: float
    largest_shift_mm: float
    blur_rise_mm: float
    coverage_loss_points: float
    largest_coverage_loss_points: float
    unreadable_count: int


def dose_effect(measures: FloatArray, plan: PlanDose) -> DoseEffect | None:
    """Return the effect of deliveries measured as ``delivered_dose`` does.

    ``measures`` has shape (n_deliveries, 3); a row of NaN is a delivery
    that could not be read. The result is ``None`` when there is no delivery
    that could be read.
    """
    readable = measures[~np.isnan(measures).any(axis=1)]
    if not len(readable):
        return None
    shift_mm, penumbra_mm, coverage = np.mean(readable, axis=0)
    least_covered = float(np.min(readable[:, 2]))
    return DoseEffect(
        delivery_count=len(readable),
        shift_mm=float(shift_mm),
        largest_shift_mm=float(np.max(readable[:, 0])),
        blur_rise_mm=float(penumbra_mm - plan.penumbra_mm),
        coverage_loss_points=float(PERCENTAGE_POINTS * (plan.coverage - coverage)),
        largest_coverage_loss_points=PERCENTAGE_POINTS
        * (plan.coverage - least_covered),
        unreadable_count=len(measures) - len(readable),
    )


def _effect_of_all(measures: FloatArray, plan: PlanDose) -> DoseEffect:
    """Return ``dose_effect`` of all the trials of one case.

    Raises
    ------
    ValueError
        If no delivery could be read.
    """
    effect = dose_effect(measures, plan)
    if effect is None:
        raise ValueError("no delivery could be read: there is no dose to describe")
    return effect


@dataclass(frozen=True)
class FaultSlip:
    """One fault at the magnitude studied, and the dose it leads to.

    Attributes
    ----------
    key
        Key of the fault.
    magnitude
        The magnitude delivered, in the fault's unit: the largest of its
        grid at which no single test reaches the detection level.
    range_end
        Whether no test reaches the detection level anywhere on the grid of
        the fault, so that ``magnitude`` is the end of the range studied.
    best_detection
        Largest detection probability of a single test at ``magnitude``:
        below the detection level, but a test can fail in most trials.
    passed_count
        Number of the paired trials in which the fault at ``magnitude``
        passes all five tests: the occurrences that go unnoticed.
    passed
        Effect on the dose, against the plan, in those trials alone;
        ``None`` when there is none whose delivery could be read.
    all_trials
        Effect on the dose over all paired trials, those in which a test
        fails included.
    """

    key: str
    magnitude: float
    range_end: bool
    best_detection: float
    passed_count: int
    passed: DoseEffect | None
    all_trials: DoseEffect


@dataclass(frozen=True)
class SlipThrough:
    """What passes the suite, and the dose it leads to.

    Attributes
    ----------
    trial_count
        Number of paired trials: all five tests and the dose on the same
        machine with the same noise.
    detection_level
        Detection probability from which a test counts as detecting; it
        sets the magnitude at which each fault is taken.
    end_to_end_tolerance_mm
        Tolerance of the end-to-end test, mm: the dose shift of a delivery
        that passes that test lies below it by construction.
    fault_free
        Effect, against the plan, of the machines drawn from the error
        budget without any fault: what every fault below adds to.
    faults
        One entry per fault, in the order of the study.
    """

    trial_count: int
    detection_level: float
    end_to_end_tolerance_mm: float
    fault_free: DoseEffect
    faults: tuple[FaultSlip, ...]


def slip_through(
    study: CoverageStudy, table: DetectionTable, level: float, run: RunSettings
) -> SlipThrough:
    """Return the dose that each fault leads to where it passes the suite.

    Each fault is taken at the largest magnitude of its grid at which no
    single test reaches ``level``, and delivered on the machines of the
    paired trials of ``table``. The trials in which all five tests pass at
    that magnitude are described apart from all trials.

    Parameters
    ----------
    study
        The study ``table`` was computed from; the trials are the same.
    table
        How often each test fails for each fault of ``study``, in its
        order, and which paired trials pass the whole suite.
    level
        Detection probability from which a test counts as detecting.
    run
        Worker processes and trials per chunk; neither changes a result.

    Raises
    ------
    ValueError
        If ``table`` does not hold the faults of ``study``, a test fails at
        the detection level without any fault, or no delivery of a fault
        could be read.
    """
    keys = tuple(fault.key for fault in study.faults)
    if keys != table.fault_keys:
        raise ValueError("the table does not hold the faults of the study")
    probability = table.detection_probability
    places = [largest_below_level_index(of_fault, level) for of_fault in probability]
    rows = range(len(keys))
    magnitudes = table.magnitudes[rows, places]
    sweep = Sweep(study, magnitudes[:, np.newaxis])
    trial_count = len(table.suite_passed)
    chunks = map_chunks(_doses_of_chunk, sweep, range(trial_count), run)
    measures = np.concatenate(chunks)
    plan = plan_dose(study.program.simulator)
    faults = []
    for row, place in zip(rows, places, strict=True):
        passed = table.suite_passed[:, row, place]
        of_fault = measures[:, 1 + row]
        faults.append(
            FaultSlip(
                key=keys[row],
                magnitude=float(magnitudes[row]),
                range_end=not np.any(detected(probability[row], level)),
                best_detection=float(np.max(probability[row, place])),
                passed_count=int(np.sum(passed)),
                passed=dose_effect(of_fault[passed], plan),
                all_trials=_effect_of_all(of_fault, plan),
            )
        )
    return SlipThrough(
        trial_count=trial_count,
        detection_level=level,
        end_to_end_tolerance_mm=study.program.config.end_to_end.tolerance_mm,
        fault_free=_effect_of_all(measures[:, 0], plan),
        faults=tuple(faults),
    )


def ranked(faults: Sequence[FaultSlip]) -> tuple[FaultSlip, ...]:
    """Return ``faults`` by the dose in the occurrences that pass every test.

    The largest mean loss of target coverage in those occurrences comes
    first; faults of equal loss are ordered by their mean dose shift there,
    in mm, largest first. Faults without such an occurrence come last. Ties
    keep the order they came in.
    """

    def unnoticed(fault: FaultSlip) -> tuple[bool, float, float]:
        if fault.passed is None:
            return (False, 0.0, 0.0)
        return (True, fault.passed.coverage_loss_points, fault.passed.shift_mm)

    return tuple(sorted(faults, key=unnoticed, reverse=True))
