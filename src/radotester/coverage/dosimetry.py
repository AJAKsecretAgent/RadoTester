"""What slips through: the dose delivered with a fault that passes every test.

Each fault is put, at one magnitude, on the machines of the same trials as
the detection run, and the plan is delivered with the noise of the film
delivery of that trial. Three numbers describe the delivered dose against
the planned one: how far it moved, how much more blurred it is and how much
of the target ball it no longer covers. Lengths in mm; the target frame is
fixed in the phantom.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from radotester.coverage.detection import (
    CoverageStudy,
    Sweep,
    draw_trial,
    faulty_state,
)
from radotester.coverage.matrix import CoverageMatrix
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
    """Mean effect on the dose over the trials whose delivery could be read.

    Attributes
    ----------
    shift_mm
        Mean length of the end-to-end offset of the delivered dose, mm.
    blur_rise_mm
        Mean blur of the delivered films less the blur of the plan, mm.
    coverage_loss_points
        Coverage of the ball target by the plan less the mean coverage
        delivered, at the plan's isodose level, in percentage points.
    unreadable_count
        Number of trials left out because the delivery could not be read.
    """

    shift_mm: float
    blur_rise_mm: float
    coverage_loss_points: float
    unreadable_count: int


def dose_effect(measures: FloatArray, plan: PlanDose) -> DoseEffect:
    """Return the mean effect of deliveries measured as ``delivered_dose`` does.

    ``measures`` has shape (n_trials, 3); a row of NaN is a delivery that
    could not be read.

    Raises
    ------
    ValueError
        If no delivery could be read.
    """
    readable = measures[~np.isnan(measures).any(axis=1)]
    if not len(readable):
        raise ValueError("no delivery could be read: there is no dose to describe")
    shift_mm, penumbra_mm, coverage = np.mean(readable, axis=0)
    return DoseEffect(
        shift_mm=float(shift_mm),
        blur_rise_mm=float(penumbra_mm - plan.penumbra_mm),
        coverage_loss_points=float(PERCENTAGE_POINTS * (plan.coverage - coverage)),
        unreadable_count=len(measures) - len(readable),
    )


@dataclass(frozen=True)
class SilentFault:
    """One fault at a magnitude that passes every test, and what it does.

    Attributes
    ----------
    key
        Key of the fault.
    magnitude
        The magnitude delivered, in the fault's unit: the largest of its
        grid at which no test detects it.
    never_detected
        Whether no test detects the fault anywhere on its grid, so that
        ``magnitude`` is the end of the range studied and not a limit of
        the suite.
    best_detection
        Largest detection probability of a single test at ``magnitude``:
        the effect is a mean over all trials, those in which a test failed
        included.
    effect
        Mean effect on the dose of the fault at ``magnitude`` on machines
        drawn from the error budget, against the plan.
    """

    key: str
    magnitude: float
    never_detected: bool
    best_detection: float
    effect: DoseEffect


@dataclass(frozen=True)
class SlipThrough:
    """What passes the suite, and the dose it leads to.

    Attributes
    ----------
    trial_count
        Number of trials behind every mean.
    fault_free
        Mean effect, against the plan, of the machines drawn from the error
        budget without any fault: what every fault below adds to.
    faults
        One entry per fault, in the order of the study.
    """

    trial_count: int
    fault_free: DoseEffect
    faults: tuple[SilentFault, ...]


def slip_through(
    study: CoverageStudy, matrix: CoverageMatrix, run: RunSettings
) -> SlipThrough:
    """Return the dose effect of every fault at its largest silent magnitude.

    Parameters
    ----------
    study
        The study ``matrix`` was computed from; the trials are the same.
    matrix
        Coverage of each fault of ``study``, in its order.
    run
        Worker processes and trials per chunk; neither changes a result.

    Raises
    ------
    ValueError
        If ``matrix`` does not hold the faults of ``study``, or no delivery
        of a fault could be read.
    """
    keys = tuple(fault.key for fault in study.faults)
    if keys != tuple(row.key for row in matrix.faults):
        raise ValueError("the matrix does not hold the faults of the study")
    magnitudes = np.array([[row.silent_magnitude] for row in matrix.faults])
    sweep = Sweep(study, magnitudes)
    chunks = map_chunks(_doses_of_chunk, sweep, range(matrix.trial_count), run)
    measures = np.concatenate(chunks)
    plan = plan_dose(study.program.simulator)
    effects = [dose_effect(measures[:, case], plan) for case in range(1 + len(keys))]
    return SlipThrough(
        trial_count=matrix.trial_count,
        fault_free=effects[0],
        faults=tuple(
            SilentFault(
                key=row.key,
                magnitude=row.silent_magnitude,
                never_detected=row.never_detected,
                best_detection=row.silent_detection,
                effect=effect,
            )
            for row, effect in zip(matrix.faults, effects[1:], strict=True)
        ),
    )


def ranked(faults: Sequence[SilentFault]) -> tuple[SilentFault, ...]:
    """Return ``faults`` from the largest loss of target coverage to the smallest.

    Faults of equal loss are ordered by their dose shift in mm, largest
    first, and then keep the order they came in.
    """
    return tuple(
        sorted(
            faults,
            key=lambda fault: (
                fault.effect.coverage_loss_points,
                fault.effect.shift_mm,
            ),
            reverse=True,
        )
    )
