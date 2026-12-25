"""Systematic against random: one error size, applied coherently or per node.

A registration error of one length is given to an otherwise error-free
machine in two ways. Systematic: a constant bias, the same vector for every
beam. Random: noise of zero mean, drawn afresh for every node, whose
root-mean-square length per beam is that same length, which is a standard
deviation of the length over the square root of three on each axis. Both are
compared with the plan, the delivery free of error.

Lengths in mm. The error vectors are in the room frame; film doses and
offsets are in the ``target`` frame, which is fixed in the phantom.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from radotester.dose.e2e import SPACE_DIMENSIONS, E2EResult
from radotester.dose.film import film_points
from radotester.dose.model import DoseModel
from radotester.errors.imaging import LocalizationNoise
from radotester.errors.state import MachineState
from radotester.simulation import (
    FilmDoses,
    Simulator,
    delivered_display_films,
    planned_target_pose,
    simulate_e2e,
)
from radotester.transforms import FloatArray, freeze_fields, frozen_array


@dataclass(frozen=True, eq=False)
class Delivery:
    """One simulated delivery: its films for display and its end-to-end result.

    Attributes
    ----------
    films
        Delivered dose on each display film, shape (rows, cols) each, in the
        unit of the beam weights.
    result
        Offset and blur of the delivery, read on the analysis films, mm.
    """

    films: FilmDoses
    result: E2EResult


@dataclass(frozen=True, eq=False)
class DeliveryComparison:
    """The plan and two deliveries with a registration error of one length.

    Attributes
    ----------
    magnitude_mm
        Length of the systematic bias, and root-mean-square length per beam
        of the random noise.
    bias_mm
        The systematic bias in the room frame, shape (3,).
    dose
        The dose model the deliveries were simulated with: every delivery is
        given on its display films and read at the levels of its metric.
    reference_max
        Largest planned dose in the ball target, in the unit of the weights.
    plan, systematic, random
        The delivery free of error, the one with the constant bias and the
        one with the noise drawn afresh for every node.

    Raises
    ------
    ValueError
        If the bias is not a 3-vector or a film dose does not match its film.
    """

    magnitude_mm: float
    bias_mm: FloatArray
    dose: DoseModel
    reference_max: float
    plan: Delivery
    systematic: Delivery
    random: Delivery

    def __post_init__(self) -> None:
        """Freeze the arrays and check every film dose against its film."""
        freeze_fields(self, {"bias_mm": (SPACE_DIMENSIONS,)})
        films = self.dose.display_films
        for name in ("plan", "systematic", "random"):
            delivery: Delivery = getattr(self, name)
            if len(delivery.films) != len(films):
                raise ValueError(
                    f"{name}: expected {len(films)} films, got {len(delivery.films)}"
                )
            doses = tuple(
                frozen_array(dose, film_points(film).shape[:2], f"{name} {film.name}")
                for film, dose in zip(films, delivery.films, strict=True)
            )
            object.__setattr__(self, name, Delivery(doses, delivery.result))


@dataclass(frozen=True, eq=False)
class ShiftBlurSummary:
    """Centroid shift and blur against the size of a registration error.

    A shift is the length of the end-to-end offset and a blur the blur metric
    of the end-to-end test, both in mm.

    Attributes
    ----------
    magnitudes_mm
        The error lengths, shape (n,).
    trial_count
        Number of random deliveries behind each point of the random case.
    planned_blur_mm
        Blur of the delivery free of error.
    systematic_shift_mm, systematic_blur_mm
        Shift and blur under a constant bias of each length, shape (n,).
    random_shift_mm
        Root mean square, over the trials, of the shift under noise of each
        root-mean-square length per beam, shape (n,).
    random_blur_mm
        Mean over the trials of the blur under that noise, shape (n,).
    """

    magnitudes_mm: FloatArray
    trial_count: int
    planned_blur_mm: float
    systematic_shift_mm: FloatArray
    systematic_blur_mm: FloatArray
    random_shift_mm: FloatArray
    random_blur_mm: FloatArray

    def __post_init__(self) -> None:
        """Freeze every array and check that each curve matches the magnitudes."""
        freeze_fields(self, {"magnitudes_mm": (-1,)})
        curves = (
            "systematic_shift_mm",
            "systematic_blur_mm",
            "random_shift_mm",
            "random_blur_mm",
        )
        freeze_fields(self, dict.fromkeys(curves, self.magnitudes_mm.shape))


def bias_vector_mm(magnitude_mm: float, direction: FloatArray) -> FloatArray:
    """Return the vector of length ``magnitude_mm`` along ``direction``, mm.

    ``direction``, shape (3,), need not be of unit length.

    Raises
    ------
    ValueError
        If ``direction`` has no length.
    """
    length = float(np.linalg.norm(direction))
    if not length > 0.0:
        raise ValueError("direction: a vector of zero length points nowhere")
    bias_mm: FloatArray = magnitude_mm * np.asarray(direction, dtype=float) / length
    return bias_mm


def nominal_state(simulator: Simulator) -> MachineState:
    """Return the error-free state of the machine of ``simulator``."""
    return MachineState.nominal(len(simulator.room.imaging.cameras))


def systematic_state(simulator: Simulator, bias_mm: FloatArray) -> MachineState:
    """Return a perfect machine but for a constant registration bias.

    ``bias_mm``, shape (3,) in the room frame, is added to every estimated
    target position, so every beam is displaced by the same vector.
    """
    nominal = nominal_state(simulator)
    return replace(
        nominal, imaging=replace(nominal.imaging, registration_bias_mm=bias_mm)
    )


def random_state(simulator: Simulator, rms_length_mm: float) -> MachineState:
    """Return a perfect machine but for registration noise on the position.

    The noise has zero mean and is independent from node to node. Its
    root-mean-square length per beam is ``rms_length_mm``: a standard
    deviation of that length over the square root of three on each room axis.
    """
    nominal = nominal_state(simulator)
    per_axis_mm = rms_length_mm / np.sqrt(SPACE_DIMENSIONS)
    return replace(
        nominal, imaging=replace(nominal.imaging, registration_noise_mm=per_axis_mm)
    )


def _deliver(
    simulator: Simulator,
    state: MachineState,
    noise: LocalizationNoise,
    T_room_target: FloatArray,
) -> Delivery:
    """Return the display films and the end-to-end result of one delivery, mm."""
    films = delivered_display_films(simulator, state, noise, T_room_target)
    return Delivery(films, simulate_e2e(simulator, state, noise, T_room_target))


def compare_deliveries(
    simulator: Simulator,
    magnitude_mm: float,
    direction: FloatArray,
    T_room_target: FloatArray,
    rng: np.random.Generator,
) -> DeliveryComparison:
    """Return the plan and the two deliveries with an error of one length.

    Parameters
    ----------
    simulator
        The room, the dose model and the plan.
    magnitude_mm
        Length of the systematic bias and root-mean-square length per beam of
        the random noise, zero or positive.
    direction
        Direction of the systematic bias in the room frame, shape (3,), of
        any length above zero.
    T_room_target
        True pose of the phantom's target frame in the room frame, shape
        (4, 4), mm; ``planned_target_pose()`` for a perfect setup.
    rng
        Source of the noise: one set of draws, as ``simulator.draw_noise``
        states, is used by all three deliveries.

    Returns
    -------
    The three deliveries on the display films of ``simulator``, in the frame
    of the true target, with their end-to-end results. Fully determined by
    the arguments and the state of ``rng``.

    Raises
    ------
    ValueError
        If ``direction`` has no length, or a delivery cannot be simulated or
        read as ``simulate_e2e`` states.
    """
    bias_mm = bias_vector_mm(magnitude_mm, direction)
    noise = simulator.draw_noise(rng)
    states = (
        nominal_state(simulator),
        systematic_state(simulator, bias_mm),
        random_state(simulator, magnitude_mm),
    )
    plan, systematic, random = (
        _deliver(simulator, state, noise, T_room_target) for state in states
    )
    return DeliveryComparison(
        magnitude_mm=magnitude_mm,
        bias_mm=bias_mm,
        dose=simulator.dose,
        reference_max=simulator.planned_max,
        plan=plan,
        systematic=systematic,
        random=random,
    )


def _results(
    simulator: Simulator, states: Sequence[MachineState], noise: LocalizationNoise
) -> list[E2EResult]:
    """Return the end-to-end result of each state with the phantom as planned."""
    return [
        simulate_e2e(simulator, state, noise, planned_target_pose()) for state in states
    ]


def shift_blur_summary(
    simulator: Simulator,
    magnitudes_mm: FloatArray,
    direction: FloatArray,
    trial_count: int,
    rng: np.random.Generator,
) -> ShiftBlurSummary:
    """Return the centroid shift and the blur against the size of the error.

    The phantom is at its planned pose. For each length the systematic case
    is one delivery with a bias of that length along ``direction``; the random
    case is ``trial_count`` deliveries with noise of that root-mean-square
    length per beam.

    Parameters
    ----------
    simulator
        The room, the dose model and the plan.
    magnitudes_mm
        The error lengths, shape (n,), each zero or positive.
    direction
        Direction of the systematic bias in the room frame, shape (3,), of
        any length above zero.
    trial_count
        Number of random deliveries behind each point, at least one.
    rng
        Source of the noise: ``trial_count`` sets of draws, each as
        ``simulator.draw_noise`` states, are drawn first, and every length
        scales those same draws.

    Returns
    -------
    Shift and blur of both cases at each length, in mm. Fully determined by
    the arguments and the state of ``rng``.

    Raises
    ------
    ValueError
        If ``direction`` has no length, ``trial_count`` is below one, or a
        delivery cannot be read as ``simulate_e2e`` states.
    """
    if trial_count < 1:
        raise ValueError(
            f"trial_count: at least one trial is needed, got {trial_count}"
        )
    trials = [simulator.draw_noise(rng) for _ in range(trial_count)]
    biased = [
        systematic_state(simulator, bias_vector_mm(magnitude_mm, direction))
        for magnitude_mm in magnitudes_mm
    ]
    noisy = [random_state(simulator, magnitude_mm) for magnitude_mm in magnitudes_mm]
    (planned,) = _results(simulator, [nominal_state(simulator)], trials[0])
    systematic = _results(simulator, biased, trials[0])
    random = [_results(simulator, noisy, noise) for noise in trials]
    shifts_mm = np.array([[result.total_mm for result in trial] for trial in random])
    blurs_mm = np.array([[result.penumbra_mm for result in trial] for trial in random])
    return ShiftBlurSummary(
        magnitudes_mm=magnitudes_mm,
        trial_count=trial_count,
        planned_blur_mm=planned.penumbra_mm,
        systematic_shift_mm=np.array([result.total_mm for result in systematic]),
        systematic_blur_mm=np.array([result.penumbra_mm for result in systematic]),
        random_shift_mm=np.sqrt(np.mean(shifts_mm**2, axis=0)),
        random_blur_mm=np.mean(blurs_mm, axis=0),
    )
