"""Systematic against random: one error length, coherent or independent per node.

Lengths in mm. Every comparison states its absolute tolerance and switches
the relative one off, unless it says otherwise.
"""

from dataclasses import replace

import numpy as np
import pytest

from radotester.dose.film import isodose_centroid_mm
from radotester.errors.imaging import ImagingError
from radotester.errors.kinematic import KinematicError
from radotester.errors.state import MachineState
from radotester.montecarlo.systematic_random import (
    Delivery,
    DeliveryComparison,
    ShiftBlurSummary,
    bias_vector_mm,
    compare_deliveries,
    nominal_state,
    random_state,
    shift_blur_summary,
    systematic_state,
)
from radotester.simulation import (
    Simulator,
    delivered_display_films,
    planned_target_pose,
    simulate_e2e,
)
from radotester.transforms import FloatArray, make_transform, rotation_from_vector

SEED = 20245

# The error length of the comparison, as in the shipped figure, and the room
# direction of its bias: x, the first axis of the axial film.
MAGNITUDE_MM = 2.0
DIRECTION = np.array([1.0, 0.0, 0.0])

# A phantom set up 3 to 5 mm and some 2 to 3 degrees per axis off its plan.
TARGET_SHIFT_MM = np.array([3.0, -4.0, 5.0])
TARGET_TURN_RAD = np.deg2rad([2.0, -3.0, 2.5])

# The tolerance of tests/test_simulation.py for a rigid shift of the beams
# read back from the films with 1 mm pixels: the changed attenuation carries
# the dose up to 1.0 % farther than the beams, 0.020 mm for a shift of 2 mm,
# and the centroid on 1 mm pixels is good to 0.003 mm.
SHIFT_TOL_MM = 0.025

# A rigid shift along x changes the blur by 0.6 % at most over the lengths
# tried here (2.7725 mm planned, 2.7770 mm at 1 mm, 2.7889 mm at 2 mm),
# because the sagittal film, fixed in the phantom, then cuts the dose off its
# centre: within 2 %.
BLUR_UNCHANGED = 0.02

# Random error of 2 mm per beam widens the planned edge of 2.77 mm by 0.27 to
# 0.37 mm over the fourteen seeds from SEED on; of 1 mm, by 0.06 to 0.10 mm.
BLUR_RISE_MM = 0.2

# How far the centroid may move under random error. Each of the n beams is
# shifted by a vector of root-mean-square length m. The centroid follows the
# point closest to the shifted beam axes, and each beam constrains only the
# two axes across it, so the centroid moves by about 1.27 m / sqrt(n) and
# not by the mean of the shifts, m / sqrt(n): 0.21 mm for m = 2 mm and the
# 140 beams of the plan. The bound is 3 m / sqrt(n) = 0.51 mm, 2.4 times
# that, which the length of such a vector exceeds eight times in ten
# thousand.
CENTROID_BOUND_FACTOR = 3.0

# Agreement of two computations of the same dose, of the order of 90, and of
# two readings of it in mm.
DOSE_TOL = 1e-9
READING_TOL_MM = 1e-9

# The films are shown at 0.25 mm pixels: 2 mm are eight of them.
DISPLAY_PIXELS_PER_MM = 4

# A shifted delivery is the plan moved over the film, but for the phantom,
# which stays: the attenuation changes the dose by 0.2 % of its maximum.
SHIFTED_DOSE_TOL = 0.005


def displaced_target() -> FloatArray:
    """Return the pose in the room of the displaced and rotated phantom."""
    return make_transform(rotation_from_vector(TARGET_TURN_RAD), TARGET_SHIFT_MM)


def compared(
    simulator: Simulator, magnitude_mm: float, seed: int
) -> DeliveryComparison:
    return compare_deliveries(
        simulator,
        magnitude_mm,
        DIRECTION,
        planned_target_pose(),
        np.random.default_rng(seed),
    )


def centroid_bound_mm(simulator: Simulator, magnitude_mm: float) -> float:
    beam_count = len(simulator.room.nodes)
    return CENTROID_BOUND_FACTOR * magnitude_mm / float(np.sqrt(beam_count))


@pytest.fixture(scope="module")
def comparison(simulator: Simulator) -> DeliveryComparison:
    return compared(simulator, MAGNITUDE_MM, SEED)


@pytest.fixture(scope="module")
def summary(simulator: Simulator) -> ShiftBlurSummary:
    return shift_blur_summary(
        simulator,
        np.array([0.0, 1.0, 2.0]),
        DIRECTION,
        3,
        np.random.default_rng(SEED),
    )


# --- the two errors ------------------------------------------------------


@pytest.mark.parametrize("scale", [1.0, 0.01, 250.0])
def test_bias_has_the_stated_length_along_a_direction_of_any_length(
    scale: float,
) -> None:
    direction = scale * np.array([1.0, -2.0, 2.0])

    bias_mm = bias_vector_mm(1.5, direction)

    np.testing.assert_allclose(bias_mm, [0.5, -1.0, 1.0], rtol=0.0, atol=1e-12)


def test_direction_without_length_is_refused() -> None:
    with pytest.raises(ValueError, match="direction"):
        bias_vector_mm(1.0, np.zeros(3))


def test_systematic_state_is_a_constant_bias_and_nothing_else(
    simulator: Simulator,
) -> None:
    bias_mm = np.array([0.3, -0.4, 1.2])

    state = systematic_state(simulator, bias_mm)

    np.testing.assert_array_equal(state.imaging.registration_bias_mm, bias_mm)
    assert state.imaging.registration_noise_mm == 0.0
    assert_perfect_but_for_registration(state)


def test_random_state_is_noise_of_the_stated_rms_length_and_nothing_else(
    simulator: Simulator,
) -> None:
    state = random_state(simulator, MAGNITUDE_MM)

    # The simulator multiplies unit normal draws by the standard deviation
    # per axis. Over 30 000 beams the root-mean-square length of the scaled
    # draws is known to 0.3 %, and their mean to 0.012 mm per axis.
    draws = np.random.default_rng(SEED).standard_normal((30_000, 3))
    shifts_mm = state.imaging.registration_noise_mm * draws
    rms_length_mm = float(np.sqrt(np.mean(np.sum(shifts_mm**2, axis=1))))
    assert rms_length_mm == pytest.approx(MAGNITUDE_MM, rel=0.01)
    assert np.max(np.abs(shifts_mm.mean(axis=0))) < 0.03
    np.testing.assert_array_equal(state.imaging.registration_bias_mm, np.zeros(3))
    assert_perfect_but_for_registration(state)


def assert_perfect_but_for_registration(state: MachineState) -> None:
    """Check that only the registration bias and position noise may be non-zero."""
    perfect = ImagingError.none(len(state.imaging.camera_translation_mm))
    for name in (
        "camera_translation_mm",
        "camera_rotation_rad",
        "pixel_noise_px",
        "registration_noise_rad",
    ):
        np.testing.assert_array_equal(
            getattr(state.imaging, name), getattr(perfect, name)
        )
    assert state.arm_at_calibration is not None
    for arm in (state.arm, state.arm_at_calibration):
        for name, value in vars(KinematicError.none()).items():
            np.testing.assert_array_equal(getattr(arm, name), value)


# --- the comparison ------------------------------------------------------


def test_zero_magnitude_gives_three_identical_deliveries(simulator: Simulator) -> None:
    zero = compared(simulator, 0.0, SEED)

    for delivery in (zero.systematic, zero.random):
        for film, planned in zip(delivery.films, zero.plan.films, strict=True):
            np.testing.assert_allclose(film, planned, rtol=0.0, atol=DOSE_TOL)
        assert delivery.result.total_mm < READING_TOL_MM
        assert delivery.result.penumbra_mm == pytest.approx(
            zero.plan.result.penumbra_mm, rel=0.0, abs=READING_TOL_MM
        )
    np.testing.assert_array_equal(zero.bias_mm, np.zeros(3))


def test_plan_is_the_error_free_delivery_on_the_display_films(
    simulator: Simulator, comparison: DeliveryComparison
) -> None:
    films = simulator.dose.display_films

    assert comparison.dose is simulator.dose
    assert comparison.reference_max == simulator.planned_max
    assert comparison.magnitude_mm == MAGNITUDE_MM
    assert comparison.plan.result.total_mm < READING_TOL_MM
    assert comparison.plan.result.penumbra_mm == pytest.approx(2.7725, abs=1e-3)
    assert [film.pixel_mm for film in films] == [0.25, 0.25]
    for delivery in (comparison.plan, comparison.systematic, comparison.random):
        assert [dose.shape for dose in delivery.films] == [(321, 321), (321, 321)]
        assert not any(dose.flags.writeable for dose in delivery.films)
    # The analysis films of the simulator are every fourth display pixel.
    for shown, planned in zip(
        comparison.plan.films, simulator.planned_films, strict=True
    ):
        np.testing.assert_allclose(
            shown[::DISPLAY_PIXELS_PER_MM, ::DISPLAY_PIXELS_PER_MM],
            planned,
            rtol=0.0,
            atol=DOSE_TOL,
        )


def test_systematic_error_shifts_the_dose_by_the_bias_and_leaves_its_edge(
    comparison: DeliveryComparison,
) -> None:
    plan, systematic = comparison.plan.result, comparison.systematic.result

    # At the planned pose the target frame is the room frame.
    np.testing.assert_array_equal(comparison.bias_mm, [MAGNITUDE_MM, 0.0, 0.0])
    np.testing.assert_allclose(
        systematic.offset_mm, comparison.bias_mm, rtol=0.0, atol=SHIFT_TOL_MM
    )
    assert systematic.penumbra_mm == pytest.approx(plan.penumbra_mm, rel=BLUR_UNCHANGED)


def test_systematic_film_is_the_planned_film_moved_by_the_bias(
    comparison: DeliveryComparison,
) -> None:
    # The first film is the axial one, whose columns run along target x: a
    # bias of 2 mm along x moves the dose by eight display pixels.
    moved_px = round(MAGNITUDE_MM * DISPLAY_PIXELS_PER_MM)
    planned, shifted = comparison.plan.films[0], comparison.systematic.films[0]
    tolerance = SHIFTED_DOSE_TOL * comparison.reference_max

    assert comparison.dose.display_films[0].name == "axial"
    np.testing.assert_allclose(
        shifted[:, moved_px:], planned[:, :-moved_px], rtol=0.0, atol=tolerance
    )
    assert np.max(np.abs(shifted - planned)) > 20.0 * tolerance


def test_systematic_bias_is_seen_in_the_frame_of_a_rotated_phantom(
    simulator: Simulator,
) -> None:
    # The bias is a room vector d; the films turn with the phantom, so they
    # see R^T d. For 2 mm along room z and a phantom turned by 2 to 3 degrees
    # per axis the two differ by 0.11 mm, four times the tolerance.
    T_room_target = displaced_target()
    rotated = compare_deliveries(
        simulator,
        MAGNITUDE_MM,
        np.array([0.0, 0.0, 1.0]),
        T_room_target,
        np.random.default_rng(SEED),
    )

    in_target_mm = T_room_target[:3, :3].T @ rotated.bias_mm

    offset_mm = rotated.systematic.result.offset_mm
    np.testing.assert_array_equal(rotated.bias_mm, [0.0, 0.0, MAGNITUDE_MM])
    assert np.max(np.abs(in_target_mm - rotated.bias_mm)) > 4.0 * SHIFT_TOL_MM
    np.testing.assert_allclose(offset_mm, in_target_mm, rtol=0.0, atol=SHIFT_TOL_MM)
    assert np.max(np.abs(offset_mm - rotated.bias_mm)) > 4.0 * SHIFT_TOL_MM
    assert rotated.plan.result.total_mm < READING_TOL_MM
    assert rotated.random.result.total_mm < centroid_bound_mm(simulator, MAGNITUDE_MM)


def test_random_error_blurs_the_dose_and_hardly_shifts_it(
    simulator: Simulator, comparison: DeliveryComparison
) -> None:
    plan, random = comparison.plan.result, comparison.random.result
    bound_mm = centroid_bound_mm(simulator, MAGNITUDE_MM)

    assert len(simulator.room.nodes) == 140
    assert bound_mm == pytest.approx(0.507, abs=1e-3)
    assert random.total_mm < bound_mm
    assert random.total_mm < comparison.systematic.result.total_mm / 4.0
    assert random.penumbra_mm > plan.penumbra_mm + BLUR_RISE_MM
    assert random.penumbra_mm > comparison.systematic.result.penumbra_mm + BLUR_RISE_MM


def test_random_film_keeps_its_centre_and_differs_from_the_plan(
    simulator: Simulator, comparison: DeliveryComparison
) -> None:
    level = simulator.dose.metric.isodose_level
    bound_mm = centroid_bound_mm(simulator, MAGNITUDE_MM)

    for film, planned, delivered in zip(
        simulator.dose.display_films,
        comparison.plan.films,
        comparison.random.films,
        strict=True,
    ):
        moved_mm = isodose_centroid_mm(film, delivered, level) - isodose_centroid_mm(
            film, planned, level
        )
        assert np.linalg.norm(moved_mm) < bound_mm
        assert np.max(np.abs(delivered - planned)) > 0.01 * comparison.reference_max


def test_deliveries_are_those_of_the_simulator_with_the_same_noise(
    simulator: Simulator, comparison: DeliveryComparison
) -> None:
    # The reference: the simulator driven by hand, with the noise drawn from
    # a generator of the same seed and states written out field by field.
    noise = simulator.draw_noise(np.random.default_rng(SEED))
    nominal = MachineState.nominal(len(simulator.room.imaging.cameras))
    noisy = replace(
        nominal,
        imaging=replace(
            nominal.imaging, registration_noise_mm=MAGNITUDE_MM / np.sqrt(3.0)
        ),
    )

    films = delivered_display_films(simulator, noisy, noise, planned_target_pose())
    result = simulate_e2e(simulator, noisy, noise, planned_target_pose())

    for film, expected in zip(comparison.random.films, films, strict=True):
        np.testing.assert_allclose(film, expected, rtol=0.0, atol=DOSE_TOL)
    np.testing.assert_allclose(
        comparison.random.result.offset_mm,
        result.offset_mm,
        rtol=0.0,
        atol=READING_TOL_MM,
    )


def test_comparison_is_fixed_by_the_seed(
    simulator: Simulator, comparison: DeliveryComparison
) -> None:
    # That another seed changes the random case alone is tested on the
    # summary below, which costs no display films.
    again = compared(simulator, MAGNITUDE_MM, SEED)

    for name in ("plan", "systematic", "random"):
        first: Delivery = getattr(comparison, name)
        second: Delivery = getattr(again, name)
        for film, repeated in zip(first.films, second.films, strict=True):
            np.testing.assert_array_equal(film, repeated)
        np.testing.assert_array_equal(first.result.offset_mm, second.result.offset_mm)
        assert first.result.penumbra_mm == second.result.penumbra_mm


def test_comparison_refuses_a_bias_that_is_no_vector_in_space(
    comparison: DeliveryComparison,
) -> None:
    with pytest.raises(ValueError, match="bias_mm"):
        replace(comparison, bias_mm=np.zeros(2))


def test_comparison_refuses_films_that_do_not_match_the_dose_model(
    comparison: DeliveryComparison,
) -> None:
    result = comparison.plan.result
    one_film = Delivery(comparison.plan.films[:1], result)
    coarse = Delivery(tuple(film[::2, ::2] for film in comparison.plan.films), result)

    with pytest.raises(ValueError, match="systematic: expected 2 films, got 1"):
        replace(comparison, systematic=one_film)
    with pytest.raises(ValueError, match="random axial"):
        replace(comparison, random=coarse)


# --- the summary over magnitudes -----------------------------------------


def test_summary_at_zero_is_the_plan(summary: ShiftBlurSummary) -> None:
    assert summary.planned_blur_mm == pytest.approx(2.7725, abs=1e-3)
    for shift_mm in (summary.systematic_shift_mm, summary.random_shift_mm):
        assert shift_mm[0] < READING_TOL_MM
    for blur_mm in (summary.systematic_blur_mm, summary.random_blur_mm):
        assert blur_mm[0] == pytest.approx(
            summary.planned_blur_mm, rel=0.0, abs=READING_TOL_MM
        )


def test_systematic_shift_grows_as_the_error_and_its_blur_stays(
    summary: ShiftBlurSummary,
) -> None:
    np.testing.assert_allclose(
        summary.systematic_shift_mm,
        summary.magnitudes_mm,
        rtol=0.0,
        atol=SHIFT_TOL_MM,
    )
    assert np.all(np.diff(summary.systematic_shift_mm) > 0.9)
    np.testing.assert_allclose(
        summary.systematic_blur_mm, summary.planned_blur_mm, rtol=BLUR_UNCHANGED
    )


def test_random_blur_grows_with_the_error_and_its_shift_stays_small(
    simulator: Simulator, summary: ShiftBlurSummary
) -> None:
    bounds_mm = [
        centroid_bound_mm(simulator, magnitude_mm)
        for magnitude_mm in summary.magnitudes_mm
    ]

    # 1 mm of random error widens the edge by 0.06 to 0.10 mm, 2 mm by 0.27 to
    # 0.37 mm: the blur grows faster than the error.
    rise_mm = summary.random_blur_mm - summary.planned_blur_mm
    assert rise_mm[1] > 0.05
    assert rise_mm[2] > BLUR_RISE_MM
    assert rise_mm[2] > 2.0 * rise_mm[1]
    assert np.all(np.diff(summary.random_shift_mm) > 0.0)
    assert np.all(summary.random_shift_mm[1:] < bounds_mm[1:])
    assert np.all(summary.random_shift_mm[1:] < summary.systematic_shift_mm[1:] / 4.0)
    assert np.all(
        summary.random_blur_mm[1:] > summary.systematic_blur_mm[1:] + rise_mm[1:] / 2.0
    )


def test_random_case_of_the_summary_is_the_trials_of_the_simulator(
    simulator: Simulator, summary: ShiftBlurSummary
) -> None:
    # The reference: the three trials drawn by hand from a generator of the
    # same seed, each delivered with noise of 2 mm root-mean-square length.
    rng = np.random.default_rng(SEED)
    trials = [simulator.draw_noise(rng) for _ in range(3)]
    nominal = MachineState.nominal(len(simulator.room.imaging.cameras))
    noisy = replace(
        nominal,
        imaging=replace(nominal.imaging, registration_noise_mm=2.0 / np.sqrt(3.0)),
    )

    results = [
        simulate_e2e(simulator, noisy, noise, planned_target_pose()) for noise in trials
    ]

    shifts_mm = np.array([result.total_mm for result in results])
    blurs_mm = [result.penumbra_mm for result in results]
    assert summary.trial_count == 3
    assert summary.magnitudes_mm[2] == 2.0
    assert summary.random_shift_mm[2] == pytest.approx(
        np.sqrt(np.mean(shifts_mm**2)), rel=0.0, abs=READING_TOL_MM
    )
    assert summary.random_blur_mm[2] == pytest.approx(
        np.mean(blurs_mm), rel=0.0, abs=READING_TOL_MM
    )
    # The trials differ, so the mean is not one trial repeated.
    assert np.ptp(shifts_mm) > 0.01


def test_summary_is_fixed_by_the_seed(
    simulator: Simulator, summary: ShiftBlurSummary
) -> None:
    magnitudes_mm = np.array([0.0, 1.0, 2.0])

    again = shift_blur_summary(
        simulator, magnitudes_mm, DIRECTION, 3, np.random.default_rng(SEED)
    )
    other = shift_blur_summary(
        simulator, magnitudes_mm, DIRECTION, 3, np.random.default_rng(SEED + 1)
    )

    for name in (
        "systematic_shift_mm",
        "systematic_blur_mm",
        "random_shift_mm",
        "random_blur_mm",
    ):
        np.testing.assert_array_equal(getattr(again, name), getattr(summary, name))
        assert not getattr(summary, name).flags.writeable
    np.testing.assert_array_equal(
        other.systematic_shift_mm, summary.systematic_shift_mm
    )
    assert np.all(other.random_shift_mm[1:] != summary.random_shift_mm[1:])


@pytest.mark.parametrize("trial_count", [0, -2])
def test_summary_needs_at_least_one_trial(
    simulator: Simulator, trial_count: int
) -> None:
    with pytest.raises(ValueError, match="trial_count"):
        shift_blur_summary(
            simulator,
            np.array([0.0, 1.0]),
            DIRECTION,
            trial_count,
            np.random.default_rng(SEED),
        )


def test_nominal_state_is_the_error_free_machine(simulator: Simulator) -> None:
    state = nominal_state(simulator)

    np.testing.assert_array_equal(state.imaging.registration_bias_mm, np.zeros(3))
    assert state.imaging.registration_noise_mm == 0.0
    assert_perfect_but_for_registration(state)
