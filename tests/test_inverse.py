"""Inverse kinematics: round trips, joint limits, free roll and failure reporting.

Lengths in mm, angles in rad. Every comparison states its absolute tolerance
and switches the relative one off, because the solver tolerances lie far below
the default relative tolerance of numpy's comparisons.
"""

from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from radotester.kinematics.forward import forward_kinematics
from radotester.kinematics.inverse import (
    ROLL_FREE_COMPONENTS,
    IKResult,
    inverse_kinematics,
    pose_residual,
)
from radotester.kinematics.model import JOINT_COUNT, IKSettings, RobotModel
from radotester.transforms import (
    FloatArray,
    make_transform,
    rotation_from_vector,
    rotation_x,
    rotation_z,
)

# Joint vectors are drawn as fractions of the way from the lower to the upper
# limit, kept off the limits themselves so a nearby seed stays feasible.
joint_fractions = st.lists(
    st.floats(0.1, 0.9), min_size=JOINT_COUNT, max_size=JOINT_COUNT
).map(np.array)
seed_shifts_rad = st.lists(
    st.floats(-0.05, 0.05), min_size=JOINT_COUNT, max_size=JOINT_COUNT
).map(np.array)

# Fraction of every joint range used for the fixed posture of the deterministic
# tests: inside all limits and away from the straight-wrist singularity.
MID_RANGE = 0.4

# Round-off allowed between two float64 routes to the same quantity. Positions
# of a few metres carry about 1e-12 mm (largest seen in these tests: 5e-13 mm);
# angles and rotation-matrix entries of order one carry about 1e-15 (largest
# seen: 2e-14 rad). Both limits are a thousand times finer than the solver
# tolerances they are used next to.
ROUND_OFF_MM = 1e-9
ROUND_OFF_RAD = 1e-12

# Share of the configured evaluation cap granted to a solve that starts within
# 0.05 rad of a solution. A solver that takes full Gauss-Newton steps converges
# quadratically from there: the most evaluations seen over 800 such free-roll
# solves was 11, against a quarter of the shipped cap of 200, which is 50. The
# earlier free-roll solver, which had fewer residuals than joints and crept
# along the trust-region boundary, converged within that budget in only 37 to
# 58 per cent of the same cases (68 to 80 per cent with the whole cap), so a
# return to it cannot get through the draws of the test below.
CLOSE_SEED_BUDGET_DIVISOR = 4

# Largest tilt component drawn for the free-roll residual: two components of
# this size stay below a half turn, where the tilt vector is unique.
MAX_TILT_RAD = 2.0


def joints_at(arm: RobotModel, fraction: FloatArray | float) -> FloatArray:
    """Return joint angles in rad at a fraction of the way through each range."""
    return arm.joint_lower_rad + fraction * (arm.joint_upper_rad - arm.joint_lower_rad)


def wrist_flipped(joints_rad: FloatArray) -> FloatArray:
    """Return the other wrist posture, in rad, that reaches the same tool pose.

    Joints 4, 5 and 6 of the shipped arm meet in one point, so turning joints
    4 and 6 by half a turn and negating joint 5 leaves the flange where it was.
    """
    flipped = joints_rad.copy()
    flipped[3] += np.pi
    flipped[4] = -joints_rad[4]
    flipped[5] += np.pi
    return flipped


def within_limits(arm: RobotModel, joints_rad: FloatArray) -> bool:
    """Return whether every joint angle lies within its limits."""
    return bool(
        np.all(joints_rad >= arm.joint_lower_rad)
        and np.all(joints_rad <= arm.joint_upper_rad)
    )


# --- Round trips ------------------------------------------------------------------


@settings(max_examples=40)
@given(fraction=joint_fractions, shift_rad=seed_shifts_rad)
def test_round_trip_recovers_the_pose(
    arm: RobotModel, ik: IKSettings, fraction: FloatArray, shift_rad: FloatArray
) -> None:
    joints_rad = joints_at(arm, fraction)
    T_room_tool = forward_kinematics(arm, joints_rad)

    result = inverse_kinematics(arm, T_room_tool, joints_rad + shift_rad, ik)

    assert result.converged
    reached = forward_kinematics(arm, result.joints_rad)
    assert np.linalg.norm(reached[:3, 3] - T_room_tool[:3, 3]) <= (
        ik.position_tolerance_mm
    )
    # No entry of a rotation matrix moves by more than the angle turned.
    np.testing.assert_allclose(
        reached[:3, :3],
        T_room_tool[:3, :3],
        rtol=0.0,
        atol=ik.rotation_tolerance_rad,
    )
    assert within_limits(arm, result.joints_rad)


def test_exact_seed_returns_the_same_joints(arm: RobotModel, ik: IKSettings) -> None:
    joints_rad = joints_at(arm, MID_RANGE)

    result = inverse_kinematics(
        arm, forward_kinematics(arm, joints_rad), joints_rad, ik
    )

    assert result.converged
    np.testing.assert_allclose(
        result.joints_rad, joints_rad, rtol=0.0, atol=ROUND_OFF_RAD
    )


@settings(max_examples=40)
@given(
    fraction=joint_fractions,
    shift_rad=seed_shifts_rad,
    roll_rad=st.floats(-3.0, 3.0),
)
def test_free_roll_ignores_rotation_about_the_beam(
    arm: RobotModel,
    ik: IKSettings,
    fraction: FloatArray,
    shift_rad: FloatArray,
    roll_rad: float,
) -> None:
    joints_rad = joints_at(arm, fraction)
    T_room_tool = forward_kinematics(arm, joints_rad)
    T_tool_rolled = make_transform(rotation_z(roll_rad), np.zeros(3))

    # Seeded away from the solution: a solve that starts on it has nothing to do
    # and would pass whether or not the solver can converge.
    result = inverse_kinematics(
        arm, T_room_tool @ T_tool_rolled, joints_rad + shift_rad, ik, free_roll=True
    )

    assert result.converged
    reached = forward_kinematics(arm, result.joints_rad)
    assert np.linalg.norm(reached[:3, 3] - T_room_tool[:3, 3]) <= (
        ik.position_tolerance_mm
    )
    # The beam axis is a unit vector, so no component moves by more than the
    # angle between the reached and the requested axis.
    np.testing.assert_allclose(
        reached[:3, 2], T_room_tool[:3, 2], rtol=0.0, atol=ik.rotation_tolerance_rad
    )
    assert within_limits(arm, result.joints_rad)


@settings(max_examples=60)
@given(fraction=joint_fractions, shift_rad=seed_shifts_rad)
def test_free_roll_converges_quickly_next_to_a_solution(
    arm: RobotModel, ik: IKSettings, fraction: FloatArray, shift_rad: FloatArray
) -> None:
    # Regression: see CLOSE_SEED_BUDGET_DIVISOR for the measurements behind it.
    joints_rad = joints_at(arm, fraction)
    T_room_tool = forward_kinematics(arm, joints_rad)
    budget = ik.max_evaluations // CLOSE_SEED_BUDGET_DIVISOR

    result = inverse_kinematics(
        arm,
        T_room_tool,
        joints_rad + shift_rad,
        replace(ik, max_evaluations=budget),
        free_roll=True,
    )

    assert result.converged


# --- Reported errors and the convergence flag -------------------------------------


@pytest.mark.parametrize(
    ("tolerance_factors", "converged"),
    [
        ((0.0, 0.0), True),
        ((0.5, 0.5), True),
        ((2.0, 0.5), False),
        ((0.5, 2.0), False),
        ((2.0, 2.0), False),
    ],
)
@pytest.mark.parametrize("free_roll", [False, True])
def test_converged_needs_both_errors_within_their_tolerance(
    arm: RobotModel,
    ik: IKSettings,
    free_roll: bool,
    tolerance_factors: tuple[float, float],
    converged: bool,
) -> None:
    # A single evaluation leaves the solver on its seed, so the pose it reports
    # on is known: off the target by the given multiples of the position and
    # the rotation tolerance. The tilt is about tool x, which both residual
    # modes see.
    joints_rad = joints_at(arm, MID_RANGE)
    offset_mm = tolerance_factors[0] * ik.position_tolerance_mm
    angle_rad = tolerance_factors[1] * ik.rotation_tolerance_rad
    T_tool_target = make_transform(rotation_x(angle_rad), np.array([offset_mm, 0, 0]))

    result = inverse_kinematics(
        arm,
        forward_kinematics(arm, joints_rad) @ T_tool_target,
        joints_rad,
        replace(ik, max_evaluations=1),
        free_roll=free_roll,
    )

    assert np.array_equal(result.joints_rad, joints_rad)
    assert result.position_error_mm == pytest.approx(offset_mm, abs=ROUND_OFF_MM)
    assert result.rotation_error_rad == pytest.approx(angle_rad, abs=ROUND_OFF_RAD)
    assert result.converged is converged


def test_error_equal_to_the_tolerance_counts_as_converged(
    arm: RobotModel, ik: IKSettings
) -> None:
    # Left on a seed that already holds the pose, the solver reports a position
    # error of exactly zero. A tolerance of zero must accept it: a tolerance is
    # the largest error allowed, not a bound to stay under.
    joints_rad = joints_at(arm, MID_RANGE)
    exacting = replace(ik, position_tolerance_mm=0.0, max_evaluations=1)

    result = inverse_kinematics(
        arm, forward_kinematics(arm, joints_rad), joints_rad, exacting
    )

    assert result.position_error_mm == 0.0
    assert result.converged


def test_reported_errors_are_the_distance_and_the_angle_left(
    arm: RobotModel, ik: IKSettings
) -> None:
    # The position is off by a 3-4-12 box diagonal, 13 mm, and the orientation
    # by one radian about the beam; one evaluation leaves the solver on its seed.
    joints_rad = joints_at(arm, MID_RANGE)
    T_tool_target = make_transform(rotation_z(1.0), np.array([3.0, -4.0, 12.0]))

    result = inverse_kinematics(
        arm,
        forward_kinematics(arm, joints_rad) @ T_tool_target,
        joints_rad,
        replace(ik, max_evaluations=1),
    )

    assert result.position_error_mm == pytest.approx(13.0, abs=ROUND_OFF_MM)
    assert result.rotation_error_rad == pytest.approx(1.0, abs=ROUND_OFF_RAD)
    assert not result.converged


def test_exact_position_with_a_wrong_orientation_is_not_converged(
    arm: RobotModel, ik: IKSettings
) -> None:
    joints_rad = joints_at(arm, MID_RANGE)
    T_tool_turned = make_transform(rotation_z(1.0), np.zeros(3))

    result = inverse_kinematics(
        arm,
        forward_kinematics(arm, joints_rad) @ T_tool_turned,
        joints_rad,
        replace(ik, max_evaluations=1),
    )

    assert result.position_error_mm == pytest.approx(0.0, abs=ROUND_OFF_MM)
    assert result.rotation_error_rad == pytest.approx(1.0, abs=ROUND_OFF_RAD)
    assert not result.converged


def test_free_roll_error_is_the_angle_between_the_beam_axes(
    arm: RobotModel, ik: IKSettings
) -> None:
    # The target is tilted by 0.3 rad about tool x and then rolled about its
    # own beam; only the tilt separates the two beam axes.
    joints_rad = joints_at(arm, MID_RANGE)
    T_tool_target = make_transform(rotation_x(0.3) @ rotation_z(1.0), np.zeros(3))

    result = inverse_kinematics(
        arm,
        forward_kinematics(arm, joints_rad) @ T_tool_target,
        joints_rad,
        replace(ik, max_evaluations=1),
        free_roll=True,
    )

    assert result.rotation_error_rad == pytest.approx(0.3, abs=ROUND_OFF_RAD)
    assert not result.converged


# --- Limits and seeds -------------------------------------------------------------


def test_out_of_reach_pose_is_reported_not_converged_from_every_seed(
    arm: RobotModel, ik: IKSettings
) -> None:
    far_away = make_transform(np.eye(3), np.array([0.0, 0.0, 10_000.0]))

    for seed_rad in ik.seeds_rad:
        result = inverse_kinematics(arm, far_away, seed_rad, ik)

        assert not result.converged
        assert result.position_error_mm > ik.position_tolerance_mm
        assert within_limits(arm, result.joints_rad)


def test_solve_allowed_one_evaluation_stays_on_its_seed(
    arm: RobotModel, ik: IKSettings
) -> None:
    # Seeded on a posture that reaches the pose it converges at once; seeded
    # anywhere else it has no evaluation left to move with, and fails.
    joints_rad = joints_at(arm, 0.6)
    T_room_tool = forward_kinematics(arm, joints_rad)
    starved = replace(ik, max_evaluations=1)

    exact = inverse_kinematics(arm, T_room_tool, joints_rad, starved)
    elsewhere = inverse_kinematics(arm, T_room_tool, ik.seeds_rad[0], starved)

    assert exact.converged
    assert np.array_equal(exact.joints_rad, joints_rad)
    assert not elsewhere.converged


@pytest.mark.parametrize("flipped", [False, True])
def test_solve_seeded_on_either_wrist_posture_returns_that_posture(
    arm: RobotModel, ik: IKSettings, flipped: bool
) -> None:
    # Two postures reach the same pose; a seed that sits exactly on one of
    # them decides which one comes back.
    joints_rad = joints_at(arm, MID_RANGE)
    T_room_tool = forward_kinematics(arm, joints_rad)
    seed_rad = wrist_flipped(joints_rad) if flipped else joints_rad
    assert within_limits(arm, seed_rad)
    np.testing.assert_allclose(
        forward_kinematics(arm, seed_rad)[:3],
        T_room_tool[:3],
        rtol=0.0,
        atol=ROUND_OFF_MM,
    )

    result = inverse_kinematics(arm, T_room_tool, seed_rad, ik)

    assert result.converged
    np.testing.assert_allclose(
        result.joints_rad, seed_rad, rtol=0.0, atol=ROUND_OFF_RAD
    )


@pytest.mark.parametrize("overshoot_rad", [0.2, -0.2])
def test_seed_outside_the_limits_is_clipped_to_them(
    arm: RobotModel, ik: IKSettings, overshoot_rad: float
) -> None:
    T_room_tool = forward_kinematics(arm, joints_at(arm, MID_RANGE))
    limit_rad = arm.joint_upper_rad if overshoot_rad > 0.0 else arm.joint_lower_rad

    outside = inverse_kinematics(arm, T_room_tool, limit_rad + overshoot_rad, ik)
    on_limit = inverse_kinematics(arm, T_room_tool, limit_rad, ik)

    assert within_limits(arm, outside.joints_rad)
    assert np.array_equal(outside.joints_rad, on_limit.joints_rad)


def test_seed_just_past_one_limit_still_solves(arm: RobotModel, ik: IKSettings) -> None:
    # The solution has its first joint on the upper limit; the seed overshoots
    # that limit and is exact elsewhere, so clipping puts it on the solution.
    joints_rad = joints_at(arm, MID_RANGE)
    joints_rad[0] = arm.joint_upper_rad[0]
    seed_rad = joints_rad.copy()
    seed_rad[0] += 0.2

    result = inverse_kinematics(arm, forward_kinematics(arm, joints_rad), seed_rad, ik)

    assert result.converged
    np.testing.assert_allclose(
        result.joints_rad, joints_rad, rtol=0.0, atol=ROUND_OFF_RAD
    )


def test_pose_beyond_a_joint_limit_is_not_reached_by_leaving_the_limits(
    arm: RobotModel, ik: IKSettings
) -> None:
    # The shoulder would have to pass its upper limit by 0.2 rad to reach this
    # pose from the nearest allowed posture, which is where the solve starts.
    beyond_rad = joints_at(arm, 0.5)
    beyond_rad[1] = arm.joint_upper_rad[1] + 0.2
    seed_rad = np.clip(beyond_rad, arm.joint_lower_rad, arm.joint_upper_rad)

    result = inverse_kinematics(arm, forward_kinematics(arm, beyond_rad), seed_rad, ik)

    assert within_limits(arm, result.joints_rad)
    assert not result.converged


def test_heavier_rotation_weight_trades_position_for_orientation(
    arm: RobotModel, ik: IKSettings
) -> None:
    # Out of reach, the solver can only balance the two errors against each
    # other, and the weight sets the exchange rate between them.
    far_away = make_transform(np.eye(3), np.array([0.0, 0.0, 10_000.0]))
    heavy = replace(ik, rotation_weight_mm_per_rad=10.0 * ik.rotation_weight_mm_per_rad)

    shipped = inverse_kinematics(arm, far_away, ik.seeds_rad[0], ik)
    weighted = inverse_kinematics(arm, far_away, ik.seeds_rad[0], heavy)

    assert weighted.rotation_error_rad < shipped.rotation_error_rad
    assert weighted.position_error_mm > shipped.position_error_mm


# --- IKResult ---------------------------------------------------------------------


def test_result_joints_are_read_only(arm: RobotModel, ik: IKSettings) -> None:
    joints_rad = joints_at(arm, MID_RANGE)
    solved = inverse_kinematics(
        arm, forward_kinematics(arm, joints_rad), joints_rad, ik
    )
    built = IKResult(joints_rad, 0.0, 0.0, True)

    for result in (solved, built):
        with pytest.raises(ValueError, match="read-only"):
            result.joints_rad[0] = 1.0


def test_result_keeps_its_own_copy_of_the_joints() -> None:
    joints_rad = np.arange(float(JOINT_COUNT))

    result = IKResult(joints_rad, 0.0, 0.0, True)
    joints_rad += 1.0

    assert np.array_equal(result.joints_rad, np.arange(float(JOINT_COUNT)))


@pytest.mark.parametrize("shape", [(), (3,), (7,), (1, 6)])
def test_result_rejects_joints_of_the_wrong_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="expected shape") as raised:
        IKResult(np.zeros(shape), 0.0, 0.0, True)
    assert str(raised.value) == (
        f"joints_rad: expected shape ({JOINT_COUNT},), got {shape}"
    )


# --- pose_residual ----------------------------------------------------------------

rotation_vectors_rad = st.lists(st.floats(-1.5, 1.5), min_size=3, max_size=3).map(
    np.array
)
offsets_mm = st.lists(st.floats(-2000.0, 2000.0), min_size=3, max_size=3).map(np.array)
tilts_rad = st.lists(
    st.floats(-MAX_TILT_RAD, MAX_TILT_RAD),
    min_size=ROLL_FREE_COMPONENTS,
    max_size=ROLL_FREE_COMPONENTS,
).map(np.array)


def test_residual_is_zero_for_identical_poses(arm: RobotModel) -> None:
    T_room_tool = forward_kinematics(arm, joints_at(arm, 0.3))

    for free_roll in (False, True):
        position_mm, rotation_rad = pose_residual(
            T_room_tool, T_room_tool, free_roll=free_roll
        )

        assert np.array_equal(position_mm, np.zeros(3))
        np.testing.assert_allclose(rotation_rad, 0.0, rtol=0.0, atol=ROUND_OFF_RAD)


@given(
    reached_rad=rotation_vectors_rad,
    reached_mm=offsets_mm,
    turn_rad=rotation_vectors_rad,
    shift_mm=offsets_mm,
)
def test_residual_is_the_shift_in_the_room_and_the_turn_in_the_tool_frame(
    reached_rad: FloatArray,
    reached_mm: FloatArray,
    turn_rad: FloatArray,
    shift_mm: FloatArray,
) -> None:
    # The target is the reached pose moved by a transform given in the tool
    # frame. The rotation residual is that turn as it stands; the position
    # residual is its shift expressed in the room frame.
    T_room_tool = make_transform(rotation_from_vector(reached_rad), reached_mm)
    T_tool_target = make_transform(rotation_from_vector(turn_rad), shift_mm)

    position_mm, rotation_rad = pose_residual(
        T_room_tool, T_room_tool @ T_tool_target, free_roll=False
    )

    np.testing.assert_allclose(
        position_mm, T_room_tool[:3, :3] @ shift_mm, rtol=0.0, atol=ROUND_OFF_MM
    )
    np.testing.assert_allclose(rotation_rad, turn_rad, rtol=0.0, atol=ROUND_OFF_RAD)


def test_residual_points_from_the_reached_pose_to_the_target() -> None:
    T_room_tool_target = make_transform(rotation_z(0.2), np.array([1.0, 2.0, 3.0]))

    position_mm, rotation_rad = pose_residual(
        np.eye(4), T_room_tool_target, free_roll=False
    )

    np.testing.assert_allclose(position_mm, [1.0, 2.0, 3.0], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(
        rotation_rad, [0.0, 0.0, 0.2], rtol=0.0, atol=ROUND_OFF_RAD
    )


def test_free_roll_residual_has_two_components_and_sees_a_reversed_beam() -> None:
    reversed_beam = make_transform(np.diag([1.0, -1.0, -1.0]), np.zeros(3))

    _, aligned = pose_residual(
        np.eye(4), make_transform(rotation_z(1.0), np.zeros(3)), free_roll=True
    )
    _, opposed = pose_residual(np.eye(4), reversed_beam, free_roll=True)

    assert aligned.shape == (ROLL_FREE_COMPONENTS,)
    assert np.array_equal(aligned, np.zeros(ROLL_FREE_COMPONENTS))
    assert np.linalg.norm(opposed) == pytest.approx(np.pi, abs=ROUND_OFF_RAD)


@pytest.mark.parametrize(
    ("tilt_rad", "expected_rad"),
    [
        ([0.2, 0.0, 0.0], [0.2, 0.0]),
        ([-0.2, 0.0, 0.0], [-0.2, 0.0]),
        ([0.0, 0.3, 0.0], [0.0, 0.3]),
        ([0.0, -0.3, 0.0], [0.0, -0.3]),
    ],
)
def test_free_roll_residual_is_the_tilt_about_tool_x_and_y(
    tilt_rad: list[float], expected_rad: list[float]
) -> None:
    T_room_tool_target = make_transform(
        rotation_from_vector(np.array(tilt_rad)), np.zeros(3)
    )

    _, rotation_rad = pose_residual(np.eye(4), T_room_tool_target, free_roll=True)

    np.testing.assert_allclose(rotation_rad, expected_rad, rtol=0.0, atol=ROUND_OFF_RAD)


@given(reached_rad=rotation_vectors_rad, tilt_rad=tilts_rad)
def test_free_roll_residual_of_a_pure_tilt_is_the_full_residual_without_roll(
    reached_rad: FloatArray, tilt_rad: FloatArray
) -> None:
    # A turn about an axis across the beam has no roll component, so dropping
    # the roll must leave the other two components as they are.
    T_room_tool = make_transform(rotation_from_vector(reached_rad), np.zeros(3))
    T_tool_target = make_transform(
        rotation_from_vector(np.append(tilt_rad, 0.0)), np.zeros(3)
    )
    T_room_tool_target = T_room_tool @ T_tool_target

    _, free_rad = pose_residual(T_room_tool, T_room_tool_target, free_roll=True)
    _, full_rad = pose_residual(T_room_tool, T_room_tool_target, free_roll=False)

    np.testing.assert_allclose(free_rad, tilt_rad, rtol=0.0, atol=ROUND_OFF_RAD)
    np.testing.assert_allclose(
        free_rad, full_rad[:ROLL_FREE_COMPONENTS], rtol=0.0, atol=ROUND_OFF_RAD
    )
