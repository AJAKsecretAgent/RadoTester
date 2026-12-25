"""Kinematic error model and path calibration, checked against analytic cases.

Lengths in mm, angles in rad. Every comparison states its absolute tolerance
and switches the relative one off.
"""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from radotester.errors.calibration import calibrate_path, residual_pose_error
from radotester.errors.kinematic import (
    KinematicError,
    kinematic_pose_error,
    perturbed_model,
)
from radotester.kinematics.forward import forward_kinematics, link_transforms
from radotester.kinematics.model import JOINT_COUNT, RobotModel
from radotester.kinematics.pose_error import (
    BeamPoseError,
    apply_pose_error,
    beam_pose_error,
    pose_error_difference,
)
from radotester.nodes.planning import NodePlan
from radotester.transforms import FloatArray, make_transform, rotation_from_vector

# Round-off allowed between two float64 routes to the same quantity. Source
# positions a few metres from the arm base carry about 1e-12 mm; rotation
# vectors of order one carry about 1e-15 rad (largest seen in these tests:
# 7e-13 mm and 7e-16 rad).
ROUND_OFF_MM = 1e-9
ROUND_OFF_RAD = 1e-12

# Index, in the per-link error arrays, of the upper arm: the link between
# joints 2 and 3, whose length and twist stand in the table row of joint 3.
UPPER_ARM = 2

# Index, in the per-link error arrays, of the offset along the axis of joint 4:
# the forearm, which the table stores as an offset rather than as a length.
FOREARM = 3

# Axis of each joint in the room frame with every joint at zero, derived by
# hand from the shipped table: the base axis is vertical, the shoulder, elbow
# and wrist-bend axes are lateral, and the forearm and flange rolls point from
# the base toward the target.
ZERO_POSTURE_JOINT_AXES = (
    (0.0, 0.0, 1.0),
    (1.0, 0.0, 0.0),
    (1.0, 0.0, 0.0),
    (0.0, -1.0, 0.0),
    (1.0, 0.0, 0.0),
    (0.0, -1.0, 0.0),
)

# Tilts far larger than any plausible fault, in rad, so that a rotation built
# in the wrong order or the wrong frame misses by much more than round-off.
TOOL_TILTS_RAD = ((0.02, 0.0), (0.0, 0.02), (0.02, -0.03))

small_vectors = st.lists(st.floats(-0.5, 0.5), min_size=3, max_size=3).map(np.array)
positions_mm = st.lists(st.floats(-2000.0, 2000.0), min_size=3, max_size=3).map(
    np.array
)
joint_fractions = st.lists(
    st.floats(0.0, 1.0), min_size=JOINT_COUNT, max_size=JOINT_COUNT
).map(np.array)


def error_with(**fields: FloatArray) -> KinematicError:
    """Return a kinematic error that is zero except for the given fields."""
    zeros = {
        "encoder_offset_rad": np.zeros(JOINT_COUNT),
        "link_length_delta_mm": np.zeros(JOINT_COUNT),
        "link_twist_delta_rad": np.zeros(JOINT_COUNT),
        "link_offset_delta_mm": np.zeros(JOINT_COUNT),
        "tool_offset_mm": np.zeros(3),
        "tool_tilt_rad": np.zeros(2),
    }
    return KinematicError(**(zeros | fields))


def single(index: int, value: float) -> FloatArray:
    """Return a per-joint vector that is ``value`` at ``index`` and zero elsewhere."""
    vector = np.zeros(JOINT_COUNT)
    vector[index] = value
    return vector


def assert_translations_close(actual_mm: FloatArray, expected_mm: FloatArray) -> None:
    """Assert that two arrays of translations in mm agree to round-off."""
    np.testing.assert_allclose(actual_mm, expected_mm, rtol=0.0, atol=ROUND_OFF_MM)


def assert_rotations_close(actual_rad: FloatArray, expected_rad: FloatArray) -> None:
    """Assert that two arrays of rotation vectors in rad agree to round-off."""
    np.testing.assert_allclose(actual_rad, expected_rad, rtol=0.0, atol=ROUND_OFF_RAD)


def turned_about(
    axis: FloatArray, angle_rad: float, lever_mm: FloatArray
) -> FloatArray:
    """Return how far a turn about ``axis`` moves the tip of each lever, in mm.

    Parameters
    ----------
    axis
        Unit axis of the turn, one per lever, shape (n, 3).
    angle_rad
        Angle of the turn.
    lever_mm
        Vector from a point on each axis to the moved point, shape (n, 3).
    """
    turn = rotation_from_vector(angle_rad * axis)
    moved_mm: FloatArray = np.einsum("nij,nj->ni", turn, lever_mm) - lever_mm
    return moved_mm


def tilted_beam_axis(tool_rotation: FloatArray, tilt_rad: FloatArray) -> FloatArray:
    """Return the unit beam axis in the room frame after a tool tilt.

    Turning the tool z axis by the angle ``t = |tilt|`` about the unit axis
    ``(tilt_x, tilt_y, 0) / t`` gives ``cos(t) z + sin(t) (tilt_y x - tilt_x y) / t``
    in tool coordinates.

    Parameters
    ----------
    tool_rotation
        Nominal tool orientation in the room frame, shape (n, 3, 3).
    tilt_rad
        Tilt about tool x and tool y in rad, shape (2,), not both zero.
    """
    angle_rad = np.linalg.norm(tilt_rad)
    x_axis, y_axis, z_axis = np.moveaxis(tool_rotation, -1, 0)
    lean = (tilt_rad[1] * x_axis - tilt_rad[0] * y_axis) / angle_rad
    axis: FloatArray = np.cos(angle_rad) * z_axis + np.sin(angle_rad) * lean
    return axis


# --- Kinematic error model --------------------------------------------------------


def test_perfect_arm_has_no_pose_error(arm: RobotModel, node_plan: NodePlan) -> None:
    error = kinematic_pose_error(arm, KinematicError.none(), node_plan.joints_rad)

    assert np.array_equal(error.translation_mm, np.zeros((len(node_plan.reachable), 3)))
    assert_rotations_close(error.rotation_rad, np.zeros_like(error.translation_mm))


def test_base_encoder_offset_turns_every_beam_about_the_base_axis(
    arm: RobotModel, node_plan: NodePlan
) -> None:
    offset_rad = 1.0e-3
    error = kinematic_pose_error(
        arm, error_with(encoder_offset_rad=single(0, offset_rad)), node_plan.joints_rad
    )

    base_axis = np.tile(arm.T_room_base[:3, 2], (len(node_plan.reachable), 1))
    lever_mm = (
        forward_kinematics(arm, node_plan.joints_rad)[:, :3, 3] - arm.T_room_base[:3, 3]
    )
    assert_rotations_close(error.rotation_rad, offset_rad * base_axis)
    assert_translations_close(
        error.translation_mm, turned_about(base_axis, offset_rad, lever_mm)
    )


def test_tool_offset_shifts_the_source_in_the_tool_frame(
    arm: RobotModel, node_plan: NodePlan
) -> None:
    offset_mm = np.array([0.3, -0.2, 0.1])
    error = kinematic_pose_error(
        arm, error_with(tool_offset_mm=offset_mm), node_plan.joints_rad
    )

    tool_rotation = forward_kinematics(arm, node_plan.joints_rad)[:, :3, :3]
    assert_translations_close(error.translation_mm, tool_rotation @ offset_mm)
    assert_rotations_close(error.rotation_rad, np.zeros_like(error.translation_mm))


def test_first_link_length_change_translates_the_arm_along_base_x(
    arm: RobotModel, node_plan: NodePlan
) -> None:
    delta_mm = 0.4
    error = kinematic_pose_error(
        arm, error_with(link_length_delta_mm=single(0, delta_mm)), node_plan.joints_rad
    )

    shift_mm = np.tile(delta_mm * arm.T_room_base[:3, 0], (len(error.rotation_rad), 1))
    assert_translations_close(error.translation_mm, shift_mm)
    assert_rotations_close(error.rotation_rad, np.zeros_like(shift_mm))


def test_first_link_twist_change_tilts_the_arm_about_base_x(
    arm: RobotModel, node_plan: NodePlan
) -> None:
    delta_rad = 2.0e-4
    error = kinematic_pose_error(
        arm, error_with(link_twist_delta_rad=single(0, delta_rad)), node_plan.joints_rad
    )

    base_x = np.tile(arm.T_room_base[:3, 0], (len(node_plan.reachable), 1))
    lever_mm = (
        forward_kinematics(arm, node_plan.joints_rad)[:, :3, 3] - arm.T_room_base[:3, 3]
    )
    assert_rotations_close(error.rotation_rad, delta_rad * base_x)
    assert_translations_close(
        error.translation_mm, turned_about(base_x, delta_rad, lever_mm)
    )


def test_upper_arm_length_change_moves_the_source_along_the_upper_arm(
    arm: RobotModel, node_plan: NodePlan
) -> None:
    # The elbow frame is set off from the shoulder frame along the shoulder
    # frame's x axis, so a longer upper arm carries everything past the elbow
    # along that axis without turning it.
    delta_mm = 0.4
    joints_rad = node_plan.joints_rad
    error = kinematic_pose_error(
        arm, error_with(link_length_delta_mm=single(UPPER_ARM, delta_mm)), joints_rad
    )

    upper_arm_axis = link_transforms(arm, joints_rad)[:, UPPER_ARM - 1, :3, 0]
    assert_translations_close(error.translation_mm, delta_mm * upper_arm_axis)
    assert_rotations_close(error.rotation_rad, np.zeros_like(upper_arm_axis))


def test_upper_arm_twist_change_turns_the_forearm_about_the_upper_arm(
    arm: RobotModel, node_plan: NodePlan
) -> None:
    delta_rad = 2.0e-4
    joints_rad = node_plan.joints_rad
    error = kinematic_pose_error(
        arm, error_with(link_twist_delta_rad=single(UPPER_ARM, delta_rad)), joints_rad
    )

    T_room_shoulder = link_transforms(arm, joints_rad)[:, UPPER_ARM - 1]
    upper_arm_axis = T_room_shoulder[:, :3, 0]
    lever_mm = forward_kinematics(arm, joints_rad)[:, :3, 3] - T_room_shoulder[:, :3, 3]
    assert_rotations_close(error.rotation_rad, delta_rad * upper_arm_axis)
    assert_translations_close(
        error.translation_mm, turned_about(upper_arm_axis, delta_rad, lever_mm)
    )


def test_flange_encoder_offset_keeps_the_flange_axis_fixed(arm: RobotModel) -> None:
    joints_rad = np.zeros(JOINT_COUNT)
    offset_rad = 5.0e-4
    error = kinematic_pose_error(
        arm, error_with(encoder_offset_rad=single(5, offset_rad)), joints_rad
    )

    flange_axis = (
        forward_kinematics(arm, joints_rad) @ np.linalg.inv(arm.T_flange_tool)
    )[:3, 2]
    assert_rotations_close(error.rotation_rad, offset_rad * flange_axis)


def test_base_link_offset_change_lifts_every_source_along_the_base_axis(
    arm: RobotModel, node_plan: NodePlan
) -> None:
    # The offset of joint 1 is the height of the arm above its mounting point,
    # and the shipped base stands upright, so its axis is the room z axis.
    delta_mm = 0.4
    error = kinematic_pose_error(
        arm, error_with(link_offset_delta_mm=single(0, delta_mm)), node_plan.joints_rad
    )

    assert_rotations_close(arm.T_room_base[:3, 2], np.array([0.0, 0.0, 1.0]))
    lift_mm = np.tile([0.0, 0.0, delta_mm], (len(node_plan.reachable), 1))
    assert_translations_close(error.translation_mm, lift_mm)
    assert_rotations_close(error.rotation_rad, np.zeros_like(lift_mm))


@pytest.mark.parametrize("joint", range(JOINT_COUNT))
def test_link_offset_change_at_the_zero_posture_follows_the_hand_derived_axis(
    arm: RobotModel, joint: int
) -> None:
    delta_mm = 0.4
    error = kinematic_pose_error(
        arm,
        error_with(link_offset_delta_mm=single(joint, delta_mm)),
        np.zeros(JOINT_COUNT),
    )

    joint_axis = np.array(ZERO_POSTURE_JOINT_AXES[joint])
    assert_translations_close(error.translation_mm, delta_mm * joint_axis)
    assert_rotations_close(error.rotation_rad, np.zeros(3))


def test_forearm_offset_change_moves_the_source_along_the_forearm(
    arm: RobotModel, node_plan: NodePlan
) -> None:
    # The forearm runs from the elbow frame to the wrist along the axis of the
    # forearm roll, so a longer forearm carries the wrist and the linac along
    # that axis without turning them.
    delta_mm = 0.4
    joints_rad = node_plan.joints_rad
    error = kinematic_pose_error(
        arm, error_with(link_offset_delta_mm=single(FOREARM, delta_mm)), joints_rad
    )

    T_room_link = link_transforms(arm, joints_rad)
    forearm_mm = T_room_link[:, FOREARM, :3, 3] - T_room_link[:, FOREARM - 1, :3, 3]
    forearm_axis = T_room_link[:, FOREARM, :3, 2]
    # The wrist lies ahead of the elbow frame along the roll axis by the
    # nominal forearm offset, so the axis used below has the right sense.
    np.testing.assert_allclose(
        np.einsum("ni,ni->n", forearm_mm, forearm_axis),
        arm.d_mm[FOREARM],
        rtol=0.0,
        atol=ROUND_OFF_MM,
    )
    assert_translations_close(error.translation_mm, delta_mm * forearm_axis)
    assert_rotations_close(error.rotation_rad, np.zeros_like(forearm_axis))


@given(
    joint=st.integers(0, JOINT_COUNT - 1),
    delta_mm=st.floats(-5.0, 5.0),
    fractions=joint_fractions,
)
def test_link_offset_change_moves_the_source_along_its_joint_axis_at_any_posture(
    arm: RobotModel, joint: int, delta_mm: float, fractions: FloatArray
) -> None:
    joints_rad = arm.joint_lower_rad + fractions * (
        arm.joint_upper_rad - arm.joint_lower_rad
    )

    error = kinematic_pose_error(
        arm, error_with(link_offset_delta_mm=single(joint, delta_mm)), joints_rad
    )

    joint_axis = link_transforms(arm, joints_rad)[joint, :3, 2]
    assert_translations_close(error.translation_mm, delta_mm * joint_axis)
    assert_rotations_close(error.rotation_rad, np.zeros(3))


@pytest.mark.parametrize("tilt_rad", TOOL_TILTS_RAD)
def test_tool_tilt_turns_the_beam_about_the_source(
    arm: RobotModel, node_plan: NodePlan, tilt_rad: tuple[float, float]
) -> None:
    error = kinematic_pose_error(
        arm, error_with(tool_tilt_rad=np.array(tilt_rad)), node_plan.joints_rad
    )

    # A turn given by a rotation vector in tool coordinates is, seen from the
    # room, the turn about the same vector carried into the room frame.
    tool_rotation = forward_kinematics(arm, node_plan.joints_rad)[:, :3, :3]
    turn_rad = (
        tilt_rad[0] * tool_rotation[:, :, 0] + tilt_rad[1] * tool_rotation[:, :, 1]
    )
    assert_rotations_close(error.rotation_rad, turn_rad)
    assert_translations_close(error.translation_mm, np.zeros_like(turn_rad))


@pytest.mark.parametrize("tilt_rad", TOOL_TILTS_RAD)
def test_tool_tilt_leans_the_beam_axis_by_the_tilt_angle(
    arm: RobotModel, node_plan: NodePlan, tilt_rad: tuple[float, float]
) -> None:
    joints_rad = node_plan.joints_rad
    real_arm = perturbed_model(arm, error_with(tool_tilt_rad=np.array(tilt_rad)))

    beam_axis = forward_kinematics(real_arm, joints_rad)[:, :3, 2]

    tool_rotation = forward_kinematics(arm, joints_rad)[:, :3, :3]
    assert_rotations_close(
        beam_axis, tilted_beam_axis(tool_rotation, np.array(tilt_rad))
    )
    assert_rotations_close(
        np.einsum("ni,ni->n", beam_axis, tool_rotation[:, :, 2]),
        np.full(len(joints_rad), np.cos(np.hypot(*tilt_rad))),
    )


def test_tool_tilt_about_x_leans_the_beam_toward_minus_y_and_about_y_toward_x(
    arm: RobotModel,
) -> None:
    # At the zero posture the shipped tool frame has x along room +y, y along
    # room -x and the beam along room +z (derived by hand from the table).
    tilt_rad = 0.02
    joints_rad = np.zeros(JOINT_COUNT)

    about_x = perturbed_model(arm, error_with(tool_tilt_rad=np.array([tilt_rad, 0.0])))
    about_y = perturbed_model(arm, error_with(tool_tilt_rad=np.array([0.0, tilt_rad])))

    sine, cosine = np.sin(tilt_rad), np.cos(tilt_rad)
    assert_rotations_close(
        forward_kinematics(about_x, joints_rad)[:3, 2], np.array([sine, 0.0, cosine])
    )
    assert_rotations_close(
        forward_kinematics(about_y, joints_rad)[:3, 2], np.array([0.0, sine, cosine])
    )


def test_tool_offset_and_tool_tilt_compose_as_one_rigid_transform(
    arm: RobotModel, node_plan: NodePlan
) -> None:
    offset_mm = np.array([0.3, -0.2, 0.1])
    tilt_rad = np.array([0.02, -0.03])
    error = kinematic_pose_error(
        arm,
        error_with(tool_offset_mm=offset_mm, tool_tilt_rad=tilt_rad),
        node_plan.joints_rad,
    )

    # Both are given in the nominal tool frame, so neither changes the other.
    # Were the offset turned by the tilt, the source would sit about 0.036 rad
    # times 0.37 mm, or 0.013 mm, away from where it is expected here.
    tool_rotation = forward_kinematics(arm, node_plan.joints_rad)[:, :3, :3]
    assert_translations_close(error.translation_mm, tool_rotation @ offset_mm)
    assert_rotations_close(error.rotation_rad, tool_rotation @ np.append(tilt_rad, 0.0))


def test_perturbing_applies_each_deviation_and_leaves_the_nominal_arm_untouched(
    arm: RobotModel,
) -> None:
    nominal = {name: getattr(arm, name).copy() for name in vars(arm)}
    link_offset_delta_mm = np.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6])
    error = KinematicError(
        encoder_offset_rad=np.full(JOINT_COUNT, 1e-3),
        link_length_delta_mm=np.full(JOINT_COUNT, 0.5),
        link_twist_delta_rad=np.full(JOINT_COUNT, -2e-3),
        link_offset_delta_mm=link_offset_delta_mm,
        tool_offset_mm=np.array([0.3, -0.2, 0.1]),
        tool_tilt_rad=np.array([0.02, -0.03]),
    )

    actual = perturbed_model(arm, error)

    for name, before in nominal.items():
        assert np.array_equal(getattr(arm, name), before)
    assert np.array_equal(actual.theta_offset_rad, arm.theta_offset_rad + 1e-3)
    assert np.array_equal(actual.a_mm, arm.a_mm + 0.5)
    assert np.array_equal(actual.alpha_rad, arm.alpha_rad - 2e-3)
    assert np.array_equal(actual.d_mm, arm.d_mm + link_offset_delta_mm)
    T_tool_source = make_transform(
        rotation_from_vector(np.array([0.02, -0.03, 0.0])), error.tool_offset_mm
    )
    assert_translations_close(actual.T_flange_tool, arm.T_flange_tool @ T_tool_source)
    for name in ("joint_lower_rad", "joint_upper_rad", "T_room_base"):
        assert np.array_equal(getattr(actual, name), nominal[name])


def test_small_errors_superpose_to_first_order(
    arm: RobotModel, node_plan: NodePlan
) -> None:
    parts = (
        error_with(
            encoder_offset_rad=1e-5 * np.array([1.0, -1.0, 2.0, 1.0, -2.0, 1.0])
        ),
        error_with(
            link_length_delta_mm=0.01 * np.array([1.0, 2.0, -1.0, 1.0, -2.0, 1.0])
        ),
        error_with(
            link_twist_delta_rad=1e-5 * np.array([-1.0, 1.0, 1.0, -2.0, 1.0, 2.0])
        ),
        error_with(
            link_offset_delta_mm=0.01 * np.array([2.0, -1.0, 1.0, 1.0, 1.0, -2.0])
        ),
        error_with(tool_offset_mm=np.array([0.01, 0.02, -0.01])),
        error_with(tool_tilt_rad=np.array([1e-5, -2e-5])),
    )
    together = KinematicError(
        **{name: sum(getattr(part, name) for part in parts) for name in vars(parts[0])}
    )
    joints_rad = node_plan.joints_rad

    separate = [kinematic_pose_error(arm, part, joints_rad) for part in parts]
    combined = kinematic_pose_error(arm, together, joints_rad)

    # The combined error differs from the sum of the six separate ones only by
    # second-order terms that pair a deviation of one kind with one of another.
    # Third-order terms are smaller again by the summed angles, about 2e-4.
    encoder_rad = np.abs(together.encoder_offset_rad).sum()
    twist_rad = np.abs(together.link_twist_delta_rad).sum()
    tilt_rad = np.linalg.norm(together.tool_tilt_rad)
    shift_mm = (
        np.abs(together.link_length_delta_mm).sum()
        + np.abs(together.link_offset_delta_mm).sum()
        + np.linalg.norm(together.tool_offset_mm)
    )
    # No joint axis is farther from the source than the summed link dimensions.
    reach_mm = (
        np.abs(arm.a_mm).sum()
        + np.abs(arm.d_mm).sum()
        + np.linalg.norm(arm.T_flange_tool[:3, 3])
    )
    # Source position. An encoder offset or a twist change turns every length
    # change that lies beyond it in the chain: at most the angle times that
    # length. An encoder offset paired with a twist change moves the source by
    # at most the product of the two angles times the lever of the one nearer
    # the tool, which is below the reach. Length changes do not affect one
    # another, and the tool tilt turns the beam about the source without
    # moving it. With the values above: 1.6e-4 rad times 0.18 mm plus 6.4e-9
    # times 4040 mm, about 5.5e-5 mm (largest difference seen: 3.2e-6 mm),
    # against first-order parts of 0.02 to 0.05 mm each.
    cross_term_mm = (encoder_rad + twist_rad) * shift_mm + (
        encoder_rad * twist_rad * reach_mm
    )
    # Orientation. The combined turn is the ordered product of the single
    # small turns, whose rotation vector is their sum plus half the cross
    # product of each pair; length changes turn nothing. With the values
    # above: half of 6.4e-9 + 1.6e-4 times 2.2e-5, about 5e-9 rad (largest
    # difference seen: 5.7e-10 rad), against first-order parts of 2e-5 to
    # 4e-5 rad each.
    cross_term_rad = 0.5 * (
        encoder_rad * twist_rad + (encoder_rad + twist_rad) * tilt_rad
    )
    np.testing.assert_allclose(
        combined.translation_mm,
        sum(part.translation_mm for part in separate),
        rtol=0.0,
        atol=cross_term_mm,
    )
    np.testing.assert_allclose(
        combined.rotation_rad,
        sum(part.rotation_rad for part in separate),
        rtol=0.0,
        atol=cross_term_rad,
    )


@pytest.mark.parametrize(
    ("field", "shape", "message"),
    [
        (
            "encoder_offset_rad",
            (5,),
            "encoder_offset_rad: expected shape (6,), got (5,)",
        ),
        (
            "link_length_delta_mm",
            (7,),
            "link_length_delta_mm: expected shape (6,), got (7,)",
        ),
        (
            "link_twist_delta_rad",
            (1, 6),
            "link_twist_delta_rad: expected shape (6,), got (1, 6)",
        ),
        (
            "link_offset_delta_mm",
            (5,),
            "link_offset_delta_mm: expected shape (6,), got (5,)",
        ),
        ("tool_offset_mm", (2,), "tool_offset_mm: expected shape (3,), got (2,)"),
        ("tool_tilt_rad", (3,), "tool_tilt_rad: expected shape (2,), got (3,)"),
        ("tool_tilt_rad", (1, 2), "tool_tilt_rad: expected shape (2,), got (1, 2)"),
    ],
)
def test_kinematic_error_rejects_wrong_shapes(
    field: str, shape: tuple[int, ...], message: str
) -> None:
    with pytest.raises(ValueError, match="expected shape") as raised:
        error_with(**{field: np.zeros(shape)})
    assert str(raised.value) == message


def test_kinematic_error_arrays_are_read_only_copies() -> None:
    supplied = {
        "encoder_offset_rad": np.full(JOINT_COUNT, 1e-3),
        "link_length_delta_mm": np.full(JOINT_COUNT, 0.5),
        "link_twist_delta_rad": np.full(JOINT_COUNT, -2e-3),
        "link_offset_delta_mm": np.full(JOINT_COUNT, 0.25),
        "tool_offset_mm": np.array([0.3, -0.2, 0.1]),
        "tool_tilt_rad": np.array([0.02, -0.03]),
    }
    expected = {name: values.copy() for name, values in supplied.items()}

    error = KinematicError(**supplied)
    for values in supplied.values():
        values[...] = 1.0

    assert list(vars(error)) == list(expected)
    for name, values in expected.items():
        assert np.array_equal(getattr(error, name), values)
        with pytest.raises(ValueError, match="read-only"):
            getattr(error, name)[...] = 1.0


def test_kinematic_error_takes_its_fields_in_the_documented_order() -> None:
    per_joint = [np.full(JOINT_COUNT, float(value)) for value in range(1, 5)]

    error = KinematicError(*per_joint, np.full(3, 5.0), np.full(2, 6.0))

    assert np.array_equal(error.encoder_offset_rad, np.full(JOINT_COUNT, 1.0))
    assert np.array_equal(error.link_length_delta_mm, np.full(JOINT_COUNT, 2.0))
    assert np.array_equal(error.link_twist_delta_rad, np.full(JOINT_COUNT, 3.0))
    assert np.array_equal(error.link_offset_delta_mm, np.full(JOINT_COUNT, 4.0))
    assert np.array_equal(error.tool_offset_mm, np.full(3, 5.0))
    assert np.array_equal(error.tool_tilt_rad, np.full(2, 6.0))


def test_error_of_a_perfect_arm_is_zero_in_every_field() -> None:
    error = KinematicError.none()

    per_joint = (
        "encoder_offset_rad",
        "link_length_delta_mm",
        "link_twist_delta_rad",
        "link_offset_delta_mm",
    )
    for name in per_joint:
        assert np.array_equal(getattr(error, name), np.zeros(JOINT_COUNT))
    assert np.array_equal(error.tool_offset_mm, np.zeros(3))
    assert np.array_equal(error.tool_tilt_rad, np.zeros(2))


# --- Beam pose errors -------------------------------------------------------------


@given(
    nominal_rotation=small_vectors,
    nominal_mm=positions_mm,
    actual_rotation=small_vectors,
    actual_mm=positions_mm,
)
def test_applying_a_measured_pose_error_recovers_the_actual_pose(
    nominal_rotation: FloatArray,
    nominal_mm: FloatArray,
    actual_rotation: FloatArray,
    actual_mm: FloatArray,
) -> None:
    nominal = make_transform(rotation_from_vector(nominal_rotation), nominal_mm)
    actual = make_transform(rotation_from_vector(actual_rotation), actual_mm)

    recovered = apply_pose_error(nominal, beam_pose_error(nominal, actual))

    assert_rotations_close(recovered[:3, :3], actual[:3, :3])
    assert_translations_close(recovered[:3, 3], actual[:3, 3])
    assert np.array_equal(recovered[3], actual[3])


@given(nominal_rotation=small_vectors, turn_rad=small_vectors, shift_mm=positions_mm)
def test_pose_error_is_the_shift_and_the_turn_in_the_room_frame(
    nominal_rotation: FloatArray, turn_rad: FloatArray, shift_mm: FloatArray
) -> None:
    # The actual pose is the nominal one turned and shifted by a displacement
    # given in room coordinates, which is what the error must report back.
    nominal = make_transform(rotation_from_vector(nominal_rotation), np.ones(3))
    actual = make_transform(
        rotation_from_vector(turn_rad) @ nominal[:3, :3], nominal[:3, 3] + shift_mm
    )

    error = beam_pose_error(nominal, actual)

    assert_translations_close(error.translation_mm, shift_mm)
    assert_rotations_close(error.rotation_rad, turn_rad)


def test_pose_error_of_a_pose_against_itself_is_zero() -> None:
    pose = make_transform(rotation_from_vector(np.array([0.1, -0.2, 0.3])), np.ones(3))

    error = beam_pose_error(pose, pose)

    assert np.array_equal(error.translation_mm, np.zeros(3))
    assert_rotations_close(error.rotation_rad, np.zeros(3))


def test_pose_error_difference_subtracts_component_wise() -> None:
    first = BeamPoseError(np.array([1.0, 2.0, 3.0]), np.array([0.1, 0.2, 0.3]))
    second = BeamPoseError(np.array([0.5, 0.5, 0.5]), np.array([0.1, 0.1, 0.1]))

    difference = pose_error_difference(first, second)

    assert_translations_close(difference.translation_mm, np.array([0.5, 1.5, 2.5]))
    assert_rotations_close(difference.rotation_rad, np.array([0.0, 0.1, 0.2]))


def test_pose_error_arrays_are_read_only_copies() -> None:
    translation_mm = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    rotation_rad = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])

    error = BeamPoseError(translation_mm, rotation_rad)
    translation_mm += 1.0
    rotation_rad += 1.0

    assert np.array_equal(error.translation_mm, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert np.array_equal(error.rotation_rad, [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
    for name in ("translation_mm", "rotation_rad"):
        with pytest.raises(ValueError, match="read-only"):
            getattr(error, name)[...] = 0.0


@pytest.mark.parametrize(
    ("translation_shape", "rotation_shape", "message"),
    [
        ((4, 3), (5, 3), "rotation_rad: expected shape (4, 3), got (5, 3)"),
        ((3,), (1, 3), "rotation_rad: expected shape (3,), got (1, 3)"),
        ((2, 5, 3), (2, 3), "rotation_rad: expected shape (2, 5, 3), got (2, 3)"),
        ((2, 3), (2, 2), "rotation_rad: expected shape (2, 3), got (2, 2)"),
        ((7, 2), (7, 2), "translation_mm: expected shape (7, 3), got (7, 2)"),
        ((2, 4), (2, 3), "translation_mm: expected shape (2, 3), got (2, 4)"),
        ((), (), "translation_mm: expected shape (3,), got ()"),
    ],
)
def test_pose_error_rejects_arrays_that_are_not_matching_3_vectors(
    translation_shape: tuple[int, ...], rotation_shape: tuple[int, ...], message: str
) -> None:
    with pytest.raises(ValueError, match="expected shape") as raised:
        BeamPoseError(np.zeros(translation_shape), np.zeros(rotation_shape))
    assert str(raised.value) == message


def test_computed_pose_errors_are_read_only(
    arm: RobotModel, node_plan: NodePlan
) -> None:
    error = kinematic_pose_error(
        arm, error_with(tool_offset_mm=np.array([0.2, 0.0, 0.0])), node_plan.joints_rad
    )

    for name in ("translation_mm", "rotation_rad"):
        with pytest.raises(ValueError, match="read-only"):
            getattr(error, name)[...] = 0.0


# --- Path calibration -------------------------------------------------------------


def test_calibrating_in_the_current_state_leaves_no_residual(
    arm: RobotModel, node_plan: NodePlan
) -> None:
    state = error_with(
        encoder_offset_rad=np.full(JOINT_COUNT, 5e-4),
        link_length_delta_mm=np.full(JOINT_COUNT, 0.2),
        link_offset_delta_mm=np.full(JOINT_COUNT, -0.3),
        tool_tilt_rad=np.array([4e-4, -2e-4]),
    )
    current = kinematic_pose_error(arm, state, node_plan.joints_rad)
    calibration = calibrate_path(arm, state, node_plan.joints_rad)

    residual = residual_pose_error(current, calibration)

    assert np.array_equal(
        residual.translation_mm, np.zeros_like(current.translation_mm)
    )
    assert np.array_equal(residual.rotation_rad, np.zeros_like(current.rotation_rad))


def test_calibration_records_the_pose_error_of_the_arm_as_it_was(
    arm: RobotModel, node_plan: NodePlan
) -> None:
    state = error_with(
        encoder_offset_rad=single(1, 8e-4), tool_offset_mm=np.array([0.2, 0.0, -0.1])
    )
    expected = kinematic_pose_error(arm, state, node_plan.joints_rad)
    assert np.linalg.norm(expected.rotation_rad, axis=1).min() > 0.0

    calibration = calibrate_path(arm, state, node_plan.joints_rad)

    assert np.array_equal(calibration.measured.translation_mm, expected.translation_mm)
    assert np.array_equal(calibration.measured.rotation_rad, expected.rotation_rad)


def test_stored_calibration_cannot_be_altered_in_place(
    arm: RobotModel, node_plan: NodePlan
) -> None:
    calibration = calibrate_path(
        arm, error_with(encoder_offset_rad=single(1, 8e-4)), node_plan.joints_rad
    )

    for name in ("translation_mm", "rotation_rad"):
        with pytest.raises(ValueError, match="read-only"):
            getattr(calibration.measured, name)[...] = 0.0


def test_without_calibration_the_error_is_unchanged(
    arm: RobotModel, node_plan: NodePlan
) -> None:
    current = kinematic_pose_error(
        arm, error_with(tool_offset_mm=np.array([0.2, 0.0, 0.0])), node_plan.joints_rad
    )

    assert residual_pose_error(current, None) is current


def test_stale_calibration_leaves_the_drift_since_calibration(
    arm: RobotModel, node_plan: NodePlan
) -> None:
    at_calibration = error_with(encoder_offset_rad=single(1, 8e-4))
    drift = error_with(link_length_delta_mm=single(UPPER_ARM, 0.3))
    now = error_with(
        encoder_offset_rad=at_calibration.encoder_offset_rad,
        link_length_delta_mm=drift.link_length_delta_mm,
    )
    joints_rad = node_plan.joints_rad
    calibration = calibrate_path(arm, at_calibration, joints_rad)

    residual = residual_pose_error(
        kinematic_pose_error(arm, now, joints_rad), calibration
    )

    uncorrected_mm = kinematic_pose_error(arm, now, joints_rad).translation_mm
    drift_only_mm = kinematic_pose_error(arm, drift, joints_rad).translation_mm
    assert np.linalg.norm(residual.translation_mm) > 0.0
    assert np.linalg.norm(residual.translation_mm) < np.linalg.norm(uncorrected_mm)
    # Calibration removes the encoder part; what is left is the drift, up to a
    # second-order cross term of about 8e-4 rad times 0.3 mm.
    np.testing.assert_allclose(
        residual.translation_mm, drift_only_mm, rtol=0.0, atol=1e-3
    )


def test_stale_calibration_leaves_the_rotation_drifted_since_calibration(
    arm: RobotModel, node_plan: NodePlan
) -> None:
    # Calibrated with the shoulder encoder off; since then the forearm-roll
    # encoder has drifted, which turns every beam by the drift angle.
    drift_rad = 5e-4
    at_calibration = error_with(encoder_offset_rad=single(1, 8e-4))
    drift = error_with(encoder_offset_rad=single(3, drift_rad))
    now = error_with(
        encoder_offset_rad=at_calibration.encoder_offset_rad + drift.encoder_offset_rad
    )
    joints_rad = node_plan.joints_rad
    calibration = calibrate_path(arm, at_calibration, joints_rad)

    residual = residual_pose_error(
        kinematic_pose_error(arm, now, joints_rad), calibration
    )

    drift_only = kinematic_pose_error(arm, drift, joints_rad)
    assert_rotations_close(
        np.linalg.norm(drift_only.rotation_rad, axis=1),
        np.full(len(joints_rad), drift_rad),
    )
    # What is left is the drift, up to a second-order cross term of about
    # 8e-4 rad times 5e-4 rad, which moves the source by that angle times its
    # 0.6 m distance from the forearm axis: about 2.4e-4 mm.
    np.testing.assert_allclose(
        residual.rotation_rad, drift_only.rotation_rad, rtol=0.0, atol=1e-6
    )
    np.testing.assert_allclose(
        residual.translation_mm, drift_only.translation_mm, rtol=0.0, atol=1e-3
    )
