"""Independent check and property-based tests of the forward kinematics.

The reference in this module is written from the documented modified
Denavit-Hartenberg convention alone and shares no code with the implementation
under test. It places every link frame at the zero joint vector by chaining
elementary motions, reads each joint's screw axis in the room frame from those
frames, and moves the frames with the ordered product of the matrix
exponentials of the joint twists, each taken about a point of its joint axis.
Lengths in mm, angles in rad.
"""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from radotester.kinematics.forward import (
    forward_kinematics,
    joint_transforms,
    link_transforms,
)
from radotester.kinematics.model import JOINT_COUNT, RobotModel
from radotester.transforms import FloatArray

# Agreement demanded between the reference and the implementation, and between
# any two routes to the same pose: position in mm, rotation-matrix entries
# dimensionless. Both sides run in float64 (relative round-off 2.2e-16) through
# about ten chained 4x4 products, with lever arms of a few metres on the shipped
# arm and up to about 25 m on the arbitrary arms drawn below, so honest
# disagreement stays near 1e-11 mm and 1e-14. The largest seen was 4.9e-11 mm
# and 1.8e-14, over 20000 cases each on the shipped arm, on perturbed arms and
# on arbitrary arms drawn uniformly within the bounds below, with SciPy 1.17.1
# and with SciPy 1.18.1 alike. The limits stand some 20 and 55 times clear of
# that. On the other side, a convention mistake (order of the elementary
# motions, sign of a twist, an angle or an offset) moved the tool by at least
# 190 mm in every case tried, a link-length change of 1e-6 mm is already a
# thousand times the position limit, and the inverse kinematics of this project
# converges to 1e-6 mm.
POSITION_TOLERANCE_MM = 1e-9
ROTATION_TOLERANCE = 1e-12

# Bounds of the perturbations applied to the shipped arm. They are far wider
# than a calibration error, so the comparison does not lean on the perturbation
# being small.
MAX_LENGTH_PERTURBATION_MM = 20.0
MAX_ANGLE_PERTURBATION_RAD = float(np.deg2rad(5.0))

# Bounds of the arbitrary arms: any twist and offset, link lengths and frame
# translations up to this size.
MAX_LINK_LENGTH_MM = 2000.0

# Leading batch shape used to compare batched calls with row-by-row calls.
BATCH_SHAPE = (2, 3)

FULL_TURN_RAD = 2.0 * np.pi
FIRST_WRIST_JOINT = 3

UNIT_AXES = {
    "x": np.array([1.0, 0.0, 0.0]),
    "y": np.array([0.0, 1.0, 0.0]),
    "z": np.array([0.0, 0.0, 1.0]),
}


# --- Independent reference: product of exponentials -------------------------------


def rotation_about(axis: str, angle_rad: float) -> FloatArray:
    """Return the 4x4 transform that turns by ``angle_rad`` about a named axis."""
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_rotvec(angle_rad * UNIT_AXES[axis]).as_matrix()
    return transform


def translation_along(axis: str, distance_mm: float) -> FloatArray:
    """Return the 4x4 transform that shifts by ``distance_mm`` along a named axis."""
    transform = np.eye(4)
    transform[:3, 3] = distance_mm * UNIT_AXES[axis]
    return transform


def link_step(
    alpha_rad: float, a_mm: float, theta_rad: float, d_mm: float
) -> FloatArray:
    """Return the pose of link frame i in link frame i-1 from its four parameters."""
    return (
        rotation_about("x", alpha_rad)
        @ translation_along("x", a_mm)
        @ rotation_about("z", theta_rad)
        @ translation_along("z", d_mm)
    )


def zero_link_poses(model: RobotModel) -> FloatArray:
    """Return ``T_room_link`` of links 1..6 at the zero joint vector, (6, 4, 4), mm."""
    T_room_link = np.array(model.T_room_base)
    poses = []
    for alpha_rad, a_mm, offset_rad, d_mm in zip(
        model.alpha_rad, model.a_mm, model.theta_offset_rad, model.d_mm, strict=True
    ):
        T_room_link = T_room_link @ link_step(alpha_rad, a_mm, offset_rad, d_mm)
        poses.append(T_room_link)
    return np.array(poses)


def twist_matrix(axis: FloatArray, point_mm: FloatArray) -> FloatArray:
    """Return the 4x4 twist of a unit-rate turn about a line in the room frame.

    Parameters
    ----------
    axis
        Unit direction of the line, shape (3,).
    point_mm
        Any point on the line in mm, shape (3,).
    """
    x, y, z = axis
    twist = np.zeros((4, 4))
    twist[:3, :3] = [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]]
    twist[:3, 3] = np.cross(point_mm, axis)
    return twist


def twist_exponential(
    axis: FloatArray, point_mm: FloatArray, angle_rad: float
) -> FloatArray:
    """Return the 4x4 motion of a turn by ``angle_rad`` about a line in the room frame.

    This is the matrix exponential of ``twist_matrix(axis, point_mm) * angle_rad``.
    It is taken about the given point: the line is shifted to pass through the
    origin, the exponential is taken there, and the line is shifted back. Taken
    directly, the twist of a line metres from the origin holds entries of
    thousands of mm beside entries of size one, and SciPy 1.17.1 returns the
    exponential of such a matrix less exactly: over 20000 arbitrary arms the
    reference then disagreed with the implementation by up to 3.1e-9 mm, against
    2.5e-11 mm with SciPy 1.18.1.

    Parameters
    ----------
    axis
        Unit direction of the line, shape (3,).
    point_mm
        Any point on the line in mm, shape (3,).
    angle_rad
        Angle of the turn in rad.
    """
    to_point = np.eye(4)
    to_point[:3, 3] = point_mm
    from_point = np.eye(4)
    from_point[:3, 3] = -point_mm
    turn_at_origin: FloatArray = expm(twist_matrix(axis, np.zeros(3)) * angle_rad)
    return to_point @ turn_at_origin @ from_point


def reference_link_poses(model: RobotModel, joints_rad: FloatArray) -> FloatArray:
    """Return ``T_room_link`` of links 1..6 for one joint vector, (6, 4, 4), mm.

    Joint i turns about the z axis of link frame i, so its screw axis in the
    room frame is the z axis of that frame at the zero joint vector.
    """
    T_room_moved = np.eye(4)
    poses = []
    for T_room_link_zero, angle_rad in zip(
        zero_link_poses(model), joints_rad, strict=True
    ):
        T_room_moved = T_room_moved @ twist_exponential(
            T_room_link_zero[:3, 2], T_room_link_zero[:3, 3], angle_rad
        )
        poses.append(T_room_moved @ T_room_link_zero)
    return np.array(poses)


def reference_tool_pose(model: RobotModel, joints_rad: FloatArray) -> FloatArray:
    """Return ``T_room_tool`` for one joint vector, shape (4, 4), mm."""
    T_room_flange: FloatArray = reference_link_poses(model, joints_rad)[-1]
    return T_room_flange @ model.T_flange_tool


# --- Strategies and helpers -------------------------------------------------------


def joint_fractions(*batch_shape: int) -> st.SearchStrategy[FloatArray]:
    """Draw joint positions as fractions of the joint range, (*batch_shape, 6)."""
    shape = (*batch_shape, JOINT_COUNT)
    return hnp.arrays(np.float64, shape, elements=st.floats(0.0, 1.0))


def per_joint(bound: float) -> st.SearchStrategy[FloatArray]:
    """Draw one value per joint, each within ``bound`` of zero, shape (6,)."""
    return hnp.arrays(np.float64, (JOINT_COUNT,), elements=st.floats(-bound, bound))


# One unit offset per DH parameter and joint: rows are alpha, a, d, theta offset.
UNIT_PERTURBATIONS = hnp.arrays(
    np.float64, (4, JOINT_COUNT), elements=st.floats(-1.0, 1.0)
)


def triples(bound: float) -> st.SearchStrategy[FloatArray]:
    """Draw vectors of shape (3,) whose components lie within ``bound``."""
    return hnp.arrays(np.float64, (3,), elements=st.floats(-bound, bound))


@st.composite
def rigid_poses(draw: st.DrawFn) -> FloatArray:
    """Draw 4x4 rigid transforms with translations up to the link-length bound."""
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_rotvec(draw(triples(np.pi))).as_matrix()
    transform[:3, 3] = draw(triples(MAX_LINK_LENGTH_MM))
    return transform


@st.composite
def arbitrary_arms(draw: st.DrawFn) -> RobotModel:
    """Draw 6R arms with arbitrary DH tables, base poses and tool poses."""
    return RobotModel(
        alpha_rad=draw(per_joint(np.pi)),
        a_mm=draw(per_joint(MAX_LINK_LENGTH_MM)),
        d_mm=draw(per_joint(MAX_LINK_LENGTH_MM)),
        theta_offset_rad=draw(per_joint(np.pi)),
        joint_lower_rad=np.full(JOINT_COUNT, -np.pi),
        joint_upper_rad=np.full(JOINT_COUNT, np.pi),
        T_room_base=draw(rigid_poses()),
        T_flange_tool=draw(rigid_poses()),
    )


def joints_within_limits(arm: RobotModel, fractions: FloatArray) -> FloatArray:
    """Return joint angles in rad at the given fractions of each joint's range."""
    span_rad = arm.joint_upper_rad - arm.joint_lower_rad
    joints_rad: FloatArray = arm.joint_lower_rad + fractions * span_rad
    return joints_rad


def perturbed_arm(arm: RobotModel, unit_offsets: FloatArray) -> RobotModel:
    """Return ``arm`` with every DH parameter shifted by a bounded offset.

    Parameters
    ----------
    arm
        Nominal arm.
    unit_offsets
        Offsets in units of the perturbation bounds, shape (4, 6): rows are
        alpha, a, d and theta offset.
    """
    return replace(
        arm,
        alpha_rad=arm.alpha_rad + MAX_ANGLE_PERTURBATION_RAD * unit_offsets[0],
        a_mm=arm.a_mm + MAX_LENGTH_PERTURBATION_MM * unit_offsets[1],
        d_mm=arm.d_mm + MAX_LENGTH_PERTURBATION_MM * unit_offsets[2],
        theta_offset_rad=arm.theta_offset_rad
        + MAX_ANGLE_PERTURBATION_RAD * unit_offsets[3],
    )


def pose_from_axes(
    x_axis: list[float],
    y_axis: list[float],
    z_axis: list[float],
    origin_mm: list[float],
) -> FloatArray:
    """Return the 4x4 pose of a frame from its axes and origin in the parent."""
    pose = np.eye(4)
    pose[:3, :] = np.column_stack([x_axis, y_axis, z_axis, origin_mm])
    return pose


def assert_poses_close(actual: FloatArray, expected: FloatArray) -> None:
    """Assert that two poses agree in rotation, position and bottom row.

    The bottom rows are compared within the rotation tolerance and not for
    equality, because the reference pose comes out of a matrix exponential,
    whose bottom row is only as exact as the library returns it: exact in every
    case seen with SciPy 1.17.1 and 1.18.1 as ``twist_exponential`` takes it,
    off by up to 1.4e-12 with SciPy 1.17.1 when it was taken of the whole
    twist. That the package's own bottom row is exactly (0, 0, 0, 1) is
    asserted with ``assert_exact_bottom_rows``, for single and for batched
    calls of all three functions.
    """
    np.testing.assert_allclose(
        actual[..., :3, :3], expected[..., :3, :3], rtol=0.0, atol=ROTATION_TOLERANCE
    )
    np.testing.assert_allclose(
        actual[..., :3, 3], expected[..., :3, 3], rtol=0.0, atol=POSITION_TOLERANCE_MM
    )
    np.testing.assert_allclose(
        actual[..., 3, :], expected[..., 3, :], rtol=0.0, atol=ROTATION_TOLERANCE
    )


def assert_exact_bottom_rows(poses: FloatArray) -> None:
    """Assert that the bottom row of every pose is exactly (0, 0, 0, 1)."""
    bottom_rows = poses[..., 3, :]
    np.testing.assert_array_equal(
        bottom_rows, np.broadcast_to([0.0, 0.0, 0.0, 1.0], bottom_rows.shape)
    )


# --- Independent numeric check ----------------------------------------------------


@given(fractions=joint_fractions())
def test_tool_pose_matches_reference_on_the_shipped_arm(
    arm: RobotModel, fractions: FloatArray
) -> None:
    joints_rad = joints_within_limits(arm, fractions)
    assert_poses_close(
        forward_kinematics(arm, joints_rad), reference_tool_pose(arm, joints_rad)
    )


@given(fractions=joint_fractions(), unit_offsets=UNIT_PERTURBATIONS)
def test_tool_pose_matches_reference_on_perturbed_arms(
    arm: RobotModel, fractions: FloatArray, unit_offsets: FloatArray
) -> None:
    perturbed = perturbed_arm(arm, unit_offsets)
    joints_rad = joints_within_limits(arm, fractions)
    assert_poses_close(
        forward_kinematics(perturbed, joints_rad),
        reference_tool_pose(perturbed, joints_rad),
    )


@given(model=arbitrary_arms(), joints_rad=per_joint(np.pi))
def test_tool_pose_matches_reference_on_arbitrary_arms(
    model: RobotModel, joints_rad: FloatArray
) -> None:
    assert_poses_close(
        forward_kinematics(model, joints_rad), reference_tool_pose(model, joints_rad)
    )


@given(model=arbitrary_arms(), joints_rad=per_joint(np.pi))
def test_every_link_pose_matches_reference(
    model: RobotModel, joints_rad: FloatArray
) -> None:
    assert_poses_close(
        link_transforms(model, joints_rad), reference_link_poses(model, joints_rad)
    )


@given(model=arbitrary_arms(), joints_rad=per_joint(np.pi))
def test_joint_transforms_follow_the_documented_convention(
    model: RobotModel, joints_rad: FloatArray
) -> None:
    theta_rad = joints_rad + model.theta_offset_rad
    expected = np.array(
        [
            link_step(*parameters)
            for parameters in zip(
                model.alpha_rad, model.a_mm, theta_rad, model.d_mm, strict=True
            )
        ]
    )
    assert_poses_close(joint_transforms(model, joints_rad), expected)


# --- Hand-derived anchors ---------------------------------------------------------

# Poses of the shipped arm worked out on paper from configs/robot.yaml; they must
# be derived again if that file changes.
#
# Base frame: its origin is at room (0, 1400, -1000) and it is the room frame
# turned by -90 deg about z, which puts base +x along room -y and base +y along
# room +x. A base-frame point (x, y, z) therefore sits at room
# (y, 1400 - x, z - 1000) and a base-frame direction (x, y, z) is the room
# direction (y, -x, z). Base +x looks along room -y, toward the target.
#
# All joints at zero, in base-frame coordinates:
#   link 1 origin (0, 0, 650): up the column by d = 650.
#   link 2 origin (300, 0, 650): shoulder set forward by a = 300; its joint
#     axis is base +y, and the -90 deg offset stands the upper arm upright.
#   link 3 origin (300, 0, 1800): up the upper arm by a = 1150; axis base +y.
#   link 4 origin (1500, 0, 1900): up by a = 100, then forward along the
#     forearm by d = 1200. Link 5 has the same origin (the wrist centre) and
#     its joint axis is base +y.
#   link 6 origin (1750, 0, 1900): forward by d = 250. The flange axes are
#     x up (0, 0, 1), y (0, -1, 0) and z forward (1, 0, 0).
#   source: 250 along flange x and 300 along flange z from the flange origin,
#     which is (2050, 0, 2150). The tool frame is the flange frame turned 90 deg
#     about flange y, so tool x is minus flange z, (-1, 0, 0), tool y is
#     (0, -1, 0) and the beam axis, tool z, is flange x: straight up.
#   In the room: source (0, 1400 - 2050, 2150 - 1000) = (0, -650, 1150); tool
#     x, y, z along room +y, -x, +z.
#
# Joint 1 at +90 deg: the whole arm turns a quarter turn about the base column,
# base (x, y, z) -> (-y, x, z). Source base (0, 2050, 2150), room
# (2050, 1400, 1150); tool x, y, z become base (0, -1, 0), (1, 0, 0), (0, 0, 1),
# which are room -x, -y, +z.
#
# Joint 3 at -90 deg: everything past the elbow turns about the line through
# (300, 0, 1800) along base +y; a -90 deg turn about +y sends an offset
# (x, y, z) to (-z, y, x). The source offset from the elbow (1750, 0, 350)
# becomes (-350, 0, 1750): source base (-50, 0, 3550), room (0, 1450, 2550).
# Tool x, y, z become base (0, 0, -1), (0, -1, 0), (-1, 0, 0), which are room
# -z, -x, +y.
#
# Joint 5 at +90 deg: the hand turns about the line through the wrist centre
# (1500, 0, 1900) along base +y; a +90 deg turn about +y sends an offset
# (x, y, z) to (z, y, -x). The source offset from the wrist centre
# (550, 0, 250) becomes (250, 0, -550): source base (1750, 0, 1350), room
# (0, -350, 350). Tool x, y, z become base (0, 0, 1), (0, -1, 0), (1, 0, 0),
# which are room +z, -x, -y: the beam points along room -y.
ANCHORS = [
    pytest.param(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        pose_from_axes([0, 1, 0], [-1, 0, 0], [0, 0, 1], [0, -650, 1150]),
        id="all-joints-zero",
    ),
    pytest.param(
        [90.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        pose_from_axes([-1, 0, 0], [0, -1, 0], [0, 0, 1], [2050, 1400, 1150]),
        id="joint-1-quarter-turn",
    ),
    pytest.param(
        [0.0, 0.0, -90.0, 0.0, 0.0, 0.0],
        pose_from_axes([0, 0, -1], [-1, 0, 0], [0, 1, 0], [0, 1450, 2550]),
        id="elbow-straightened",
    ),
    pytest.param(
        [0.0, 0.0, 0.0, 0.0, 90.0, 0.0],
        pose_from_axes([0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, -350, 350]),
        id="wrist-bent",
    ),
]


@pytest.mark.parametrize(("joints_deg", "T_room_tool"), ANCHORS)
def test_tool_pose_matches_hand_derived_anchor(
    arm: RobotModel, joints_deg: list[float], T_room_tool: FloatArray
) -> None:
    joints_rad = np.deg2rad(joints_deg)
    assert_poses_close(forward_kinematics(arm, joints_rad), T_room_tool)
    assert_poses_close(reference_tool_pose(arm, joints_rad), T_room_tool)


def test_link_origins_at_zero_match_hand_derivation(arm: RobotModel) -> None:
    # Link origins of the derivation above, moved from base to room coordinates
    # with (x, y, z) -> (y, 1400 - x, z - 1000).
    origins_room_mm = np.array(
        [
            [0.0, 1400.0, -350.0],
            [0.0, 1100.0, -350.0],
            [0.0, 1100.0, 800.0],
            [0.0, -100.0, 900.0],
            [0.0, -100.0, 900.0],
            [0.0, -350.0, 900.0],
        ]
    )
    np.testing.assert_allclose(
        link_transforms(arm, np.zeros(JOINT_COUNT))[:, :3, 3],
        origins_room_mm,
        rtol=0.0,
        atol=POSITION_TOLERANCE_MM,
    )


# --- Properties of the forward kinematics -----------------------------------------


@given(fractions=joint_fractions(*BATCH_SHAPE))
def test_batched_call_equals_row_by_row_calls(
    arm: RobotModel, fractions: FloatArray
) -> None:
    joints_rad = joints_within_limits(arm, fractions)
    steps = joint_transforms(arm, joints_rad)
    links = link_transforms(arm, joints_rad)
    tools = forward_kinematics(arm, joints_rad)
    assert steps.shape == (*BATCH_SHAPE, JOINT_COUNT, 4, 4)
    assert links.shape == (*BATCH_SHAPE, JOINT_COUNT, 4, 4)
    assert tools.shape == (*BATCH_SHAPE, 4, 4)
    for poses in (steps, links, tools):
        assert_exact_bottom_rows(poses)
    for index in np.ndindex(*BATCH_SHAPE):
        assert_poses_close(steps[index], joint_transforms(arm, joints_rad[index]))
        assert_poses_close(links[index], link_transforms(arm, joints_rad[index]))
        assert_poses_close(tools[index], forward_kinematics(arm, joints_rad[index]))


@given(model=arbitrary_arms(), joints_rad=per_joint(FULL_TURN_RAD))
def test_every_pose_is_a_proper_rigid_transform(
    model: RobotModel, joints_rad: FloatArray
) -> None:
    poses_room = np.concatenate(
        [
            link_transforms(model, joints_rad),
            forward_kinematics(model, joints_rad)[np.newaxis],
        ]
    )
    rotations = poses_room[:, :3, :3]
    np.testing.assert_allclose(
        np.swapaxes(rotations, -1, -2) @ rotations,
        np.broadcast_to(np.eye(3), rotations.shape),
        rtol=0.0,
        atol=ROTATION_TOLERANCE,
    )
    np.testing.assert_allclose(
        np.linalg.det(rotations), 1.0, rtol=0.0, atol=ROTATION_TOLERANCE
    )
    assert_exact_bottom_rows(poses_room)
    assert_exact_bottom_rows(joint_transforms(model, joints_rad))


@given(model=arbitrary_arms(), joints_rad=per_joint(np.pi))
def test_tool_pose_is_the_flange_pose_times_the_tool_mount(
    model: RobotModel, joints_rad: FloatArray
) -> None:
    T_room_flange = link_transforms(model, joints_rad)[..., -1, :, :]
    assert_poses_close(
        forward_kinematics(model, joints_rad), T_room_flange @ model.T_flange_tool
    )


@given(fractions=joint_fractions(), turn_rad=st.floats(-np.pi, np.pi))
def test_joint_one_turns_the_tool_pose_about_the_base_vertical(
    arm: RobotModel, fractions: FloatArray, turn_rad: float
) -> None:
    # Holds because the first joint axis of the shipped arm is the base z axis.
    assert arm.alpha_rad[0] == 0.0
    assert arm.a_mm[0] == 0.0
    joints_rad = joints_within_limits(arm, fractions)
    turned_rad = joints_rad + turn_rad * np.eye(JOINT_COUNT)[0]
    T_room_base = np.array(arm.T_room_base)
    turn_in_room = (
        T_room_base @ rotation_about("z", turn_rad) @ np.linalg.inv(T_room_base)
    )
    assert_poses_close(
        forward_kinematics(arm, turned_rad),
        turn_in_room @ forward_kinematics(arm, joints_rad),
    )


@pytest.mark.parametrize("joint", range(JOINT_COUNT))
@given(fractions=joint_fractions(), turns=st.sampled_from([-2, -1, 1, 2]))
def test_tool_pose_is_periodic_in_every_joint(
    arm: RobotModel, joint: int, fractions: FloatArray, turns: int
) -> None:
    joints_rad = joints_within_limits(arm, fractions)
    shifted_rad = joints_rad + turns * FULL_TURN_RAD * np.eye(JOINT_COUNT)[joint]
    assert_poses_close(
        forward_kinematics(arm, shifted_rad), forward_kinematics(arm, joints_rad)
    )


@given(model=arbitrary_arms(), joints_rad=per_joint(np.pi))
def test_neighbouring_link_origins_keep_their_design_distance(
    model: RobotModel, joints_rad: FloatArray
) -> None:
    # Link i is set off from link i-1 by a along one axis and d along another
    # at right angles to it, whatever the joint angles.
    base_origin_mm = model.T_room_base[np.newaxis, :3, 3]
    link_origins_mm = link_transforms(model, joints_rad)[:, :3, 3]
    origins_mm = np.concatenate([base_origin_mm, link_origins_mm])
    spacing_mm = np.linalg.norm(np.diff(origins_mm, axis=0), axis=1)
    np.testing.assert_allclose(
        spacing_mm,
        np.hypot(model.a_mm, model.d_mm),
        rtol=0.0,
        atol=POSITION_TOLERANCE_MM,
    )


@given(fractions=joint_fractions(), wrist_fractions=joint_fractions())
def test_wrist_joints_leave_the_wrist_centre_in_place(
    arm: RobotModel, fractions: FloatArray, wrist_fractions: FloatArray
) -> None:
    # Holds because joints 4 and 5 of the shipped arm meet in one point.
    assert arm.a_mm[4] == 0.0
    assert arm.d_mm[4] == 0.0
    joints_rad = joints_within_limits(arm, fractions)
    moved_rad = joints_rad.copy()
    moved_rad[FIRST_WRIST_JOINT:] = joints_within_limits(arm, wrist_fractions)[
        FIRST_WRIST_JOINT:
    ]
    wrist_links = slice(FIRST_WRIST_JOINT, FIRST_WRIST_JOINT + 2)
    np.testing.assert_allclose(
        link_transforms(arm, moved_rad)[wrist_links, :3, 3],
        link_transforms(arm, joints_rad)[wrist_links, :3, 3],
        rtol=0.0,
        atol=POSITION_TOLERANCE_MM,
    )


@given(fractions=joint_fractions())
def test_forward_kinematics_leaves_its_input_unchanged(
    arm: RobotModel, fractions: FloatArray
) -> None:
    joints_rad = joints_within_limits(arm, fractions)
    before_rad = joints_rad.copy()
    forward_kinematics(arm, joints_rad)
    np.testing.assert_array_equal(joints_rad, before_rad)


# --- Rejected input ---------------------------------------------------------------

Kinematics = Callable[[RobotModel, FloatArray], FloatArray]


@pytest.mark.parametrize(
    "function", [joint_transforms, link_transforms, forward_kinematics]
)
@pytest.mark.parametrize("shape", [(), (1,), (5,), (7,), (2, 7), (6, 1)])
def test_joint_arrays_of_the_wrong_width_are_rejected(
    arm: RobotModel, function: Kinematics, shape: tuple[int, ...]
) -> None:
    # A scalar or a single angle would otherwise broadcast against the six
    # table rows and pass silently as "every joint at this angle".
    with pytest.raises(ValueError, match="last axis") as raised:
        function(arm, np.zeros(shape))
    assert str(raised.value) == (
        f"joint angles need a last axis of {JOINT_COUNT}, got shape {shape}"
    )
