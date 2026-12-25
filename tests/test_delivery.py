"""The delivery chain, checked against hand-built beams.

Lengths in mm, angles in rad. Every comparison states its absolute tolerance
and switches the relative one off.
"""

from dataclasses import replace

import numpy as np
import pytest

from radotester.delivery import (
    BeamAxis,
    arm_pose_error,
    axis_miss_mm,
    fixed_beams,
    tracked_beams,
)
from radotester.errors.imaging import (
    ImagingError,
    LocalizationNoise,
    draw_localization_noise,
)
from radotester.errors.kinematic import KinematicError, perturbed_model
from radotester.errors.state import MachineState
from radotester.kinematics.forward import forward_kinematics
from radotester.nodes.nodeset import node_tool_poses
from radotester.nodes.planning import NodePlan
from radotester.room import Room
from radotester.transforms import FloatArray, make_transform, rotation_from_vector

# Round-off of source positions a few metres from the arm base, of unit
# vectors and of rotation vectors.
ROUND_OFF_MM = 1e-9
ROUND_OFF = 1e-12

SEED = 20243

# A phantom set up 3 to 5 mm and some 2 to 3 degrees per axis off its plan.
TARGET_SHIFT_MM = np.array([3.0, -4.0, 5.0])
TARGET_TURN_RAD = np.deg2rad([2.0, -3.0, 2.5])

# An arm with a fault of every kind but the tool's, of plausible size: joint
# readings off by up to 0.5 mrad, links by tenths of a millimetre and of a
# milliradian.
ARM_ERROR = replace(
    KinematicError.none(),
    encoder_offset_rad=np.array([4e-4, -3e-4, 5e-4, -2e-4, 3e-4, -4e-4]),
    link_length_delta_mm=np.array([0.2, -0.1, 0.3, 0.1, -0.2, 0.1]),
    link_twist_delta_rad=np.array([1e-4, -2e-4, 1e-4, 2e-4, -1e-4, 1e-4]),
    link_offset_delta_mm=np.array([-0.1, 0.2, 0.1, -0.3, 0.2, -0.1]),
)

TOOL_OFFSET_MM = np.array([0.5, -0.3, 0.8])
TOOL_TILT_RAD = np.array([1.5e-3, -1.0e-3])

# A second tool error, whose miss is worked out by hand in its test.
SMALL_TOOL_OFFSET_MM = np.array([0.4, -0.3, 0.5])
SMALL_TOOL_TILT_RAD = np.array([0.8e-3, -0.6e-3])

# The same miss at every node, to the round-off of poses a few metres from
# the arm base (measured spread over the nodes: 2e-12 mm).
SAME_MISS_TOL_MM = 1e-6


def true_target() -> FloatArray:
    """Return the pose in the room of the displaced and rotated phantom."""
    return make_transform(rotation_from_vector(TARGET_TURN_RAD), TARGET_SHIFT_MM)


def scaled(error: KinematicError, factor: float) -> KinematicError:
    """Return ``error`` with every one of its quantities multiplied by ``factor``."""
    return KinematicError(
        error.encoder_offset_rad * factor,
        error.link_length_delta_mm * factor,
        error.link_twist_delta_rad * factor,
        error.link_offset_delta_mm * factor,
        error.tool_offset_mm * factor,
        error.tool_tilt_rad * factor,
    )


def with_tool_error(error: KinematicError) -> KinematicError:
    return replace(error, tool_offset_mm=TOOL_OFFSET_MM, tool_tilt_rad=TOOL_TILT_RAD)


def state_of(
    arm: KinematicError, arm_at_calibration: KinematicError | None
) -> MachineState:
    return MachineState(arm, arm_at_calibration, ImagingError.none(2))


def silence(count: int) -> LocalizationNoise:
    """Return noise draws that are all zero for ``count`` acquisitions."""
    return LocalizationNoise(
        np.zeros((count, 2, 4, 2)), np.zeros((count, 3)), np.zeros((count, 3))
    )


def assert_same_poses(actual: FloatArray, expected: FloatArray) -> None:
    assert actual.shape == expected.shape
    np.testing.assert_allclose(
        actual[..., :3, 3], expected[..., :3, 3], rtol=0.0, atol=ROUND_OFF_MM
    )
    np.testing.assert_allclose(
        actual[..., :3, :3], expected[..., :3, :3], rtol=0.0, atol=ROUND_OFF
    )
    assert np.array_equal(actual[..., 3, :], expected[..., 3, :])


@pytest.fixture(scope="module")
def T_room_tool(room: Room) -> FloatArray:
    """Return the nominal tool pose of every node, shape (n, 4, 4), mm."""
    return forward_kinematics(room.arm, room.plan.joints_rad)


@pytest.fixture(scope="module")
def noise(room: Room) -> LocalizationNoise:
    """Return noise draws for one acquisition per node of the shipped plan."""
    return draw_localization_noise(
        np.random.default_rng(SEED), room.imaging, len(room.nodes)
    )


# --- Image-guided delivery --------------------------------------------------------


def test_an_error_free_machine_follows_the_phantom(
    room: Room, T_room_tool: FloatArray, noise: LocalizationNoise
) -> None:
    # The phantom is displaced and rotated, yet every beam meets it as
    # planned: in the frame of the true target the sources are the nominal
    # tool poses. The noise draws are not zero; the standard deviations are.
    T_target_source = tracked_beams(room, MachineState.nominal(2), true_target(), noise)

    assert len(T_room_tool) > 100
    assert_same_poses(T_target_source, T_room_tool)


def test_a_registration_bias_displaces_every_source_by_the_bias_seen_from_the_target(
    room: Room, T_room_tool: FloatArray, noise: LocalizationNoise
) -> None:
    # The estimate is b off in the room, so every beam is aimed b off; seen
    # from the rotated target that is R_true^T b, and no beam is turned.
    bias_mm = np.array([0.6, -0.9, 0.4])
    imaging = replace(ImagingError.none(2), registration_bias_mm=bias_mm)
    state = replace(MachineState.nominal(2), imaging=imaging)
    rotation_true = rotation_from_vector(TARGET_TURN_RAD)
    expected = T_room_tool.copy()
    expected[:, :3, 3] += rotation_true.T @ bias_mm

    T_target_source = tracked_beams(room, state, true_target(), noise)

    assert_same_poses(T_target_source, expected)


def test_each_node_is_localised_afresh_with_its_own_acquisition(
    room: Room, T_room_tool: FloatArray, noise: LocalizationNoise
) -> None:
    # Registration noise on the position alone, phantom at its planned pose:
    # the source of node i is off by 0.25 mm times the i-th position draw.
    imaging = replace(ImagingError.none(2), registration_noise_mm=0.25)
    state = replace(MachineState.nominal(2), imaging=imaging)
    expected = T_room_tool.copy()
    expected[:, :3, 3] += 0.25 * noise.position

    T_target_source = tracked_beams(room, state, np.eye(4), noise)

    assert_same_poses(T_target_source, expected)


def test_tracked_beams_carry_the_arm_error_of_the_radiation_axis(
    room: Room, noise: LocalizationNoise
) -> None:
    # A phantom shifted without being turned: following it shifts every beam
    # alike, so in its frame the beams are those of a delivery that is not
    # image guided.
    state = state_of(with_tool_error(ARM_ERROR), None)
    shifted = make_transform(np.eye(3), TARGET_SHIFT_MM)

    T_target_source = tracked_beams(room, state, shifted, noise)

    assert_same_poses(T_target_source, fixed_beams(room, state, BeamAxis.RADIATION))


def test_tracked_beams_are_fixed_by_their_arguments(
    room: Room, noise: LocalizationNoise
) -> None:
    imaging = replace(
        ImagingError.none(2),
        pixel_noise_px=0.3,
        registration_noise_mm=0.2,
        registration_noise_rad=2e-3,
    )
    state = MachineState(with_tool_error(ARM_ERROR), ARM_ERROR, imaging)
    same_noise = LocalizationNoise(noise.detector, noise.position, noise.rotation)
    other_noise = draw_localization_noise(
        np.random.default_rng(SEED + 1), room.imaging, len(noise)
    )

    first = tracked_beams(room, state, true_target(), noise)
    second = tracked_beams(room, state, true_target(), same_noise)
    other = tracked_beams(room, state, true_target(), other_noise)

    assert first.tobytes() == second.tobytes()
    assert np.all(np.abs(first - other).max(axis=(1, 2)) > 1e-6)


@pytest.mark.parametrize("turn_deg", [1.0, 3.0, 5.0])
def test_a_tool_error_is_the_same_miss_at_every_node_however_the_phantom_lies(
    room: Room, T_room_tool: FloatArray, noise: LocalizationNoise, turn_deg: float
) -> None:
    # A perfect arm and perfect imaging follow the phantom exactly, so in the
    # frame of the phantom the real source frame of every node is its nominal
    # tool frame times one fixed transform, the tool error. The target centre
    # lies on the nominal axis at the source-to-target distance, 800 mm, so
    # the miss is the same at every node: the part of (0, 0, 800) - offset
    # across the tilted axis. To first order that is the offset across the
    # axis less 800 mm times the tilt, (0.4 - 0.48, -0.3 - 0.64) mm, 0.943 mm
    # long. Taken as a room-frame displacement at the planned orientation, as
    # it once was, the miss ran from 0.917 to 0.967 mm at 3 degrees.
    arm = replace(
        KinematicError.none(),
        tool_offset_mm=SMALL_TOOL_OFFSET_MM,
        tool_tilt_rad=SMALL_TOOL_TILT_RAD,
    )
    turn_rad = np.deg2rad(turn_deg) * np.array([0.6, -0.64, 0.48])
    T_room_target = make_transform(rotation_from_vector(turn_rad), TARGET_SHIFT_MM)
    tilt = rotation_from_vector(np.append(SMALL_TOOL_TILT_RAD, 0.0))
    aim_mm = np.array([0.0, 0.0, room.node_config.source_to_target_mm])
    expected_mm = float(np.linalg.norm((tilt.T @ (aim_mm - SMALL_TOOL_OFFSET_MM))[:2]))

    T_target_source = tracked_beams(room, state_of(arm, None), T_room_target, noise)

    miss_mm = np.linalg.norm(axis_miss_mm(T_target_source), axis=1)
    assert np.linalg.norm(turn_rad) == pytest.approx(np.deg2rad(turn_deg), abs=1e-12)
    assert expected_mm == pytest.approx(0.9430, rel=0.0, abs=5e-5)
    assert expected_mm == pytest.approx(np.hypot(0.08, 0.94), rel=0.0, abs=1e-3)
    assert np.ptp(miss_mm) < SAME_MISS_TOL_MM
    np.testing.assert_allclose(miss_mm, expected_mm, rtol=0.0, atol=SAME_MISS_TOL_MM)
    assert_same_poses(
        T_target_source,
        T_room_tool @ make_transform(tilt, SMALL_TOOL_OFFSET_MM),
    )


def test_a_calibrated_arm_error_leaves_the_tool_error_and_nothing_else(
    room: Room, T_room_tool: FloatArray, noise: LocalizationNoise
) -> None:
    # The arm error has not changed since the path was calibrated, so the
    # laser is back on its nominal axis and the source sits at the tool error
    # in every nominal tool frame, wherever the phantom is. No product of the
    # arm error and the tool error is left over.
    state = state_of(with_tool_error(ARM_ERROR), ARM_ERROR)
    T_tool_source = make_transform(
        rotation_from_vector(np.append(TOOL_TILT_RAD, 0.0)), TOOL_OFFSET_MM
    )

    for T_room_target in (np.eye(4), true_target()):
        T_target_source = tracked_beams(room, state, T_room_target, noise)

        assert_same_poses(T_target_source, T_room_tool @ T_tool_source)


@pytest.mark.parametrize(
    ("T_room_target", "message"),
    [
        (np.diag([1.01, 1.01, 1.01, 1.0]), "not orthonormal"),
        (np.diag([1.0, 1.0, -1.0, 1.0]), "determinant -1"),
        (np.diag([1.0, 1.0, 1.0, 2.0]), "last row"),
        (np.eye(3), "expected shape"),
        (np.eye(4)[np.newaxis], "expected shape"),
        (np.full((4, 4), np.nan), "must be finite"),
    ],
)
def test_tracked_beams_need_a_rigid_target_pose(
    room: Room, noise: LocalizationNoise, T_room_target: FloatArray, message: str
) -> None:
    with pytest.raises(ValueError, match=message) as raised:
        tracked_beams(room, MachineState.nominal(2), T_room_target, noise)

    assert str(raised.value).startswith("T_room_target: ")


def test_delivery_refuses_a_plan_with_a_node_out_of_reach(
    room: Room, noise: LocalizationNoise
) -> None:
    # Nodes 3 and 17 are flagged out of reach; their rows of joint angles
    # would be used as they are, on the node or not.
    reachable = room.plan.reachable.copy()
    reachable[[3, 17]] = False
    crippled = replace(room, plan=NodePlan(room.plan.joints_rad, reachable))
    state = MachineState.nominal(2)
    message = r"node\(s\) \[3, 17\] of the plan are not reachable"

    with pytest.raises(ValueError, match=message):
        arm_pose_error(crippled, state, BeamAxis.LASER)
    with pytest.raises(ValueError, match=message):
        fixed_beams(crippled, state, BeamAxis.RADIATION)
    with pytest.raises(ValueError, match=message):
        tracked_beams(crippled, state, np.eye(4), noise)


@pytest.mark.parametrize("change", [-1, 1])
def test_tracked_beams_need_one_acquisition_per_node(room: Room, change: int) -> None:
    count = len(room.nodes) + change

    with pytest.raises(ValueError, match="acquisitions") as raised:
        tracked_beams(room, MachineState.nominal(2), np.eye(4), silence(count))

    assert str(raised.value) == (
        f"noise holds {count} acquisitions, the plan has {len(room.nodes)} nodes"
    )


# --- The two axes and path calibration --------------------------------------------


@pytest.mark.parametrize("arm_at_calibration", [KinematicError.none(), None])
def test_a_tool_offset_displaces_the_radiation_source_in_its_own_tool_frame(
    room: Room, T_room_tool: FloatArray, arm_at_calibration: KinematicError | None
) -> None:
    arm = replace(KinematicError.none(), tool_offset_mm=TOOL_OFFSET_MM)
    state = state_of(arm, arm_at_calibration)
    expected = T_room_tool.copy()
    expected[:, :3, 3] += T_room_tool[:, :3, :3] @ TOOL_OFFSET_MM

    assert_same_poses(fixed_beams(room, state, BeamAxis.RADIATION), expected)
    assert_same_poses(
        tracked_beams(room, state, np.eye(4), silence(len(T_room_tool))), expected
    )


@pytest.mark.parametrize("arm_at_calibration", [KinematicError.none(), None])
def test_the_laser_shows_nothing_of_a_tool_error(
    room: Room, T_room_tool: FloatArray, arm_at_calibration: KinematicError | None
) -> None:
    state = state_of(with_tool_error(KinematicError.none()), arm_at_calibration)

    assert_same_poses(fixed_beams(room, state, BeamAxis.LASER), T_room_tool)


def test_the_laser_carries_every_arm_error(room: Room) -> None:
    # Never calibrated: the laser axis is the tool z axis of the real arm,
    # whatever the tool error.
    state = state_of(with_tool_error(ARM_ERROR), None)
    T_room_laser = forward_kinematics(
        perturbed_model(room.arm, ARM_ERROR), room.plan.joints_rad
    )

    assert_same_poses(fixed_beams(room, state, BeamAxis.LASER), T_room_laser)


def test_without_calibration_the_full_arm_error_remains(
    room: Room, T_room_tool: FloatArray
) -> None:
    state = state_of(with_tool_error(ARM_ERROR), None)
    T_room_source = forward_kinematics(
        perturbed_model(room.arm, with_tool_error(ARM_ERROR)), room.plan.joints_rad
    )

    T_target_source = fixed_beams(room, state, BeamAxis.RADIATION)

    assert_same_poses(T_target_source, T_room_source)
    moved_mm = np.linalg.norm(T_target_source[:, :3, 3] - T_room_tool[:, :3, 3], axis=1)
    assert np.all(moved_mm > 0.1)


@pytest.mark.parametrize("axis", list(BeamAxis))
def test_an_arm_error_unchanged_since_calibration_leaves_no_residual(
    room: Room, T_room_tool: FloatArray, axis: BeamAxis
) -> None:
    # The correction is the first-order one: the recorded pose error is
    # subtracted from the present one, component by component. For an arm
    # that has not changed the two are the same numbers, so the residual of
    # the model is exactly zero. (On a real machine it is zero to second
    # order only: the terms left out are of the size of the error squared.)
    state = state_of(ARM_ERROR, ARM_ERROR)

    residual = arm_pose_error(room, state, axis)

    assert residual.translation_mm.shape == (len(T_room_tool), 3)
    assert not np.any(residual.translation_mm)
    assert not np.any(residual.rotation_rad)
    assert_same_poses(fixed_beams(room, state, axis), T_room_tool)


def test_a_tool_error_present_at_calibration_is_not_removed(
    room: Room, T_room_tool: FloatArray
) -> None:
    # Calibration is done with the laser, which does not see the tool error:
    # the radiation source stays where the faulty tool puts it, at the pose
    # T_tool_source in every nominal tool frame.
    tool_error = with_tool_error(KinematicError.none())
    state = state_of(tool_error, tool_error)
    T_tool_source = make_transform(
        rotation_from_vector(np.append(TOOL_TILT_RAD, 0.0)), TOOL_OFFSET_MM
    )

    assert_same_poses(
        fixed_beams(room, state, BeamAxis.RADIATION), T_room_tool @ T_tool_source
    )
    assert_same_poses(fixed_beams(room, state, BeamAxis.LASER), T_room_tool)


def cross_term(room: Room, factor: float) -> tuple[FloatArray, FloatArray]:
    """Return what a calibrated arm error adds to the pose error of a tool error.

    The arm error and the tool error are both scaled by ``factor``. The result
    is the residual pose error of the radiation axis with the arm error
    calibrated, minus that of the same tool error on a perfect arm: a
    translation in mm and a rotation vector in rad per node, shape (n, 3).
    """
    arm = scaled(ARM_ERROR, factor)
    tool = scaled(with_tool_error(KinematicError.none()), factor)
    both = arm_pose_error(
        room,
        state_of(scaled(with_tool_error(ARM_ERROR), factor), arm),
        BeamAxis.RADIATION,
    )
    alone = arm_pose_error(room, state_of(tool, None), BeamAxis.RADIATION)
    return (
        both.translation_mm - alone.translation_mm,
        both.rotation_rad - alone.rotation_rad,
    )


def test_calibration_leaves_only_a_product_of_arm_and_tool_error(room: Room) -> None:
    # With the arm error a (rotation part r_i at node i) calibrated and a
    # tool error on top, the source sits at Exp(r_i) R_i offset from the
    # corrected tool origin instead of R_i offset: the residual differs from
    # the tool error's own by (Exp(r_i) - 1) R_i offset, at most
    # |r_i| |offset| in mm. The rotation vectors differ by half the cross
    # product of r_i and the tilt, to leading order, at most |r_i| |tilt|.
    # Both are products of the two errors, so halving both errors quarters
    # them.
    arm_turn_rad = np.linalg.norm(
        arm_pose_error(room, state_of(ARM_ERROR, None), BeamAxis.LASER).rotation_rad,
        axis=1,
    )

    shift_mm, turn_rad = cross_term(room, 1.0)
    half_shift_mm, half_turn_rad = cross_term(room, 0.5)

    shift_norm_mm = np.linalg.norm(shift_mm, axis=1)
    turn_norm_rad = np.linalg.norm(turn_rad, axis=1)
    assert np.all(shift_norm_mm <= arm_turn_rad * np.linalg.norm(TOOL_OFFSET_MM))
    assert np.all(turn_norm_rad <= arm_turn_rad * np.linalg.norm(TOOL_TILT_RAD))
    assert shift_norm_mm.max() > 1e-5
    np.testing.assert_allclose(
        shift_norm_mm.max() / np.linalg.norm(half_shift_mm, axis=1).max(),
        4.0,
        rtol=0.0,
        atol=0.05,
    )
    np.testing.assert_allclose(
        turn_norm_rad.max() / np.linalg.norm(half_turn_rad, axis=1).max(),
        4.0,
        rtol=0.0,
        atol=0.05,
    )


# --- Miss of the beam axis --------------------------------------------------------


def test_nominal_isocentric_beams_miss_the_target_centre_by_nothing(
    room: Room,
) -> None:
    miss_mm = axis_miss_mm(node_tool_poses(room.nodes))

    assert miss_mm.shape == (len(room.nodes), 2)
    np.testing.assert_allclose(miss_mm, 0.0, rtol=0.0, atol=ROUND_OFF_MM)


def test_a_beam_moved_sideways_misses_by_that_move_in_its_own_axes(
    room: Room,
) -> None:
    # Every isocentric beam is moved 1.5 mm along its own x axis, -0.7 mm
    # along its own y axis and 40 mm along its axis, which is no miss at all.
    T_target_source = node_tool_poses(room.nodes).copy()
    T_target_source[:, :3, 3] += T_target_source[:, :3, :3] @ [1.5, -0.7, 40.0]

    miss_mm = axis_miss_mm(T_target_source)

    np.testing.assert_allclose(
        miss_mm,
        np.tile([1.5, -0.7], (len(room.nodes), 1)),
        rtol=0.0,
        atol=ROUND_OFF_MM,
    )


def test_a_tilted_beam_misses_by_its_lever_arm_times_the_sine_of_the_tilt() -> None:
    # A source 800 mm below the target on the z axis, aimed up at it, then
    # tilted by 2 mrad about its own x axis: the beam leans toward -y and its
    # axis passes 800 sin(0.002) mm from the centre, on the -y side of the
    # tilted frame. A second source is off axis by (3, 4) mm and not tilted.
    tilted = make_transform(
        rotation_from_vector(np.array([0.002, 0.0, 0.0])), [0.0, 0.0, -800.0]
    )
    offset = make_transform(np.eye(3), [3.0, 4.0, -800.0])

    miss_mm = axis_miss_mm(np.stack([tilted, offset]))

    np.testing.assert_allclose(
        miss_mm,
        [[0.0, -800.0 * np.sin(0.002)], [3.0, 4.0]],
        rtol=0.0,
        atol=ROUND_OFF_MM,
    )


def test_the_shipped_plan_puts_every_beam_axis_on_the_target_centre(
    room: Room,
) -> None:
    # The planned postures reach their nodes to the tolerances of the inverse
    # kinematics, far inside a micrometre here.
    miss_mm = axis_miss_mm(fixed_beams(room, MachineState.nominal(2), BeamAxis.LASER))

    assert room.plan.reachable.all()
    assert np.abs(miss_mm).max() < 1e-3
