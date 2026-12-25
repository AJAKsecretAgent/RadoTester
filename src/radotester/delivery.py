"""The delivery chain: from the state of the machine to the beams really delivered.

Lengths in mm, angles in rad. A beam is the pose of its source frame, whose
origin is the source and whose +z axis is the beam axis, in the frame of the
true target: ``T_target_source``.

Two axes leave the tool. The radiation beam carries every error of the arm
and of the tool. The alignment laser, used to calibrate and to verify the
path, lies along the nominal tool z axis of the real arm: it carries every arm
error (encoder offsets, link lengths, twists and offsets) but not the tool
error (``tool_offset_mm``, ``tool_tilt_rad``), which is the pose of the
radiation source relative to that laser. Path calibration records the pose
error of the laser axis, so it never removes a tool error.
"""

from dataclasses import replace
from enum import StrEnum

import numpy as np

from radotester.errors.calibration import calibrate_path, residual_pose_error
from radotester.errors.imaging import LocalizationNoise, localize_with_noise
from radotester.errors.kinematic import (
    KinematicError,
    kinematic_pose_error,
    tool_source_transform,
)
from radotester.errors.state import MachineState
from radotester.kinematics.forward import forward_kinematics
from radotester.kinematics.pose_error import BeamPoseError, apply_pose_error
from radotester.room import Room
from radotester.transforms import FloatArray, frozen_transform, invert_transform


class BeamAxis(StrEnum):
    """Which of the two axes that leave the tool is meant."""

    RADIATION = "radiation"
    LASER = "laser"


def _without_tool_error(error: KinematicError) -> KinematicError:
    """Return ``error`` as the alignment laser sees it: with a perfect tool."""
    return replace(error, tool_offset_mm=np.zeros(3), tool_tilt_rad=np.zeros(2))


def _planned_joints_rad(room: Room) -> FloatArray:
    """Return the planned joint angles of every node, shape (n, 6), rad.

    Raises
    ------
    ValueError
        If a node of the plan is not reachable: its row holds the posture
        that came closest, which need not be on the node.
    """
    unreachable = np.flatnonzero(~room.plan.reachable)
    if unreachable.size:
        raise ValueError(
            f"node(s) {unreachable.tolist()} of the plan are not reachable: "
            "no beam can be delivered from them"
        )
    return room.plan.joints_rad


def arm_pose_error(room: Room, state: MachineState, axis: BeamAxis) -> BeamPoseError:
    """Return the pose error of ``axis`` at every node of the plan, room frame.

    This is the error of the arm as it is now, less the correction recorded
    when the path was calibrated, if it ever was. The radiation axis carries
    the tool error of ``state.arm``; the laser axis does not. The calibration
    record is the pose error of the laser axis of ``state.arm_at_calibration``,
    so a tool error present at calibration is not corrected.

    Returns
    -------
    One pose error per node of ``room.plan``, shape (n, 3) each, mm and rad.
    The correction is applied to first order in the error size, as
    ``radotester.errors.calibration.residual_pose_error`` states.

    Raises
    ------
    ValueError
        If a node of the plan is not reachable.
    """
    joints_rad = _planned_joints_rad(room)
    seen = state.arm if axis is BeamAxis.RADIATION else _without_tool_error(state.arm)
    current = kinematic_pose_error(room.arm, seen, joints_rad)
    if state.arm_at_calibration is None:
        return residual_pose_error(current, None)
    recorded = _without_tool_error(state.arm_at_calibration)
    return residual_pose_error(current, calibrate_path(room.arm, recorded, joints_rad))


def fixed_beams(room: Room, state: MachineState, axis: BeamAxis) -> FloatArray:
    """Return the beams of ``axis`` delivered without image guidance.

    The target is mechanically at its planned pose, the room frame, and the
    beams are not re-aimed: each is the nominal tool pose of its node
    displaced by the arm pose error of ``axis``.

    Returns
    -------
    ``T_target_source`` of every node of ``room.plan``, shape (n, 4, 4), mm;
    for the laser axis the source frame is that of the laser.

    Raises
    ------
    ValueError
        If a node of the plan is not reachable.
    """
    T_room_tool = forward_kinematics(room.arm, _planned_joints_rad(room))
    return apply_pose_error(T_room_tool, arm_pose_error(room, state, axis))


def tracked_beams(
    room: Room, state: MachineState, T_room_target: FloatArray, noise: LocalizationNoise
) -> FloatArray:
    """Return the radiation beams delivered under image guidance.

    Before each node the target is localised afresh by the imaging chain of
    ``state``. The planned beam of the node, which is its nominal tool pose
    relative to the planned target, is re-aimed to follow the estimate. The
    arm pose error of the laser axis at that node then displaces it, and the
    tool error of ``state.arm`` takes the laser axis to the radiation source.
    The result is fully determined by the arguments.

    Parameters
    ----------
    room
        The nominal installation and its node plan.
    state
        How the real machine differs from the nominal one.
    T_room_target
        True pose of the target frame in the room frame, a rigid transform
        of shape (4, 4), mm.
    noise
        Unit-variance draws for the localisations, one acquisition per node
        of ``room.plan``, in node order.

    Returns
    -------
    ``T_target_source`` of every node, shape (n, 4, 4), mm: the pose of each
    real radiation source frame in the frame of the true target.

    Raises
    ------
    ValueError
        If ``T_room_target`` is not a rigid transform as
        ``radotester.transforms.frozen_transform`` states, a node of the plan
        is not reachable, ``noise`` does not hold one acquisition per node,
        or the localisation fails as ``localize_with_noise`` states.

    Notes
    -----
    The tool error is applied as what it is, one fixed transform in the tool
    frame, so its part of the result is exact for any pose of the phantom.

    The arm error and its calibration record are taken at the planned posture
    of each node and applied in the room frame to the re-aimed pose; the
    change of posture that re-aiming needs is neglected. For a calibrated arm
    what is left out is about one to two times the uncorrected arm error (the
    calibration record plus the residual) times the rotation of the target in
    rad: roughly 0.1 to 0.2 mm per node, and 0.02 mm in the mean over the
    nodes, for a 3 mm raw arm error at 3 degrees. A pure shift of 5 mm leaves
    about 0.02 mm. The calibration correction itself is of first order and
    neglects 0.002 to 0.010 mm per node for raw arm misses of 1.4 to 4 mm.
    The result is therefore valid for target offsets of millimetres and
    rotations of a few degrees, and not beyond.
    """
    T_room_target = frozen_transform(T_room_target, "T_room_target")
    T_target_tool = forward_kinematics(room.arm, _planned_joints_rad(room))
    if len(noise) != len(T_target_tool):
        raise ValueError(
            f"noise holds {len(noise)} acquisitions, the plan has "
            f"{len(T_target_tool)} nodes"
        )
    T_room_target_estimate = localize_with_noise(
        room.imaging, T_room_target, state.imaging, noise
    )
    T_room_laser = apply_pose_error(
        T_room_target_estimate @ T_target_tool,
        arm_pose_error(room, state, BeamAxis.LASER),
    )
    T_room_source = T_room_laser @ tool_source_transform(state.arm)
    T_target_source: FloatArray = invert_transform(T_room_target) @ T_room_source
    return T_target_source


def axis_miss_mm(T_target_source: FloatArray) -> FloatArray:
    """Return how far each beam axis passes from the target centre, in mm.

    Parameters
    ----------
    T_target_source
        Pose of each source frame in the target frame, shape (n, 4, 4), mm.
        The beam axis is the +z axis of the source frame through its origin.

    Returns
    -------
    Shape (n, 2), mm: the point of each beam axis closest to the target
    centre, the origin of the target frame, as its components along the x and
    the y axis of that beam's own source frame.
    """
    source_mm = T_target_source[..., :3, 3]
    across = T_target_source[..., :3, :2]
    miss_mm: FloatArray = np.einsum("...ji,...j->...i", across, source_mm)
    return miss_mm
