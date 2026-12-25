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
from radotester.errors.kinematic import KinematicError, kinematic_pose_error
from radotester.errors.state import MachineState
from radotester.kinematics.forward import forward_kinematics
from radotester.kinematics.pose_error import BeamPoseError, apply_pose_error
from radotester.room import Room
from radotester.transforms import FloatArray, invert_transform


class BeamAxis(StrEnum):
    """Which of the two axes that leave the tool is meant."""

    RADIATION = "radiation"
    LASER = "laser"


def _without_tool_error(error: KinematicError) -> KinematicError:
    """Return ``error`` as the alignment laser sees it: with a perfect tool."""
    return replace(error, tool_offset_mm=np.zeros(3), tool_tilt_rad=np.zeros(2))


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
    """
    joints_rad = room.plan.joints_rad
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
    """
    T_room_tool = forward_kinematics(room.arm, room.plan.joints_rad)
    return apply_pose_error(T_room_tool, arm_pose_error(room, state, axis))


def tracked_beams(
    room: Room, state: MachineState, T_room_target: FloatArray, noise: LocalizationNoise
) -> FloatArray:
    """Return the radiation beams delivered under image guidance.

    Before each node the target is localised afresh by the imaging chain of
    ``state``. The planned beam of the node, which is its nominal tool pose
    relative to the planned target, is re-aimed to follow the estimate; the
    arm pose error of the radiation axis at that node then displaces it. The
    result is fully determined by the arguments.

    Parameters
    ----------
    room
        The nominal installation and its node plan.
    state
        How the real machine differs from the nominal one.
    T_room_target
        True pose of the target frame in the room frame, shape (4, 4), mm.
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
        If ``noise`` does not hold one acquisition per node, or the
        localisation fails as ``localize_with_noise`` states.

    Notes
    -----
    The arm pose error is taken at the planned posture of each node and
    applied in the room frame to the re-aimed pose. The small change of
    posture that re-aiming needs is neglected: what is left out is of the
    order of the pose error times the rotation of the target, plus the change
    of the arm error over the shift of the target. This is valid for target
    offsets of millimetres and rotations of a few degrees, and not beyond.
    """
    T_target_tool = forward_kinematics(room.arm, room.plan.joints_rad)
    if len(noise) != len(T_target_tool):
        raise ValueError(
            f"noise holds {len(noise)} acquisitions, the plan has "
            f"{len(T_target_tool)} nodes"
        )
    T_room_target_estimate = localize_with_noise(
        room.imaging, T_room_target, state.imaging, noise
    )
    T_room_source = apply_pose_error(
        T_room_target_estimate @ T_target_tool,
        arm_pose_error(room, state, BeamAxis.RADIATION),
    )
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
