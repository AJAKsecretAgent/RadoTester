"""Numerical inverse kinematics of the arm within its joint limits."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from radotester.kinematics.forward import forward_kinematics
from radotester.kinematics.model import JOINT_COUNT, IKSettings, RobotModel
from radotester.transforms import FloatArray, freeze_fields, rotation_vector

ROLL_FREE_COMPONENTS = 2
_TILT_X = np.array([1.0, 0.0])


@dataclass(frozen=True, eq=False)
class IKResult:
    """Outcome of one inverse kinematics solve.

    Attributes
    ----------
    joints_rad
        Joint angles in rad, shape (6,), within the joint limits.
    position_error_mm
        Distance between the reached and the requested source position.
    rotation_error_rad
        Angle between the reached and the requested orientation; with a free
        roll, the angle between the reached and the requested beam axis.
    converged
        Whether both errors are within the solver tolerances.
    """

    joints_rad: FloatArray
    position_error_mm: float
    rotation_error_rad: float
    converged: bool

    def __post_init__(self) -> None:
        """Freeze the joint vector and check its shape."""
        freeze_fields(self, {"joints_rad": (JOINT_COUNT,)})


def pose_residual(
    T_room_tool: FloatArray, T_room_tool_target: FloatArray, *, free_roll: bool
) -> tuple[FloatArray, FloatArray]:
    """Return the position residual (mm, room frame) and rotation residual (rad).

    The rotation residual is the axis-angle vector, in the tool frame, of the
    rotation from the reached to the requested orientation. With ``free_roll``
    its component about the beam axis is dropped, leaving two components.
    """
    position_mm = T_room_tool_target[:3, 3] - T_room_tool[:3, 3]
    rotation_tool_target = T_room_tool[:3, :3].T @ T_room_tool_target[:3, :3]
    if free_roll:
        return position_mm, _axis_misalignment(rotation_tool_target[:, 2])
    return position_mm, rotation_vector(rotation_tool_target)


def _axis_misalignment(axis_in_tool: FloatArray) -> FloatArray:
    """Return the two-component rotation (rad) that tilts tool +z onto a unit axis."""
    lateral = axis_in_tool[:ROLL_FREE_COMPONENTS]
    sine = float(np.linalg.norm(lateral))
    angle = np.arctan2(sine, axis_in_tool[2])
    direction = np.array([-lateral[1], lateral[0]]) / sine if sine > 0.0 else _TILT_X
    tilt: FloatArray = angle * direction
    return tilt


def inverse_kinematics(
    model: RobotModel,
    T_room_tool: FloatArray,
    seed_rad: FloatArray,
    settings: IKSettings,
    *,
    free_roll: bool = False,
) -> IKResult:
    """Solve for joint angles that place the tool at ``T_room_tool``.

    Parameters
    ----------
    model
        Arm geometry.
    T_room_tool
        Requested tool pose in the room frame, shape (4, 4), mm.
    seed_rad
        Starting joint angles in rad, shape (6,); clipped to the joint limits.
    settings
        Solver tolerances and limits.
    free_roll
        If true, rotation about the beam axis is left unconstrained.
    """
    weight = settings.rotation_weight_mm_per_rad

    def residual(joints_rad: FloatArray) -> FloatArray:
        position_mm, rotation_rad = pose_residual(
            forward_kinematics(model, joints_rad), T_room_tool, free_roll=free_roll
        )
        # Padded to one residual per joint: with fewer residuals than unknowns
        # the solver never takes a full Gauss-Newton step and converges slowly.
        padding = np.zeros(JOINT_COUNT - position_mm.size - rotation_rad.size)
        return np.concatenate([position_mm, weight * rotation_rad, padding])

    solution = least_squares(
        residual,
        np.clip(seed_rad, model.joint_lower_rad, model.joint_upper_rad),
        bounds=(model.joint_lower_rad, model.joint_upper_rad),
        xtol=settings.step_tolerance,
        ftol=None,
        gtol=None,
        max_nfev=settings.max_evaluations,
    )
    position_mm, rotation_rad = pose_residual(
        forward_kinematics(model, solution.x), T_room_tool, free_roll=free_roll
    )
    position_error_mm = float(np.linalg.norm(position_mm))
    rotation_error_rad = float(np.linalg.norm(rotation_rad))
    return IKResult(
        joints_rad=solution.x,
        position_error_mm=position_error_mm,
        rotation_error_rad=rotation_error_rad,
        converged=position_error_mm <= settings.position_tolerance_mm
        and rotation_error_rad <= settings.rotation_tolerance_rad,
    )
