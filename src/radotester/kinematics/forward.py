"""Forward kinematics of the arm. Joint angles in rad, poses in mm."""

import numpy as np

from radotester.kinematics.model import JOINT_COUNT, RobotModel
from radotester.transforms import FloatArray


def joint_transforms(model: RobotModel, joints_rad: FloatArray) -> FloatArray:
    """Return the pose of each link frame in its parent link frame.

    Parameters
    ----------
    model
        Arm geometry.
    joints_rad
        Joint angles in rad, shape (..., 6).

    Returns
    -------
    Transforms ``T_{i-1}_i`` for i = 1..6, shape (..., 6, 4, 4), mm.
    """
    joints_rad = np.asarray(joints_rad, dtype=np.float64)
    if joints_rad.shape[-1:] != (JOINT_COUNT,):
        raise ValueError(
            f"joint angles need a last axis of {JOINT_COUNT}, "
            f"got shape {joints_rad.shape}"
        )
    theta = joints_rad + model.theta_offset_rad
    cos_theta, sin_theta = np.cos(theta), np.sin(theta)
    cos_alpha, sin_alpha = np.cos(model.alpha_rad), np.sin(model.alpha_rad)
    transforms = np.zeros((*theta.shape, 4, 4))
    transforms[..., 0, 0] = cos_theta
    transforms[..., 0, 1] = -sin_theta
    transforms[..., 0, 3] = model.a_mm
    transforms[..., 1, 0] = sin_theta * cos_alpha
    transforms[..., 1, 1] = cos_theta * cos_alpha
    transforms[..., 1, 2] = -sin_alpha
    transforms[..., 1, 3] = -sin_alpha * model.d_mm
    transforms[..., 2, 0] = sin_theta * sin_alpha
    transforms[..., 2, 1] = cos_theta * sin_alpha
    transforms[..., 2, 2] = cos_alpha
    transforms[..., 2, 3] = cos_alpha * model.d_mm
    transforms[..., 3, 3] = 1.0
    return transforms


def link_transforms(model: RobotModel, joints_rad: FloatArray) -> FloatArray:
    """Return the pose of each link frame in the room frame.

    Parameters
    ----------
    model
        Arm geometry.
    joints_rad
        Joint angles in rad, shape (..., 6).

    Returns
    -------
    Transforms ``T_room_link`` for links 1..6, shape (..., 6, 4, 4), mm.
    """
    T_parent_link = joint_transforms(model, joints_rad)
    T_room_link = np.empty_like(T_parent_link)
    T_room_parent = np.broadcast_to(
        model.T_room_base, (*T_parent_link.shape[:-3], 4, 4)
    )
    for index in range(JOINT_COUNT):
        T_room_parent = T_room_parent @ T_parent_link[..., index, :, :]
        T_room_link[..., index, :, :] = T_room_parent
    return T_room_link


def forward_kinematics(model: RobotModel, joints_rad: FloatArray) -> FloatArray:
    """Return the tool pose ``T_room_tool`` in the room frame.

    The tool origin is the radiation source and its +z axis is the beam axis.

    Parameters
    ----------
    model
        Arm geometry.
    joints_rad
        Joint angles in rad, shape (..., 6).

    Returns
    -------
    Transforms of shape (..., 4, 4), mm.
    """
    T_room_flange = link_transforms(model, joints_rad)[..., -1, :, :]
    T_room_tool: FloatArray = T_room_flange @ model.T_flange_tool
    return T_room_tool
