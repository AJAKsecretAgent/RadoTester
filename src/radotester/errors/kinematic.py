"""Kinematic error model: how arm imperfections displace the beam at each node."""

from dataclasses import dataclass, replace
from typing import Self

import numpy as np

from radotester.kinematics.forward import forward_kinematics
from radotester.kinematics.model import JOINT_COUNT, RobotModel
from radotester.kinematics.pose_error import BeamPoseError, beam_pose_error
from radotester.transforms import (
    FloatArray,
    freeze_fields,
    make_transform,
    rotation_from_vector,
)


@dataclass(frozen=True, eq=False)
class KinematicError:
    """Deviation of the real arm from its nominal parameter table.

    Attributes
    ----------
    encoder_offset_rad
        Angle each joint really sits at minus the angle it reports, shape (6,).
    link_length_delta_mm
        Change of each DH link length ``a``, shape (6,).
    link_twist_delta_rad
        Change of each DH link twist ``alpha``, shape (6,).
    link_offset_delta_mm
        Change of each DH link offset ``d``, shape (6,).
    tool_offset_mm
        Position of the real radiation source in the nominal tool frame,
        shape (3,).
    tool_tilt_rad
        Tilt of the real beam axis away from the nominal one, shape (2,): the
        x and y components, in the nominal tool frame, of a rotation vector
        whose z component is zero. A positive tilt about x leans the beam
        toward tool -y, a positive tilt about y toward tool +x.

    Notes
    -----
    Element k of the three link arrays changes the table row of joint k+1.
    For the length and the twist that row describes the link between joints k
    and k+1, and element 0 is the fixed base link, so it shifts or tilts the
    whole arm. For the offset the row holds the distance along the axis of
    joint k+1, so element 0 moves the whole arm along the base axis.

    The tool offset and the tool tilt together are the pose of the real source
    frame in the nominal tool frame: the offset is not turned by the tilt. Roll
    of the beam about its own axis is deliberately not a parameter, because a
    rotationally symmetric beam does not change under it.
    """

    encoder_offset_rad: FloatArray
    link_length_delta_mm: FloatArray
    link_twist_delta_rad: FloatArray
    link_offset_delta_mm: FloatArray
    tool_offset_mm: FloatArray
    tool_tilt_rad: FloatArray

    def __post_init__(self) -> None:
        """Freeze every array and check its shape."""
        per_joint = (
            "encoder_offset_rad",
            "link_length_delta_mm",
            "link_twist_delta_rad",
            "link_offset_delta_mm",
        )
        freeze_fields(self, dict.fromkeys(per_joint, (JOINT_COUNT,)))
        freeze_fields(self, {"tool_offset_mm": (3,), "tool_tilt_rad": (2,)})

    @classmethod
    def none(cls) -> Self:
        """Return the error of a perfect arm."""
        zeros = np.zeros(JOINT_COUNT)
        return cls(zeros, zeros, zeros, zeros, np.zeros(3), np.zeros(2))


def tool_source_transform(error: KinematicError) -> FloatArray:
    """Return the tool error of ``error`` as a transform, shape (4, 4), mm.

    This is ``T_tool_source``, the pose of the real source frame in the
    nominal tool frame: the tool tilt as a rotation and the tool offset as a
    translation that the tilt does not turn.
    """
    tilt_rad = np.append(error.tool_tilt_rad, 0.0)
    return make_transform(rotation_from_vector(tilt_rad), error.tool_offset_mm)


def perturbed_model(model: RobotModel, error: KinematicError) -> RobotModel:
    """Return the arm as it really is: ``model`` with ``error`` applied."""
    return replace(
        model,
        a_mm=model.a_mm + error.link_length_delta_mm,
        alpha_rad=model.alpha_rad + error.link_twist_delta_rad,
        d_mm=model.d_mm + error.link_offset_delta_mm,
        theta_offset_rad=model.theta_offset_rad + error.encoder_offset_rad,
        T_flange_tool=model.T_flange_tool @ tool_source_transform(error),
    )


def kinematic_pose_error(
    model: RobotModel, error: KinematicError, joints_rad: FloatArray
) -> BeamPoseError:
    """Return the beam-axis pose error at each commanded joint configuration.

    Parameters
    ----------
    model
        Nominal arm, as assumed by the controller.
    error
        Deviation of the real arm from ``model``.
    joints_rad
        Commanded joint angles in rad, shape (..., 6), one row per node.
    """
    T_room_tool_nominal = forward_kinematics(model, joints_rad)
    T_room_tool_actual = forward_kinematics(perturbed_model(model, error), joints_rad)
    return beam_pose_error(T_room_tool_nominal, T_room_tool_actual)
