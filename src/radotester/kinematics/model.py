"""Parameter table of the generic 6R arm and its YAML schema.

The arm uses the modified Denavit-Hartenberg convention throughout: the pose of
link frame i in link frame i-1 is ``Rx(alpha) Tx(a) Rz(theta) Tz(d)``, with
``alpha`` and ``a`` belonging to link i-1 and ``theta`` and ``d`` to joint i.
``theta`` is the commanded joint angle plus the joint's fixed ``theta_offset``.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self

import numpy as np
from pydantic import Field, PositiveFloat, PositiveInt, model_validator

from radotester.configio import ConfigModel, PoseConfig, load_config
from radotester.transforms import FloatArray, freeze_fields

JOINT_COUNT = 6

JointVector = tuple[float, float, float, float, float, float]


@dataclass(frozen=True, eq=False)
class RobotModel:
    """Geometry of the arm, its installation in the room and its tool.

    Attributes
    ----------
    alpha_rad, a_mm, d_mm, theta_offset_rad
        Modified DH parameters per joint, each of shape (6,). The DH angle of
        joint i is its joint angle plus ``theta_offset_rad[i]``.
    joint_lower_rad, joint_upper_rad
        Joint limits in rad, each of shape (6,).
    T_room_base
        Pose of the arm base in the room frame, shape (4, 4), mm.
    T_flange_tool
        Pose of the tool frame in the flange (link 6) frame, shape (4, 4), mm.
        The tool origin is the radiation source and its +z axis is the beam axis.
    """

    alpha_rad: FloatArray
    a_mm: FloatArray
    d_mm: FloatArray
    theta_offset_rad: FloatArray
    joint_lower_rad: FloatArray
    joint_upper_rad: FloatArray
    T_room_base: FloatArray
    T_flange_tool: FloatArray

    def __post_init__(self) -> None:
        """Freeze every array and check its shape."""
        per_joint = (
            "alpha_rad",
            "a_mm",
            "d_mm",
            "theta_offset_rad",
            "joint_lower_rad",
            "joint_upper_rad",
        )
        freeze_fields(self, dict.fromkeys(per_joint, (JOINT_COUNT,)))
        freeze_fields(self, {"T_room_base": (4, 4), "T_flange_tool": (4, 4)})


@dataclass(frozen=True, eq=False)
class IKSettings:
    """Numerical settings of the inverse kinematics solver.

    Attributes
    ----------
    position_tolerance_mm, rotation_tolerance_rad
        Largest pose residual accepted as a converged solution.
    rotation_weight_mm_per_rad
        Length that makes 1 rad of orientation error comparable to position error.
    step_tolerance
        Relative joint step below which the solver stops (dimensionless).
    max_evaluations
        Cap on solver residual evaluations per seed, not counting those used
        for the finite-difference Jacobian.
    seeds_rad
        Starting joint vectors tried in order, shape (n, 6), rad.
    """

    position_tolerance_mm: float
    rotation_tolerance_rad: float
    rotation_weight_mm_per_rad: float
    step_tolerance: float
    max_evaluations: int
    seeds_rad: FloatArray

    def __post_init__(self) -> None:
        """Freeze the seed table and check its shape."""
        freeze_fields(self, {"seeds_rad": (-1, JOINT_COUNT)})


class JointConfig(ConfigModel):
    """One row of the modified DH table with its joint limits."""

    alpha_deg: float
    a_mm: float
    d_mm: float
    theta_offset_deg: float
    lower_deg: float
    upper_deg: float

    @model_validator(mode="after")
    def _limits_ordered(self) -> Self:
        if self.lower_deg >= self.upper_deg:
            raise ValueError("joint lower limit must be below its upper limit")
        return self


class IKConfig(ConfigModel):
    """Inverse kinematics solver settings as written in YAML."""

    position_tolerance_mm: PositiveFloat
    rotation_tolerance_rad: PositiveFloat
    rotation_weight_mm_per_rad: PositiveFloat
    step_tolerance: PositiveFloat
    max_evaluations: PositiveInt
    seeds_deg: Annotated[tuple[JointVector, ...], Field(min_length=1)]


class RobotConfig(ConfigModel):
    """Schema of ``configs/robot.yaml``."""

    convention: Literal["modified_dh"]
    joints: Annotated[
        tuple[JointConfig, ...],
        Field(min_length=JOINT_COUNT, max_length=JOINT_COUNT),
    ]
    base: PoseConfig
    tool: PoseConfig
    ik: IKConfig

    @model_validator(mode="after")
    def _seeds_within_limits(self) -> Self:
        lower = np.array([joint.lower_deg for joint in self.joints])
        upper = np.array([joint.upper_deg for joint in self.joints])
        seeds = np.array(self.ik.seeds_deg)
        if np.any(seeds < lower) or np.any(seeds > upper):
            raise ValueError("every IK seed must lie within the joint limits")
        return self


def robot_model(config: RobotConfig) -> RobotModel:
    """Build the arm model (mm, rad) from a validated configuration."""

    def column(name: str) -> FloatArray:
        return np.array([getattr(joint, name) for joint in config.joints])

    return RobotModel(
        alpha_rad=np.deg2rad(column("alpha_deg")),
        a_mm=column("a_mm"),
        d_mm=column("d_mm"),
        theta_offset_rad=np.deg2rad(column("theta_offset_deg")),
        joint_lower_rad=np.deg2rad(column("lower_deg")),
        joint_upper_rad=np.deg2rad(column("upper_deg")),
        T_room_base=config.base.transform(),
        T_flange_tool=config.tool.transform(),
    )


def ik_settings(config: RobotConfig) -> IKSettings:
    """Build the solver settings (mm, rad) from a validated configuration."""
    return IKSettings(
        position_tolerance_mm=config.ik.position_tolerance_mm,
        rotation_tolerance_rad=config.ik.rotation_tolerance_rad,
        rotation_weight_mm_per_rad=config.ik.rotation_weight_mm_per_rad,
        step_tolerance=config.ik.step_tolerance,
        max_evaluations=config.ik.max_evaluations,
        seeds_rad=np.deg2rad(np.array(config.ik.seeds_deg)),
    )


def load_robot_config(path: Path) -> RobotConfig:
    """Read and validate the robot configuration file at ``path``."""
    return load_config(path, RobotConfig)
