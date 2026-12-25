"""The arm as a chain of MuJoCo bodies built from the modified DH table.

Each link is one body with one hinge joint about its own z axis, placed in
its parent by composing the elementary steps of the convention,
``Rx(alpha) Tx(a) Rz(theta) Tz(d)``. MuJoCo's kinematics of this chain is
therefore a second evaluation of the same parameter table, separate from the
closed-form matrices in ``radotester.kinematics.forward``.
"""

from collections.abc import Callable
from itertools import pairwise

import mujoco
import numpy as np

from radotester.kinematics.model import JOINT_COUNT, RobotModel
from radotester.transforms import (
    FloatArray,
    invert_transform,
    make_transform,
    rotation_x,
    rotation_z,
)
from radotester.viz.primitives import (
    Colour,
    RodEnds,
    ShapeRole,
    add_body,
    add_box,
    add_capsule,
    add_cylinder,
)
from radotester.viz.scene_config import ArmStyle, SceneConfig

RodShape = Callable[[mujoco.MjsBody, RodEnds, float, Colour, ShapeRole], None]

BASE_BODY = "base"
TOOL_BODY = "tool"
BASE_LINK = 0
JOINT_AXIS = (0.0, 0.0, 1.0)


def link_body_name(link: int) -> str:
    """Return the body name of link ``link``, counted from 1 at the base."""
    return f"link_{link}"


def zero_pose(model: RobotModel, index: int) -> FloatArray:
    """Return the pose of a link frame in its parent at zero joint angle.

    ``index`` counts joints from 0. The result has shape (4, 4), in mm.
    """
    along_x = make_transform(
        rotation_x(model.alpha_rad[index]), np.array([model.a_mm[index], 0.0, 0.0])
    )
    along_z = make_transform(
        rotation_z(model.theta_offset_rad[index]),
        np.array([0.0, 0.0, model.d_mm[index]]),
    )
    return along_x @ along_z


def _is_drawable(start_mm: FloatArray, end_mm: FloatArray, config: SceneConfig) -> bool:
    """Return whether two points, in mm, are far enough apart to draw a rod."""
    return float(np.linalg.norm(end_mm - start_mm)) >= config.min_rod_length_mm


def _link_rod(index: int) -> RodShape:
    """Return the rod that draws link ``index``, counted from 0 at the base.

    The base link stands on the floor, so its ends are flat: an upright column
    ends flush with the floor instead of bulging under it. Every other link
    has rounded ends.
    """
    return add_cylinder if index == BASE_LINK else add_capsule


def _add_link_shape(
    body: mujoco.MjsBody, T_body_child: FloatArray, index: int, config: SceneConfig
) -> None:
    """Draw link ``index`` from its frame origin, along x, to the next origin.

    A leg shorter than ``config.min_rod_length_mm`` is not drawn.
    """
    add_rod = _link_rod(index)
    corner_mm = np.array([T_body_child[0, 3], 0.0, 0.0])
    corners_mm = (np.zeros(3), corner_mm, T_body_child[:3, 3])
    for start_mm, end_mm in pairwise(corners_mm):
        if _is_drawable(start_mm, end_mm, config):
            radius_mm = config.arm.link_radius_mm[index]
            rgba = config.arm.link_rgba
            add_rod(body, (start_mm, end_mm), radius_mm, rgba, ShapeRole.ARM)


def _add_joint(
    body: mujoco.MjsBody, model: RobotModel, index: int, style: ArmStyle
) -> None:
    """Give a link body its hinge and draw the joint housing along the axis."""
    body.add_joint(
        name=f"joint_{index + 1}",
        type=mujoco.mjtJoint.mjJNT_HINGE,
        axis=JOINT_AXIS,
        range=[model.joint_lower_rad[index], model.joint_upper_rad[index]],
    )
    half_axis_mm = style.joint_half_length_mm[index] * np.array(JOINT_AXIS)
    add_cylinder(
        body,
        (-half_axis_mm, half_axis_mm),
        style.joint_radius_mm[index],
        style.joint_rgba,
        ShapeRole.ARM,
    )


def _add_linac(
    flange: mujoco.MjsBody, T_flange_tool: FloatArray, config: SceneConfig
) -> None:
    """Attach the tool body and draw the linac head on it.

    The source is the tool origin: the housing lies behind it and the
    collimator in front of it, along tool +z, the beam axis. A mount joins the
    flange to the housing unless the flange sits on the beam axis to within
    ``config.min_rod_length_mm``.
    """
    style = config.linac
    tool = add_body(flange, TOOL_BODY, T_flange_tool)
    half_width_mm = style.housing_width_mm / 2.0
    half_length_mm = style.housing_length_mm / 2.0
    add_box(
        tool,
        [0.0, 0.0, -half_length_mm],
        [half_width_mm, half_width_mm, half_length_mm],
        style.housing_rgba,
        ShapeRole.ARM,
    )
    add_cylinder(
        tool,
        (np.zeros(3), [0.0, 0.0, style.collimator_length_mm]),
        style.collimator_radius_mm,
        style.collimator_rgba,
        ShapeRole.ARM,
    )
    flange_mm = invert_transform(T_flange_tool)[:3, 3]
    on_axis_mm = np.array([0.0, 0.0, flange_mm[2]])
    if _is_drawable(flange_mm, on_axis_mm, config):
        add_capsule(
            tool,
            (flange_mm, on_axis_mm),
            style.mount_radius_mm,
            style.housing_rgba,
            ShapeRole.ARM,
        )


def add_arm(world: mujoco.MjsBody, model: RobotModel, config: SceneConfig) -> None:
    """Add the arm, from its base to the linac, to the room body ``world``.

    Every shape of the arm and of the linac is solid: it carries the arm role.
    """
    body = add_body(world, BASE_BODY, model.T_room_base)
    for index in range(JOINT_COUNT):
        T_body_child = zero_pose(model, index)
        _add_link_shape(body, T_body_child, index, config)
        body = add_body(body, link_body_name(index + 1), T_body_child)
        _add_joint(body, model, index, config.arm)
    _add_linac(body, model.T_flange_tool, config)
