"""Primitive shapes and bodies of the MuJoCo scene, placed from mm quantities.

This module is the unit boundary of the 3D scene. The project works in mm;
MuJoCo is unit-agnostic but its rendering defaults assume metres, so every
length is converted here, once, on its way into MuJoCo.
"""

from collections.abc import Sequence
from enum import IntEnum

import mujoco
import numpy as np
from numpy.typing import ArrayLike

from radotester.transforms import FloatArray

M_PER_MM = 1.0e-3
OPAQUE = 1.0

Colour = Sequence[float]
RodEnds = tuple[ArrayLike, ArrayLike]


class ShapeRole(IntEnum):
    """What a shape of the scene stands for, kept as its MuJoCo geom group.

    A decoration is only drawn: a marker, a beam or a ray. The other two are
    solid: a part of the arm or of the linac it carries, or an obstacle fixed
    in the room. All three groups are among those MuJoCo draws by default.
    """

    DECORATION = 0
    ARM = 1
    OBSTACLE = 2


def metres(length_mm: ArrayLike) -> FloatArray:
    """Convert a length or an array of lengths from mm to m."""
    length_m: FloatArray = np.asarray(length_mm, dtype=np.float64) * M_PER_MM
    return length_m


def millimetres(length_m: ArrayLike) -> FloatArray:
    """Convert a length or an array of lengths from m to mm."""
    length_mm: FloatArray = np.asarray(length_m, dtype=np.float64) / M_PER_MM
    return length_mm


def add_body(
    parent: mujoco.MjsBody, name: str, T_parent_body: FloatArray
) -> mujoco.MjsBody:
    """Attach a named body to ``parent`` at the pose ``T_parent_body`` (mm)."""
    quaternion = np.zeros(4)
    mujoco.mju_mat2Quat(quaternion, T_parent_body[:3, :3].flatten())
    return parent.add_body(name=name, pos=metres(T_parent_body[:3, 3]), quat=quaternion)


def _add_shape(
    body: mujoco.MjsBody, rgba: Colour, role: ShapeRole, **shape: object
) -> None:
    """Add a geom of the given role that takes no part in MuJoCo's own contacts.

    Light passes through translucent shapes: only opaque ones cast a shadow.
    """
    body.add_geom(
        rgba=list(rgba),
        group=int(role),
        contype=0,
        conaffinity=0,
        castshadow=rgba[3] >= OPAQUE,
        **shape,
    )


def _rod(ends_mm: RodEnds, radius_mm: float) -> dict[str, object]:
    """Return the MuJoCo placement of a rod between two points of a body frame."""
    start_mm, end_mm = ends_mm
    return {
        "fromto": np.concatenate([metres(start_mm), metres(end_mm)]),
        "size": [float(metres(radius_mm)), 0.0, 0.0],
    }


def add_cylinder(
    body: mujoco.MjsBody,
    ends_mm: RodEnds,
    radius_mm: float,
    rgba: Colour,
    role: ShapeRole,
) -> None:
    """Add a flat-ended rod between two points of the body frame, in mm."""
    kind = mujoco.mjtGeom.mjGEOM_CYLINDER
    _add_shape(body, rgba, role, type=kind, **_rod(ends_mm, radius_mm))


def add_capsule(
    body: mujoco.MjsBody,
    ends_mm: RodEnds,
    radius_mm: float,
    rgba: Colour,
    role: ShapeRole,
) -> None:
    """Add a round-ended rod between two points of the body frame, in mm."""
    kind = mujoco.mjtGeom.mjGEOM_CAPSULE
    _add_shape(body, rgba, role, type=kind, **_rod(ends_mm, radius_mm))


def add_box(
    body: mujoco.MjsBody,
    centre_mm: ArrayLike,
    half_size_mm: ArrayLike,
    rgba: Colour,
    role: ShapeRole,
) -> None:
    """Add a box aligned with the body frame; centre and half sizes in mm."""
    _add_shape(
        body,
        rgba,
        role,
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=metres(centre_mm),
        size=metres(half_size_mm),
    )


def add_sphere(
    body: mujoco.MjsBody,
    centre_mm: ArrayLike,
    radius_mm: float,
    rgba: Colour,
    role: ShapeRole,
) -> None:
    """Add a sphere at a point of the body frame; centre and radius in mm."""
    _add_shape(
        body,
        rgba,
        role,
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        pos=metres(centre_mm),
        size=[float(metres(radius_mm)), 0.0, 0.0],
    )
