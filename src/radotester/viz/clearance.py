"""Clearance between the moving arm and the solids fixed in the room.

The check runs on a model compiled by ``radotester.viz.scene``: the solids
alone or a whole scene, whose solids are built by the same code, so the shapes
it measures are exactly the ones that are drawn. Shapes are told apart by the
role they were given when they were added, never by name or colour.
Lengths are in mm and angles in rad; MuJoCo holds the scene in metres.
"""

import mujoco
import numpy as np
from numpy.typing import NDArray

from radotester.nodes.planning import PostureCheck
from radotester.transforms import FloatArray
from radotester.viz.primitives import ShapeRole, millimetres
from radotester.viz.scene import pose_scene

ROOM_BODY = 0
# MuJoCo reports no distance above the cap it is given; none is wanted here.
NO_DISTANCE_CAP = np.inf

ShapeIds = NDArray[np.intp]


def shapes_with_role(scene: mujoco.MjModel, role: ShapeRole) -> ShapeIds:
    """Return the ids of the shapes of ``scene`` that carry ``role``."""
    return np.flatnonzero(scene.geom_group == role)


def moving_arm_shapes(scene: mujoco.MjModel) -> ShapeIds:
    """Return the ids of the arm shapes carried by a body that a joint moves.

    Arm shapes on a body fixed in the room, such as the base column, are left
    out: they stand where the room was built around them.
    """
    on_arm = shapes_with_role(scene, ShapeRole.ARM)
    moves = scene.body_weldid[scene.geom_bodyid[on_arm]] != ROOM_BODY
    moving: ShapeIds = on_arm[moves]
    return moving


def shape_gap_mm(
    scene: mujoco.MjModel, data: mujoco.MjData, first: int, second: int
) -> float:
    """Return the signed distance in mm between two shapes of a posed scene.

    The distance is the shortest one between the two surfaces. It is negative
    when the shapes overlap: its size is then the shortest shift that would
    separate them. The order of the two shapes does not matter.
    """
    gap_m = mujoco.mj_geomDistance(scene, data, first, second, NO_DISTANCE_CAP, None)
    return float(millimetres(gap_m))


def posed_clearance_mm(scene: mujoco.MjModel, data: mujoco.MjData) -> float:
    """Return the smallest gap in mm between the moving arm and any obstacle.

    ``data`` is a state of ``scene``, as ``pose_scene`` returns it. The result
    is negative when a moving arm shape overlaps an obstacle, and infinite
    when the scene holds no moving arm shape or no obstacle.
    """
    obstacles = shapes_with_role(scene, ShapeRole.OBSTACLE)
    return min(
        (
            shape_gap_mm(scene, data, int(shape), int(obstacle))
            for shape in moving_arm_shapes(scene)
            for obstacle in obstacles
        ),
        default=float(np.inf),
    )


def arm_clearance_mm(scene: mujoco.MjModel, joints_rad: FloatArray) -> float:
    """Return the clearance in mm of the arm at ``joints_rad``, shape (6,), rad.

    This is the smallest distance between any solid on a moving body of the
    arm (links, joint housings, linac) and any obstacle fixed in the room
    (floor, couch, phantom, imagers), negative when two of them overlap.
    Decorations (node markers, beams, drawn rays) do not count, and neither
    does the base column, which stands on the floor by construction.
    Collisions of the arm with itself are not looked for.
    """
    return posed_clearance_mm(scene, pose_scene(scene, joints_rad))


def clearance_check(scene: mujoco.MjModel, min_clearance_mm: float) -> PostureCheck:
    """Return a test of whether a posture keeps the arm clear of the room.

    The returned function takes joint angles in rad, shape (6,), and tells
    whether ``arm_clearance_mm`` of ``scene`` at that posture is at least
    ``min_clearance_mm``. Collisions of the arm with itself are not looked for.
    """

    def is_clear(joints_rad: FloatArray) -> bool:
        return arm_clearance_mm(scene, joints_rad) >= min_clearance_mm

    return is_clear
