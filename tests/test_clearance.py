"""Clearance of the arm from the room, and the MuJoCo distances it rests on.

Lengths in mm, angles in rad unless a name says degrees. Every comparison
states its absolute tolerance and switches the relative one off.
"""

from collections.abc import Callable, Sequence
from dataclasses import replace

import mujoco
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.typing import NDArray

from radotester.configio import PoseConfig
from radotester.imaging.model import ImagingModel
from radotester.kinematics.forward import forward_kinematics
from radotester.kinematics.inverse import inverse_kinematics
from radotester.kinematics.model import JOINT_COUNT, IKSettings, RobotModel
from radotester.nodes.nodeset import NodeConfig, NodeSet
from radotester.nodes.planning import NodePlan
from radotester.transforms import FloatArray, invert_transform, make_transform
from radotester.viz.arm import BASE_BODY, TOOL_BODY
from radotester.viz.clearance import (
    arm_clearance_mm,
    clearance_check,
    moving_arm_shapes,
    posed_clearance_mm,
    shape_gap_mm,
    shapes_with_role,
)
from radotester.viz.primitives import (
    Colour,
    ShapeRole,
    add_body,
    add_box,
    add_capsule,
    add_cylinder,
    add_sphere,
)
from radotester.viz.scene import RoomLayout, build_solids, pose_scene
from radotester.viz.scene_config import SceneConfig

# Round-off allowed where MuJoCo and the reference both have a closed form:
# positions of a few metres in float64 carry about 1e-12 mm.
ROUND_OFF_MM = 1e-9
# MuJoCo finds the distance between two shapes that have no closed form (a
# cylinder against a box, a capsule or another cylinder, and two boxes) by
# iteration, stopped at 1e-6 of the scene's length unit, the metre.
SOLVER_TOLERANCE_MM = 1e-3
# The linac anchors below go through the numerical inverse kinematics, which
# places the source to 1e-6 mm.
PLACEMENT_TOLERANCE_MM = 1e-5
# Colours are stored by MuJoCo in single precision.
COLOUR_TOLERANCE = 1e-6
# A distance cap, in metres, far beyond anything in a treatment room; used
# only by the reference computation, which calls MuJoCo with a finite cap.
FAR_M = 1.0e3
MM_PER_M = 1.0e3

GREY = (0.5, 0.5, 0.5, 1.0)
ORIGIN = (0.0, 0.0, 0.0)
# A plane has no size of its own in a distance; MuJoCo wants one to draw it.
PLANE_DRAWN_SIZE_M = (1.0, 1.0, 1.0)

# Shapes of the hand-worked cases, each centred on its body frame with its
# long axis along body z.
ROD_HALF_LENGTH = 300.0
CAPSULE_RADIUS = 50.0
CYLINDER_RADIUS = 80.0
BLOCK_HALF_SIZE = (100.0, 200.0, 300.0)
BALL_RADIUS = 100.0
POST_HALF_LENGTH = 250.0
POST_RADIUS = 70.0

# A turn whose cosine is 0.6 and whose sine is 0.8, from the 3-4-5 triangle.
TILT_DEG = float(np.rad2deg(np.arccos(0.6)))
UPRIGHT = (0.0, 0.0, 0.0)
ALONG_Y = (90.0, 0.0, 0.0)
ALONG_X = (0.0, 90.0, 0.0)
TILTED_ABOUT_X = (TILT_DEG, 0.0, 0.0)
TILTED_ABOUT_Y = (0.0, TILT_DEG, 0.0)
EIGHTH_TURN_ABOUT_Z = (0.0, 0.0, 45.0)

# The linac head held upright, its beam straight down: tool x along room x,
# tool y and z reversed.
BEAM_DOWN = np.diag([1.0, -1.0, -1.0])
# Starting posture, in degrees, for the solves that hold the linac upright:
# the upper arm leaning back and the forearm folded forward, which keeps the
# rest of the arm far above whatever the linac is held over.
FOREARM_FORWARD_DEG = (0.0, -20.0, -60.0, 90.0, -60.0, -90.0)
# Where the linac is held over the couch and over the bare floor, room x and
# y: clear of the phantom, the pedestal, the detectors and the arm base by
# more than any gap tested here.
OVER_THE_COUCH_XY = (0.0, -350.0)
OVER_THE_FLOOR_XY = (500.0, 900.0)

Shape = Callable[[mujoco.MjsBody, ShapeRole], None]
ShapeIds = NDArray[np.intp]
Triple = Sequence[float]
RoomParts = tuple[RobotModel, IKSettings, NodeConfig, SceneConfig]

unit_fractions = st.lists(
    st.floats(min_value=0.0, max_value=1.0), min_size=JOINT_COUNT, max_size=JOINT_COUNT
)
lengths_mm = st.floats(min_value=-1500.0, max_value=1500.0)
turns_deg = st.floats(min_value=-180.0, max_value=180.0)


def pose(translation_mm: Triple = ORIGIN, turn_deg: Triple = UPRIGHT) -> FloatArray:
    """Return a pose from a translation in mm and an axis-angle vector in degrees."""
    return PoseConfig(
        translation_mm=tuple(translation_mm), rotation_vector_deg=tuple(turn_deg)
    ).transform()


poses = st.builds(
    pose,
    st.tuples(lengths_mm, lengths_mm, lengths_mm),
    st.tuples(turns_deg, turns_deg, turns_deg),
)


def block() -> Shape:
    return lambda body, role: add_box(body, ORIGIN, BLOCK_HALF_SIZE, GREY, role)


def ball() -> Shape:
    return lambda body, role: add_sphere(body, ORIGIN, BALL_RADIUS, GREY, role)


def rod_ends_mm(half_length_mm: float) -> tuple[Triple, Triple]:
    return (0.0, 0.0, -half_length_mm), (0.0, 0.0, half_length_mm)


def capsule() -> Shape:
    ends_mm = rod_ends_mm(ROD_HALF_LENGTH)
    return lambda body, role: add_capsule(body, ends_mm, CAPSULE_RADIUS, GREY, role)


def cylinder(
    half_length_mm: float = ROD_HALF_LENGTH, radius_mm: float = CYLINDER_RADIUS
) -> Shape:
    ends_mm = rod_ends_mm(half_length_mm)
    return lambda body, role: add_cylinder(body, ends_mm, radius_mm, GREY, role)


def post() -> Shape:
    return cylinder(POST_HALF_LENGTH, POST_RADIUS)


def plane() -> Shape:
    """Return the plane through the body origin whose free side is body +z."""

    def add(body: mujoco.MjsBody, role: ShapeRole) -> None:
        body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_PLANE, size=PLANE_DRAWN_SIZE_M, group=int(role)
        )

    return add


def small_scene(
    carried: tuple[Shape, FloatArray] | None, fixed: tuple[Shape, FloatArray] | None
) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Return a posed scene of one arm shape on a hinged body and one obstacle.

    Each is given as a shape and the pose of its body in the room, in mm; either
    may be left out.
    """
    spec = mujoco.MjSpec()
    if carried is not None:
        shape, T_room_carried = carried
        body = add_body(spec.worldbody, "carried", T_room_carried)
        body.add_joint(type=mujoco.mjtJoint.mjJNT_HINGE, axis=(0.0, 0.0, 1.0))
        shape(body, ShapeRole.ARM)
    if fixed is not None:
        shape, T_room_fixed = fixed
        shape(add_body(spec.worldbody, "fixed", T_room_fixed), ShapeRole.OBSTACLE)
    scene = spec.compile()
    data = mujoco.MjData(scene)
    mujoco.mj_forward(scene, data)
    return scene, data


def gap_mm(
    carried: Shape, T_room_carried: FloatArray, fixed: Shape, T_room_fixed: FloatArray
) -> float:
    """Return the clearance in mm of one carried shape from one obstacle."""
    return posed_clearance_mm(
        *small_scene((carried, T_room_carried), (fixed, T_room_fixed))
    )


def in_frame(T_room_frame: FloatArray, points_room_mm: FloatArray) -> FloatArray:
    """Express room-frame points, shape (..., 3) in mm, in another frame."""
    T_frame_room = invert_transform(T_room_frame)
    points: FloatArray = points_room_mm @ T_frame_room[:3, :3].T + T_frame_room[:3, 3]
    return points


def coloured(scene: mujoco.MjModel, rgba: Colour) -> ShapeIds:
    """Return the ids of the shapes drawn in exactly the colour ``rgba``."""
    same = np.isclose(scene.geom_rgba, rgba, rtol=0.0, atol=COLOUR_TOLERANCE)
    return np.flatnonzero(same.all(axis=1))


def shapes_on(scene: mujoco.MjModel, first_body: str, last_body: str) -> ShapeIds:
    """Return the ids of the shapes on a run of bodies, both ends included."""
    first, last = scene.body(first_body).id, scene.body(last_body).id
    on_bodies = (scene.geom_bodyid >= first) & (scene.geom_bodyid <= last)
    return np.flatnonzero(on_bodies)


def obstacles_by_look(scene: mujoco.MjModel, config: SceneConfig) -> ShapeIds:
    """Return the room's solids, found by shape type and colour, not by role.

    The floor is the only plane; the couch top, its pedestal, the phantom and
    its support, the X-ray source housings and the detector panels each have
    a colour of their own among the shapes that are not on the arm.
    """
    colours = (
        config.couch.top_rgba,
        config.couch.pedestal_rgba,
        config.phantom.rgba,
        config.phantom.support_rgba,
        config.imagers.source_housing_rgba,
        config.imagers.detector_rgba,
    )
    floor = np.flatnonzero(scene.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
    drawn = np.concatenate([coloured(scene, rgba) for rgba in colours])
    off_arm = np.setdiff1d(drawn, shapes_on(scene, BASE_BODY, TOOL_BODY))
    return np.union1d(floor, off_arm)


def upright_linac_joints(
    arm: RobotModel, ik: IKSettings, source_mm: FloatArray
) -> FloatArray:
    """Return joint angles that hold the source at a point with the beam down.

    The point is in the room frame, in mm. The posture is checked against the
    forward kinematics, so a solve that went elsewhere fails here.
    """
    solution = inverse_kinematics(
        arm,
        make_transform(BEAM_DOWN, source_mm),
        np.deg2rad(FOREARM_FORWARD_DEG),
        ik,
        free_roll=True,
    )
    T_room_tool = forward_kinematics(arm, solution.joints_rad)
    assert solution.converged
    np.testing.assert_allclose(
        T_room_tool[:3, 3], source_mm, rtol=0.0, atol=PLACEMENT_TOLERANCE_MM
    )
    np.testing.assert_allclose(
        T_room_tool[:3, 2], [0.0, 0.0, -1.0], rtol=0.0, atol=ROUND_OFF_MM
    )
    return solution.joints_rad


@pytest.fixture(scope="module")
def room_parts(
    arm: RobotModel, ik: IKSettings, node_config: NodeConfig, scene_config: SceneConfig
) -> RoomParts:
    return arm, ik, node_config, scene_config


# --- MuJoCo's distance for the shape pairs of the scene ---------------------------

# Each case: the shape carried by the arm, where it is and how it is turned,
# the obstacle (at the room origin, unturned), and the gap worked out by hand.
HAND_WORKED_GAPS = [
    # Plane z = 0. A capsule's lowest point is its lower end centre less its
    # radius; a cylinder's is on its lower rim; a box's is its lowest corner.
    pytest.param(capsule(), (0, 0, 500), UPRIGHT, plane(), 150.0, id="capsule-plane"),
    # Lower end centre at 500 - 0.6 * 300 = 320, less the radius of 50.
    pytest.param(
        capsule(), (0, 0, 500), TILTED_ABOUT_X, plane(), 270.0, id="capsule-plane-tilt"
    ),
    pytest.param(
        capsule(), (0, 0, 200), UPRIGHT, plane(), -150.0, id="capsule-plane-in"
    ),
    pytest.param(
        capsule(), (0, 0, 9000), UPRIGHT, plane(), 8650.0, id="capsule-plane-far"
    ),
    pytest.param(cylinder(), (0, 0, 500), UPRIGHT, plane(), 200.0, id="cylinder-plane"),
    # 500 - 0.6 * 300 along the axis - 0.8 * 80 across it.
    pytest.param(
        cylinder(),
        (0, 0, 500),
        TILTED_ABOUT_X,
        plane(),
        256.0,
        id="cylinder-plane-tilt",
    ),
    pytest.param(
        cylinder(), (0, 0, 200), TILTED_ABOUT_X, plane(), -44.0, id="cylinder-plane-in"
    ),
    pytest.param(block(), (0, 0, 500), UPRIGHT, plane(), 200.0, id="box-plane"),
    # Lowest corner at 500 - 0.8 * 100 - 0.6 * 300.
    pytest.param(
        block(), (0, 0, 500), TILTED_ABOUT_Y, plane(), 240.0, id="box-plane-tilt"
    ),
    pytest.param(
        block(), (0, 0, 200), TILTED_ABOUT_Y, plane(), -60.0, id="box-plane-in"
    ),
    # Ball of radius 100.
    pytest.param(
        capsule(), (400, 0, -100), UPRIGHT, ball(), 250.0, id="capsule-sphere-side"
    ),
    # Lower end centre at (300, 0, 400), 500 from the ball centre.
    pytest.param(
        capsule(), (300, 0, 700), UPRIGHT, ball(), 350.0, id="capsule-sphere-end"
    ),
    pytest.param(
        capsule(), (120, 0, 0), UPRIGHT, ball(), -30.0, id="capsule-sphere-in"
    ),
    pytest.param(
        cylinder(), (400, 0, -100), UPRIGHT, ball(), 220.0, id="cylinder-sphere-side"
    ),
    # Nearest rim point at (300, 0, 400), 500 from the ball centre.
    pytest.param(
        cylinder(), (380, 0, 700), UPRIGHT, ball(), 400.0, id="cylinder-sphere-rim"
    ),
    pytest.param(
        cylinder(), (20, 0, 600), UPRIGHT, ball(), 200.0, id="cylinder-sphere-end"
    ),
    pytest.param(
        cylinder(), (150, 0, 0), UPRIGHT, ball(), -30.0, id="cylinder-sphere-in"
    ),
    pytest.param(block(), (400, 50, 100), UPRIGHT, ball(), 200.0, id="box-sphere-face"),
    # Nearest edge at x = 300, z = 400.
    pytest.param(block(), (400, 0, 700), UPRIGHT, ball(), 400.0, id="box-sphere-edge"),
    # Nearest corner at (200, 200, 100), 300 from the ball centre.
    pytest.param(
        block(), (300, 400, 400), UPRIGHT, ball(), 200.0, id="box-sphere-corner"
    ),
    pytest.param(block(), (150, 0, 0), UPRIGHT, ball(), -50.0, id="box-sphere-in"),
    # Box of half sizes 100, 200, 300.
    pytest.param(
        capsule(), (500, 0, 0), ALONG_Y, block(), 350.0, id="capsule-box-face"
    ),
    # Capsule axis 300 beyond and 400 above the edge at x = 100, z = 300.
    pytest.param(
        capsule(), (400, 0, 700), ALONG_Y, block(), 450.0, id="capsule-box-edge"
    ),
    pytest.param(capsule(), (130, 0, 0), ALONG_Y, block(), -20.0, id="capsule-box-in"),
    # Through the middle of the box: the short way out is 100 + 50 along x.
    pytest.param(
        capsule(), (0, 0, 0), ALONG_Y, block(), -150.0, id="capsule-box-through"
    ),
    pytest.param(
        cylinder(), (700, 0, 0), ALONG_X, block(), 300.0, id="cylinder-box-end"
    ),
    # Flat end at x = 400, lowest rim point at z = 700; edge at x = 100, z = 300.
    pytest.param(
        cylinder(), (700, 0, 780), ALONG_X, block(), 500.0, id="cylinder-box-rim"
    ),
    pytest.param(
        cylinder(), (500, 0, 0), ALONG_Y, block(), 320.0, id="cylinder-box-side"
    ),
    pytest.param(
        cylinder(), (380, 0, 0), ALONG_X, block(), -20.0, id="cylinder-box-in"
    ),
    pytest.param(block(), (600, 50, 20), UPRIGHT, block(), 400.0, id="box-box-face"),
    # Edges at x = 400, z = 700 and at x = 100, z = 300.
    pytest.param(block(), (500, 0, 1000), UPRIGHT, block(), 500.0, id="box-box-edge"),
    # Corners at (400, 400, 400) and at (100, 200, 300).
    pytest.param(
        block(),
        (500, 600, 700),
        UPRIGHT,
        block(),
        float(np.sqrt(140_000.0)),
        id="box-box-corner",
    ),
    # Turned an eighth about z, an upright edge leads by (100 + 200) / sqrt(2).
    pytest.param(
        block(),
        (700, 0, 0),
        EIGHTH_TURN_ABOUT_Z,
        block(),
        600.0 - 300.0 / float(np.sqrt(2.0)),
        id="box-box-turned",
    ),
    pytest.param(block(), (180, 50, 20), UPRIGHT, block(), -20.0, id="box-box-in"),
    pytest.param(block(), (6000, 0, 0), UPRIGHT, block(), 5800.0, id="box-box-far"),
    # Upright post of half length 250 and radius 70.
    pytest.param(
        capsule(), (500, 0, 0), ALONG_Y, post(), 380.0, id="capsule-cylinder-side"
    ),
    pytest.param(
        capsule(), (0, 0, 850), UPRIGHT, post(), 250.0, id="capsule-cylinder-end"
    ),
    # Lower end centre at (370, 0, 650); rim point at (70, 0, 250).
    pytest.param(
        capsule(), (370, 0, 950), UPRIGHT, post(), 450.0, id="capsule-cylinder-rim"
    ),
    pytest.param(
        capsule(), (100, 0, 0), ALONG_Y, post(), -20.0, id="capsule-cylinder-in"
    ),
    pytest.param(
        cylinder(), (500, 0, 100), UPRIGHT, post(), 350.0, id="cylinder-cylinder-side"
    ),
    pytest.param(
        cylinder(), (500, 0, 0), ALONG_Y, post(), 350.0, id="cylinder-cylinder-crossed"
    ),
    pytest.param(
        cylinder(), (700, 0, 0), ALONG_X, post(), 330.0, id="cylinder-cylinder-end"
    ),
    pytest.param(
        cylinder(), (130, 0, 0), UPRIGHT, post(), -20.0, id="cylinder-cylinder-in"
    ),
    pytest.param(block(), (400, 0, 0), UPRIGHT, post(), 230.0, id="box-cylinder-side"),
    pytest.param(block(), (0, 0, 700), UPRIGHT, post(), 150.0, id="box-cylinder-end"),
    pytest.param(block(), (150, 0, 0), UPRIGHT, post(), -20.0, id="box-cylinder-in"),
]


@pytest.mark.parametrize(
    ("carried", "centre_mm", "turn_deg", "fixed", "expected_mm"), HAND_WORKED_GAPS
)
def test_clearance_of_a_shape_pair_is_the_gap_worked_out_by_hand(
    carried: Shape,
    centre_mm: Triple,
    turn_deg: Triple,
    fixed: Shape,
    expected_mm: float,
) -> None:
    clearance_mm = gap_mm(carried, pose(centre_mm, turn_deg), fixed, pose())

    assert clearance_mm == pytest.approx(expected_mm, rel=0.0, abs=SOLVER_TOLERANCE_MM)


def test_hand_worked_gaps_cover_every_pair_of_shape_types_in_the_scene(
    scene: mujoco.MjModel,
) -> None:
    # The table above must not leave out a pair that the shipped room holds.
    in_scene = {
        (scene.geom_type[shape], scene.geom_type[obstacle])
        for shape in moving_arm_shapes(scene)
        for obstacle in shapes_with_role(scene, ShapeRole.OBSTACLE)
    }
    in_table = set()
    for case in HAND_WORKED_GAPS:
        carried, centre_mm, turn_deg, fixed, _ = case.values
        pair, _ = small_scene((carried, pose(centre_mm, turn_deg)), (fixed, pose()))
        in_table.add((pair.geom_type[0], pair.geom_type[1]))

    assert in_scene <= in_table


def test_gap_between_two_shapes_does_not_depend_on_their_order() -> None:
    scene, data = small_scene(
        (cylinder(), pose((700, 0, 780), ALONG_X)), (block(), pose())
    )

    forward_mm = shape_gap_mm(scene, data, 0, 1)
    backward_mm = shape_gap_mm(scene, data, 1, 0)

    assert forward_mm == pytest.approx(500.0, rel=0.0, abs=SOLVER_TOLERANCE_MM)
    assert backward_mm == pytest.approx(forward_mm, rel=0.0, abs=ROUND_OFF_MM)


@given(T_room_box=poses, T_room_plane=poses)
def test_box_clears_a_plane_by_the_height_of_its_lowest_corner(
    T_room_box: FloatArray, T_room_plane: FloatArray
) -> None:
    signs = np.array(
        [[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)]
    )
    corners_room_mm = (signs * BLOCK_HALF_SIZE) @ T_room_box[:3, :3].T + T_room_box[
        :3, 3
    ]
    expected_mm = in_frame(T_room_plane, corners_room_mm)[:, 2].min()

    clearance_mm = gap_mm(block(), T_room_box, plane(), T_room_plane)

    assert clearance_mm == pytest.approx(expected_mm, rel=0.0, abs=ROUND_OFF_MM)


@given(T_room_capsule=poses, T_room_plane=poses)
def test_capsule_clears_a_plane_by_its_lower_end_less_its_radius(
    T_room_capsule: FloatArray, T_room_plane: FloatArray
) -> None:
    ends_room_mm = (
        np.array(rod_ends_mm(ROD_HALF_LENGTH)) @ T_room_capsule[:3, :3].T
        + T_room_capsule[:3, 3]
    )
    expected_mm = in_frame(T_room_plane, ends_room_mm)[:, 2].min() - CAPSULE_RADIUS

    clearance_mm = gap_mm(capsule(), T_room_capsule, plane(), T_room_plane)

    assert clearance_mm == pytest.approx(expected_mm, rel=0.0, abs=ROUND_OFF_MM)


@given(T_room_cylinder=poses, T_room_plane=poses)
def test_cylinder_clears_a_plane_by_the_height_of_its_lowest_rim_point(
    T_room_cylinder: FloatArray, T_room_plane: FloatArray
) -> None:
    # The axis of the cylinder in the plane frame: its rise along the normal
    # sets how far the lower end face is down, its run across the normal how
    # far the rim dips below the centre of that face.
    T_plane_cylinder = invert_transform(T_room_plane) @ T_room_cylinder
    axis_run, axis_rise = np.hypot(*T_plane_cylinder[:2, 2]), T_plane_cylinder[2, 2]
    expected_mm = (
        T_plane_cylinder[2, 3]
        - ROD_HALF_LENGTH * abs(axis_rise)
        - CYLINDER_RADIUS * axis_run
    )

    clearance_mm = gap_mm(cylinder(), T_room_cylinder, plane(), T_room_plane)

    assert clearance_mm == pytest.approx(expected_mm, rel=0.0, abs=ROUND_OFF_MM)


@given(T_room_capsule=poses, T_room_ball=poses)
def test_capsule_clears_a_ball_by_the_distance_from_its_axis_less_both_radii(
    T_room_capsule: FloatArray, T_room_ball: FloatArray
) -> None:
    centre_mm = in_frame(T_room_capsule, T_room_ball[:3, 3])
    along_mm = float(np.clip(centre_mm[2], -ROD_HALF_LENGTH, ROD_HALF_LENGTH))
    from_axis_mm = np.linalg.norm(centre_mm - [0.0, 0.0, along_mm])
    expected_mm = from_axis_mm - CAPSULE_RADIUS - BALL_RADIUS

    clearance_mm = gap_mm(capsule(), T_room_capsule, ball(), T_room_ball)

    assert clearance_mm == pytest.approx(expected_mm, rel=0.0, abs=ROUND_OFF_MM)


@given(T_room_box=poses, T_room_ball=poses)
def test_box_clears_a_ball_by_the_distance_of_its_centre_less_its_radius(
    T_room_box: FloatArray, T_room_ball: FloatArray
) -> None:
    outside_mm = np.abs(in_frame(T_room_box, T_room_ball[:3, 3])) - BLOCK_HALF_SIZE
    beyond_mm = np.linalg.norm(np.maximum(outside_mm, 0.0))
    within_mm = min(float(outside_mm.max()), 0.0)
    expected_mm = beyond_mm + within_mm - BALL_RADIUS

    clearance_mm = gap_mm(block(), T_room_box, ball(), T_room_ball)

    assert clearance_mm == pytest.approx(expected_mm, rel=0.0, abs=ROUND_OFF_MM)


@given(T_room_cylinder=poses, T_room_ball=poses)
def test_cylinder_clears_a_ball_by_the_distance_of_its_centre_less_its_radius(
    T_room_cylinder: FloatArray, T_room_ball: FloatArray
) -> None:
    centre_mm = in_frame(T_room_cylinder, T_room_ball[:3, 3])
    outside_mm = np.array(
        [
            np.hypot(centre_mm[0], centre_mm[1]) - CYLINDER_RADIUS,
            abs(centre_mm[2]) - ROD_HALF_LENGTH,
        ]
    )
    beyond_mm = np.linalg.norm(np.maximum(outside_mm, 0.0))
    within_mm = min(float(outside_mm.max()), 0.0)
    expected_mm = beyond_mm + within_mm - BALL_RADIUS

    clearance_mm = gap_mm(cylinder(), T_room_cylinder, ball(), T_room_ball)

    assert clearance_mm == pytest.approx(expected_mm, rel=0.0, abs=ROUND_OFF_MM)


# --- Which shapes count -----------------------------------------------------------


def test_obstacles_are_the_floor_couch_phantom_and_imagers(
    scene: mujoco.MjModel, imaging: ImagingModel, scene_config: SceneConfig
) -> None:
    by_look = obstacles_by_look(scene, scene_config)

    by_role = shapes_with_role(scene, ShapeRole.OBSTACLE)

    # Floor, couch top, pedestal, phantom and its support, then a source
    # housing and a detector panel for each imager.
    assert len(by_look) == 5 + 2 * len(imaging.cameras)
    np.testing.assert_array_equal(by_role, by_look)


def test_arm_shapes_are_those_on_the_arm_bodies(scene: mujoco.MjModel) -> None:
    on_arm = shapes_on(scene, BASE_BODY, TOOL_BODY)

    assert scene.body(TOOL_BODY).id - scene.body(BASE_BODY).id == JOINT_COUNT + 1
    np.testing.assert_array_equal(shapes_with_role(scene, ShapeRole.ARM), on_arm)


def test_markers_beams_and_rays_are_decorations(
    scene: mujoco.MjModel,
    nodes: NodeSet,
    imaging: ImagingModel,
    scene_config: SceneConfig,
) -> None:
    drawn_only = np.concatenate(
        [
            coloured(scene, scene_config.nodes.marker_rgba),
            coloured(scene, scene_config.beams.rgba),
            coloured(scene, scene_config.beams.active_rgba),
            coloured(scene, scene_config.imagers.central_ray_rgba),
            coloured(scene, scene_config.phantom.target_rgba),
        ]
    )

    decorations = shapes_with_role(scene, ShapeRole.DECORATION)

    assert len(drawn_only) == 2 * len(nodes) + len(imaging.cameras) + 1
    np.testing.assert_array_equal(decorations, np.sort(drawn_only))


def test_every_shape_has_one_of_the_three_roles(scene: mujoco.MjModel) -> None:
    counted = sum(len(shapes_with_role(scene, role)) for role in ShapeRole)

    assert counted == scene.ngeom


def test_moving_arm_shapes_leave_out_only_the_base_column(
    scene: mujoco.MjModel,
) -> None:
    on_arm = shapes_on(scene, BASE_BODY, TOOL_BODY)
    on_base = np.flatnonzero(scene.geom_bodyid == scene.body(BASE_BODY).id)

    moving = moving_arm_shapes(scene)

    assert len(on_base) == 1
    np.testing.assert_array_equal(moving, np.setdiff1d(on_arm, on_base))


def test_base_column_does_not_count_though_it_stands_on_the_floor(
    scene: mujoco.MjModel, node_plan: NodePlan, scene_config: SceneConfig
) -> None:
    joints_rad = node_plan.joints_rad[scene_config.posed_node]
    data = pose_scene(scene, joints_rad)
    column = int(np.flatnonzero(scene.geom_bodyid == scene.body(BASE_BODY).id)[0])
    floor = int(np.flatnonzero(scene.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)[0])

    column_gap_mm = shape_gap_mm(scene, data, column, floor)

    assert column_gap_mm == pytest.approx(0.0, rel=0.0, abs=ROUND_OFF_MM)
    assert arm_clearance_mm(scene, joints_rad) > column_gap_mm + ROUND_OFF_MM


def test_decorations_do_not_count_though_the_arm_passes_through_them(
    scene: mujoco.MjModel, node_plan: NodePlan, scene_config: SceneConfig
) -> None:
    # The linac always holds the marker and the beam of its own node, and at
    # some nodes the arm reaches across the central ray of an imager.
    posed = scene_config.posed_node
    moving = moving_arm_shapes(scene)
    rays = coloured(scene, scene_config.imagers.central_ray_rgba)
    own = np.concatenate(
        [
            coloured(scene, scene_config.beams.active_rgba),
            coloured(scene, scene_config.nodes.marker_rgba)[[posed]],
        ]
    )

    def deepest_mm(joints_rad: FloatArray, decorations: ShapeIds) -> float:
        data = pose_scene(scene, joints_rad)
        return min(
            shape_gap_mm(scene, data, int(shape), int(decoration))
            for shape in moving
            for decoration in decorations
        )

    ray_gap_mm = np.array([deepest_mm(joints, rays) for joints in node_plan.joints_rad])
    crossing = int(ray_gap_mm.argmin())

    assert deepest_mm(node_plan.joints_rad[posed], own) < 0.0
    assert arm_clearance_mm(scene, node_plan.joints_rad[posed]) > 0.0
    assert ray_gap_mm[crossing] < 0.0
    assert arm_clearance_mm(scene, node_plan.joints_rad[crossing]) > 0.0


@given(fractions=unit_fractions)
def test_decorations_of_the_scene_change_no_clearance(
    arm: RobotModel,
    solids: mujoco.MjModel,
    scene: mujoco.MjModel,
    fractions: list[float],
) -> None:
    # The solids alone, which node planning checks, against the same solids
    # with every marker, beam and ray of the picture added.
    span_rad = arm.joint_upper_rad - arm.joint_lower_rad
    joints_rad = arm.joint_lower_rad + np.array(fractions) * span_rad

    assert len(shapes_with_role(solids, ShapeRole.DECORATION)) == 0
    assert solids.ngeom < scene.ngeom
    assert arm_clearance_mm(solids, joints_rad) == arm_clearance_mm(scene, joints_rad)


def test_scene_without_an_obstacle_or_a_moving_shape_has_unbounded_clearance() -> None:
    carried = (block(), pose((0, 0, 500)))
    fixed = (ball(), pose())

    assert posed_clearance_mm(*small_scene(carried, None)) == np.inf
    assert posed_clearance_mm(*small_scene(None, fixed)) == np.inf
    assert posed_clearance_mm(*small_scene(carried, fixed)) == pytest.approx(
        100.0, rel=0.0, abs=ROUND_OFF_MM
    )


def test_clearance_follows_the_state_it_is_given() -> None:
    # A bar reaching 600 along x from a hinge about z at the room origin, 100
    # wide, and a ball of radius 100 centred 1000 along y. At rest the bar
    # passes the ball 950 from its centre; swung a quarter turn towards +y it
    # points at the ball and its end is 400 from the centre.
    def bar(body: mujoco.MjsBody, role: ShapeRole) -> None:
        add_box(body, (300.0, 0.0, 0.0), (300.0, 50.0, 50.0), GREY, role)

    scene, data = small_scene((bar, pose()), (ball(), pose((0, 1000, 0))))
    at_rest_mm = posed_clearance_mm(scene, data)
    data.qpos[0] = np.pi / 2.0
    mujoco.mj_forward(scene, data)

    swung_mm = posed_clearance_mm(scene, data)

    assert at_rest_mm == pytest.approx(850.0, rel=0.0, abs=ROUND_OFF_MM)
    assert swung_mm == pytest.approx(300.0, rel=0.0, abs=ROUND_OFF_MM)


# --- Clearance of the arm in the shipped room -------------------------------------


@given(fractions=unit_fractions)
def test_arm_clearance_is_the_smallest_gap_between_the_arm_and_the_room(
    arm: RobotModel,
    scene: mujoco.MjModel,
    scene_config: SceneConfig,
    fractions: list[float],
) -> None:
    span_rad = arm.joint_upper_rad - arm.joint_lower_rad
    joints_rad = arm.joint_lower_rad + np.array(fractions) * span_rad
    data = pose_scene(scene, joints_rad)
    on_arm = shapes_on(scene, BASE_BODY, TOOL_BODY)
    moving = on_arm[scene.geom_bodyid[on_arm] != scene.body(BASE_BODY).id]
    smallest_m = min(
        mujoco.mj_geomDistance(scene, data, int(shape), int(obstacle), FAR_M, None)
        for shape in moving
        for obstacle in obstacles_by_look(scene, scene_config)
    )

    clearance_mm = arm_clearance_mm(scene, joints_rad)

    assert clearance_mm == pytest.approx(
        MM_PER_M * smallest_m, rel=0.0, abs=ROUND_OFF_MM
    )


@pytest.mark.parametrize(
    ("height_mm", "expected_mm"),
    [
        # The collimator ends 240 below the source: 100 above the couch top.
        (340.0, 100.0),
        # Source 35 into the 70 thick couch top: the housing, which ends at
        # the source, comes free 35 up and the collimator 35 down.
        (-35.0, -35.0),
        # Source 20 into the couch top: the collimator has 50 left to go down.
        (-20.0, -50.0),
    ],
)
def test_linac_held_upright_over_the_couch_clears_it_by_the_gap_worked_out_by_hand(
    room_parts: RoomParts,
    scene: mujoco.MjModel,
    height_mm: float,
    expected_mm: float,
) -> None:
    arm, ik, node_config, scene_config = room_parts
    source_mm = np.array([*OVER_THE_COUCH_XY, node_config.couch.top_z_mm + height_mm])
    joints_rad = upright_linac_joints(arm, ik, source_mm)

    clearance_mm = arm_clearance_mm(scene, joints_rad)

    assert scene_config.linac.collimator_length_mm == 240.0
    assert scene_config.couch.thickness_mm == 70.0
    assert clearance_mm == pytest.approx(
        expected_mm, rel=0.0, abs=PLACEMENT_TOLERANCE_MM
    )


@pytest.mark.parametrize(
    ("height_mm", "expected_mm"),
    [
        # The collimator ends 240 below the source: 100 above the floor.
        (340.0, 100.0),
        # A plane is left by its near side only: the collimator end is 140
        # under the floor.
        (100.0, -140.0),
        # Source 35 under the floor, the collimator end 275.
        (-35.0, -275.0),
    ],
)
def test_linac_held_upright_over_the_floor_clears_it_by_the_gap_worked_out_by_hand(
    room_parts: RoomParts,
    scene: mujoco.MjModel,
    height_mm: float,
    expected_mm: float,
) -> None:
    arm, ik, _, scene_config = room_parts
    floor_z_mm = arm.T_room_base[2, 3]
    source_mm = np.array([*OVER_THE_FLOOR_XY, floor_z_mm + height_mm])
    joints_rad = upright_linac_joints(arm, ik, source_mm)

    clearance_mm = arm_clearance_mm(scene, joints_rad)

    assert scene_config.linac.collimator_length_mm == 240.0
    assert clearance_mm == pytest.approx(
        expected_mm, rel=0.0, abs=PLACEMENT_TOLERANCE_MM
    )


def test_no_node_posture_clears_the_room_by_more_than_the_collimator_clears_the_phantom(
    scene: mujoco.MjModel,
    nodes: NodeSet,
    node_plan: NodePlan,
    scene_config: SceneConfig,
) -> None:
    # Every shipped beam is aimed at the centre of the phantom from 800 away,
    # so the flat end of the 240 long collimator faces the phantom of radius
    # 100 squarely, 460 from it.
    to_target_mm = np.linalg.norm(nodes.aim_mm - nodes.source_mm, axis=1)
    np.testing.assert_allclose(to_target_mm, 800.0, rtol=0.0, atol=ROUND_OFF_MM)
    assert scene_config.linac.collimator_length_mm == 240.0
    assert scene_config.phantom.radius_mm == 100.0

    clearance_mm = np.array(
        [arm_clearance_mm(scene, joints_rad) for joints_rad in node_plan.joints_rad]
    )

    assert clearance_mm.max() == pytest.approx(
        460.0, rel=0.0, abs=PLACEMENT_TOLERANCE_MM
    )


@pytest.mark.parametrize(
    ("camera_z_axis", "expected_mm"),
    [
        # Central ray downwards: the source housing, 320 along the ray, is on
        # top, its upper face 160 above the X-ray source.
        (-1.0, 60.0),
        # Central ray upwards: the detector panel is on top, 600 above the
        # X-ray source with half of its 16 thickness beyond that.
        (1.0, 60.0),
    ],
)
def test_linac_held_upright_over_an_imager_clears_its_nearest_part(
    room_parts: RoomParts,
    imaging: ImagingModel,
    camera_z_axis: float,
    expected_mm: float,
) -> None:
    arm, ik, node_config, scene_config = room_parts
    floor_z_mm = arm.T_room_base[2, 3]
    source_mm = np.array([*OVER_THE_FLOOR_XY, floor_z_mm + 1100.0])
    top_face_mm = 160.0 if camera_z_axis < 0.0 else 608.0
    x_ray_source_mm = source_mm - [0.0, 0.0, 240.0 + expected_mm + top_face_mm]
    camera = replace(
        imaging.cameras[0],
        T_room_camera=make_transform(
            np.diag([1.0, camera_z_axis, camera_z_axis]), x_ray_source_mm
        ),
        source_to_detector_mm=600.0,
    )
    one_imager = RoomLayout(arm, node_config.couch, (camera,))
    joints_rad = upright_linac_joints(arm, ik, source_mm)

    clearance_mm = arm_clearance_mm(build_solids(one_imager, scene_config), joints_rad)

    assert scene_config.imagers.source_housing_size_mm[2] == 320.0
    assert scene_config.imagers.detector_thickness_mm == 16.0
    assert clearance_mm == pytest.approx(
        expected_mm, rel=0.0, abs=PLACEMENT_TOLERANCE_MM
    )


def test_arm_clearance_rejects_joints_of_the_wrong_shape(scene: mujoco.MjModel) -> None:
    with pytest.raises(ValueError, match="joint angles"):
        arm_clearance_mm(scene, np.zeros(JOINT_COUNT - 1))


# --- The posture check ------------------------------------------------------------


def test_check_accepts_a_posture_with_exactly_the_required_clearance(
    scene: mujoco.MjModel, node_plan: NodePlan
) -> None:
    joints_rad = node_plan.joints_rad[0]
    clearance_mm = arm_clearance_mm(scene, joints_rad)

    at_the_limit = clearance_check(scene, clearance_mm)
    just_beyond = clearance_check(scene, float(np.nextafter(clearance_mm, np.inf)))

    assert at_the_limit(joints_rad) is True
    assert just_beyond(joints_rad) is False


def test_check_compares_each_posture_with_the_required_clearance(
    room_parts: RoomParts,
    scene: mujoco.MjModel,
) -> None:
    # Held 290, 291 and 289 above the couch top, the collimator clears it by
    # 50, 51 and 49: the first two keep a clearance of 50 and the last does not.
    arm, ik, node_config, _ = room_parts
    top_z_mm = node_config.couch.top_z_mm

    def joints_at(height_mm: float) -> FloatArray:
        source_mm = np.array([*OVER_THE_COUCH_XY, top_z_mm + height_mm])
        return upright_linac_joints(arm, ik, source_mm)

    is_clear = clearance_check(scene, 50.0 - PLACEMENT_TOLERANCE_MM)

    assert is_clear(joints_at(290.0))
    assert is_clear(joints_at(291.0))
    assert not is_clear(joints_at(289.0))
    assert not clearance_check(scene, 52.0)(joints_at(291.0))
