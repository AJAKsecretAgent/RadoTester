"""3D scene: the compiled MuJoCo model against the numpy model, and the renders."""

import struct
from dataclasses import replace
from pathlib import Path

import matplotlib
import mujoco
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from matplotlib.image import imread
from numpy.typing import NDArray
from pydantic import ValidationError

from radotester.configio import PoseConfig
from radotester.errors.kinematic import KinematicError, perturbed_model
from radotester.imaging.model import ImagingModel, PinholeCamera
from radotester.imaging.projection import pixel_rays
from radotester.kinematics.forward import forward_kinematics, link_transforms
from radotester.kinematics.model import JOINT_COUNT, RobotModel
from radotester.nodes.nodeset import CouchConfig, NodeConfig, NodeSet, with_aim_offsets
from radotester.nodes.planning import NodePlan
from radotester.room import Room
from radotester.transforms import FloatArray, invert_transform, make_transform
from radotester.viz.arm import BASE_BODY, TOOL_BODY, link_body_name
from radotester.viz.clearance import arm_clearance_mm, shape_gap_mm, shapes_with_role
from radotester.viz.primitives import Colour, ShapeRole, millimetres
from radotester.viz.render import (
    RgbImage,
    free_camera,
    render_node,
    render_scene,
    write_png,
)
from radotester.viz.scene import (
    RoomLayout,
    build_scene,
    build_solids,
    imager_body_name,
    mujoco_link_transforms,
    mujoco_tool_transform,
    pose_scene,
)
from radotester.viz.scene_config import (
    CameraConfig,
    ImagerStyle,
    LightConfig,
    SceneConfig,
)

# MuJoCo and the numpy model must agree to this distance, in mm, at every
# frame origin: rounding error of double precision over a few metres of reach.
POSITION_TOLERANCE_MM = 1e-9
# Largest allowed difference between matching rotation matrix entries.
ROTATION_TOLERANCE = 1e-12
# The posed arm must put the source on its node and the beam through the
# target to within a micrometre, far tighter than anything visible.
POSED_NODE_TOLERANCE_MM = 1e-3
# Colours are stored by MuJoCo in single precision.
COLOUR_TOLERANCE = 1e-6
# The renderer camera holds its position in single precision: about 1e-3 mm
# at the few metres the camera stands from the room origin.
CAMERA_TOLERANCE_MM = 1e-2
# Largest allowed difference between components of two unit vectors held in
# single precision.
DIRECTION_TOLERANCE = 1e-6
# MuJoCo finds the distance between a cylinder and a box by iteration,
# stopped at 1e-6 of the scene's length unit, the metre.
RAY_START_TOLERANCE_MM = 1e-3
# A link length change far below the shortest rod MuJoCo accepts (1e-4 mm).
TINY_LENGTH_MM = 1e-6
# Grid lines are located to about two pixels of the top-down floor render.
GRID_VIEW_PX = 600
GRID_VIEW_FOV_DEG = 40.0
GRID_TOLERANCE_PX = 2.0
# Where the floor is moved to for the grid render, room frame, mm: far enough
# that nothing stands on it or shades it.
BARE_FLOOR_CENTRE_XY_MM = (20_000.0, 0.0)
# A grid line is a dip of at least this share of the deepest dip below the
# plain floor level.
GRID_LINE_DEPTH = 0.35

# Share of the half width and of the half height of the hero image that must
# stay empty around everything the picture has to show.
FRAME_MARGIN = 0.03
# A pixel shows an imager when its green and blue both exceed its red by this
# factor and its green is not below its blue. The imager colours hold about
# three times as much green and blue as red or more, with a little more green
# than blue, and shading scales the three alike. The only other colour of the scene
# with so little red, that of the node markers, is far more blue than green.
IMAGER_TINT = 2.0
# A pixel shows the phantom when its blue exceeds its red, and its red its
# green, by this factor each. The phantom colour holds about 1.5 times as much
# red as green and 1.7 times as much blue as red; shading scales the three
# alike and the white page behind the translucent phantom lowers both ratios
# to about 1.4 and 1.55. No other colour of the scene has green as its weakest
# component by such a margin.
PHANTOM_TINT = 1.2
# Where the phantom is looked for: offsets from the target, across and up the
# picture, in units of the phantom radius. All lie in the lower half of the
# disc the phantom shows as, where no beam is drawn over it, and to either
# side of the support and of the central rays that leave through its base.
PHANTOM_SAMPLES = ((-0.5, -0.5), (0.5, -0.5), (-0.7, -0.2), (0.7, -0.2))
# A pixel shows the highlighted beam when its red exceeds its green and its
# blue by this factor. The colour of that beam holds about eight times as much
# red as green or blue; the plain beams, which are orange, less than twice as
# much red as green.
ACTIVE_BEAM_TINT = 3.0
# Where the highlighted beam is looked for: shares of the stretch between the
# end of the collimator and the surface of the phantom.
BEAM_SAMPLES = (0.25, 0.5, 0.75)
# A pixel shows a beam when its red exceeds its green, and its green its blue,
# by this factor each. A plain beam is orange and translucent: over the white
# page it shows about 1.2 times as much red as green and 1.3 times as much
# green as blue. The solids of the scene are grey, blue, green or violet, none
# of which has its components in that order.
BEAM_TINT = 1.1
# A pixel shows a node marker when its blue exceeds its green, and its green
# its red, by this factor each. The marker colour holds about 1.7 times as
# much blue as green and 3.6 times as much green as red. The linac housing,
# the only other shape more blue than green than red, stays below 1.15.
MARKER_TINT = 1.3
# Where a marker is looked for: this share of its radius behind the source, on
# the side away from the aim point, where its own beam is not drawn over it.
MARKER_SAMPLE_SHARE = 0.5
# Shapes drawn for one imager: source housing, detector panel, central ray.
SHAPES_PER_IMAGER = 3
# Corners of a rectangle as signs along its two axes.
CORNER_SIGNS = ((-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0))
# The planned target centre, typed by hand from the definition of the room
# frame: its origin.
ROOM_ORIGIN_MM = np.zeros(3)
# A PNG file that holds an image and its resolution and nothing else.
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
BARE_PNG_CHUNKS = {b"IHDR", b"pHYs", b"IDAT", b"IEND"}

unit_fractions = st.lists(
    st.floats(min_value=0.0, max_value=1.0), min_size=JOINT_COUNT, max_size=JOINT_COUNT
)


def joints_at(arm: RobotModel, fraction: float) -> FloatArray:
    """Return the joint vector at a fraction of the way through every range."""
    return arm.joint_lower_rad + fraction * (arm.joint_upper_rad - arm.joint_lower_rad)


def coloured(scene: mujoco.MjModel, rgba: Colour) -> NDArray[np.intp]:
    """Return the ids of the shapes drawn in exactly the colour ``rgba``."""
    same = np.isclose(scene.geom_rgba, rgba, rtol=0.0, atol=COLOUR_TOLERANCE)
    return np.flatnonzero(same.all(axis=1))


def of_type(
    scene: mujoco.MjModel, geoms: NDArray[np.intp], *kinds: mujoco.mjtGeom
) -> NDArray[np.intp]:
    """Return those of ``geoms`` whose shape is one of ``kinds``."""
    return geoms[np.isin(scene.geom_type[geoms], kinds)]


def rod_ends_mm(scene: mujoco.MjModel, data: mujoco.MjData, geom: int) -> FloatArray:
    """Return both ends of a capsule or cylinder in the room frame, shape (2, 3)."""
    axis = data.geom_xmat[geom].reshape(3, 3)[:, 2]
    half_m = scene.geom_size[geom, 1] * axis
    centre_m = data.geom_xpos[geom]
    return millimetres([centre_m - half_m, centre_m + half_m])


def in_frame(T_room_frame: FloatArray, points_room_mm: FloatArray) -> FloatArray:
    """Express room-frame points, shape (n, 3) in mm, in another frame."""
    T_frame_room = invert_transform(T_room_frame)
    points: FloatArray = points_room_mm @ T_frame_room[:3, :3].T + T_frame_room[:3, 3]
    return points


def same_segment(ends_mm: FloatArray, expected_mm: FloatArray) -> bool:
    """Return whether two segments, each of shape (2, 3) in mm, coincide."""
    direct = np.abs(ends_mm - expected_mm).max()
    swapped = np.abs(ends_mm[::-1] - expected_mm).max()
    return bool(min(direct, swapped) < POSITION_TOLERANCE_MM)


def with_section(config: SceneConfig, section: str, **changes: object) -> SceneConfig:
    """Return a validated copy of ``config`` with fields of one section replaced."""
    document = config.model_dump()
    document[section] |= changes
    return SceneConfig.model_validate(document)


def arm_shapes(scene: mujoco.MjModel) -> NDArray[np.intp]:
    """Return the ids of the shapes carried by the arm, base column to linac."""
    first, last = scene.body(BASE_BODY).id, scene.body(TOOL_BODY).id
    assert last - first == JOINT_COUNT + 1
    on_arm = (scene.geom_bodyid >= first) & (scene.geom_bodyid <= last)
    return np.flatnonzero(on_arm)


def imager_shapes(
    scene: mujoco.MjModel, index: int, rgba: Colour, kind: mujoco.mjtGeom
) -> NDArray[np.intp]:
    """Return the shapes of imager ``index`` of one colour and one geom type."""
    on_imager = np.flatnonzero(
        scene.geom_bodyid == scene.body(imager_body_name(index)).id
    )
    return of_type(scene, np.intersect1d(coloured(scene, rgba), on_imager), kind)


def box_corners_mm(scene: mujoco.MjModel, data: mujoco.MjData, geom: int) -> FloatArray:
    """Return the corners of the mid-plane of a box across its third axis.

    Room frame, mm, shape (4, 3), in the order of ``CORNER_SIGNS`` along the
    first and second axes of the box.
    """
    axes = data.geom_xmat[geom].reshape(3, 3)
    centre_mm = millimetres(data.geom_xpos[geom])
    half_mm = millimetres(scene.geom_size[geom])
    return np.array(
        [
            centre_mm + along * half_mm[0] * axes[:, 0] + up * half_mm[1] * axes[:, 1]
            for along, up in CORNER_SIGNS
        ]
    )


def detector_corners_mm(camera: PinholeCamera) -> FloatArray:
    """Return the corners of the detector area of a camera in the room frame.

    The outer corner of each corner pixel is followed along its ray, as the
    imaging model casts it, to the detector plane. Shape (4, 3), mm, in the
    order of ``CORNER_SIGNS`` along detector u and v.
    """
    columns, rows = camera.detector_size_px
    edges_px = {-1.0: (-0.5, -0.5), 1.0: (columns - 0.5, rows - 0.5)}
    corners_px = np.array(
        [[edges_px[along][0], edges_px[up][1]] for along, up in CORNER_SIGNS]
    )
    rays = pixel_rays(camera, corners_px)
    source_mm = camera.T_room_camera[:3, 3]
    along_central_ray = rays @ camera.T_room_camera[:3, 2]
    path_mm = camera.source_to_detector_mm / along_central_ray
    corners: FloatArray = source_mm + path_mm[:, np.newaxis] * rays
    return corners


def view_axes(camera: CameraConfig) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return the unit vectors along the sight line, across and up the picture."""
    sight = np.subtract(camera.target_mm, camera.position_mm)
    sight /= np.linalg.norm(sight)
    right = np.cross(sight, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    return sight, right, np.cross(right, sight)


def image_position(
    camera: CameraConfig, aspect: float, point_mm: FloatArray
) -> FloatArray:
    """Return where a perspective camera sees a room point, as (across, up).

    Both coordinates run from -1 to 1 over the image, across to the right and
    up to the top; ``aspect`` is the image width over its height. The vertical
    field of view spans the image height.
    """
    sight, right, up = view_axes(camera)
    offset_mm = np.asarray(point_mm) - np.array(camera.position_mm)
    half_height = np.tan(np.deg2rad(camera.fov_y_deg) / 2.0) * (offset_mm @ sight)
    return np.array(
        [offset_mm @ right / (aspect * half_height), offset_mm @ up / half_height]
    )


def image_pixel(config: SceneConfig, point_mm: FloatArray) -> tuple[int, int]:
    """Return the (row, column) of the rendered image that shows a room point."""
    width_px, height_px = config.image.width_px, config.image.height_px
    across, up = image_position(config.camera, width_px / height_px, point_mm)
    return (
        int(np.floor((1.0 - up) / 2.0 * height_px)),
        int(np.floor((1.0 + across) / 2.0 * width_px)),
    )


def odd_camera() -> PinholeCamera:
    """Return a camera whose every value differs from the others and from zero.

    The detector is not square, the principal point is off its centre, and the
    pose is turned about all three axes, so that a mixed-up axis, size or sign
    moves a corner of the drawn panel.
    """
    pose = PoseConfig(
        translation_mm=(900.0, -400.0, 1300.0), rotation_vector_deg=(140.0, 25.0, -35.0)
    )
    return PinholeCamera(
        T_room_camera=pose.transform(),
        source_to_detector_mm=2100.0,
        pixel_pitch_mm=0.3,
        principal_point_px=np.array([310.0, 720.0]),
        detector_size_px=(800, 1200),
    )


@pytest.fixture(scope="module")
def couch(node_config: NodeConfig) -> CouchConfig:
    return node_config.couch


@pytest.fixture(scope="module")
def cameras(imaging: ImagingModel) -> tuple[PinholeCamera, ...]:
    return imaging.cameras


@pytest.fixture(scope="module")
def odd_config(scene_config: SceneConfig) -> SceneConfig:
    """Return the shipped scene with a source housing of three different sides."""
    return with_section(
        scene_config, "imagers", source_housing_size_mm=(200.0, 260.0, 340.0)
    )


@pytest.fixture(scope="module")
def odd_cameras(cameras: tuple[PinholeCamera, ...]) -> tuple[PinholeCamera, ...]:
    return (cameras[0], odd_camera())


@pytest.fixture(scope="module")
def odd_scene(
    layout: RoomLayout,
    nodes: NodeSet,
    odd_cameras: tuple[PinholeCamera, ...],
    odd_config: SceneConfig,
) -> mujoco.MjModel:
    return build_scene(replace(layout, cameras=odd_cameras), nodes, 0, odd_config)


def render_room_node(room: Room, node: int) -> RgbImage:
    """Return the picture of a room with the arm aiming the beam of one node."""
    return render_node(room.layout, room.nodes, room.plan, node, room.scene_config)


@pytest.fixture(scope="module")
def hero_image(request: pytest.FixtureRequest, room: Room) -> RgbImage:
    request.getfixturevalue("opengl")
    return render_room_node(room, room.scene_config.posed_node)


@pytest.fixture(scope="module")
def bare_image(
    request: pytest.FixtureRequest, room: Room, solids: mujoco.MjModel
) -> RgbImage:
    """Return the solids alone, rendered at the posture of the hero image."""
    request.getfixturevalue("opengl")
    joints_rad = room.plan.joints_rad[room.scene_config.posed_node]
    return render_scene(solids, joints_rad, room.scene_config)


@given(fractions=unit_fractions)
def test_mujoco_kinematics_matches_numpy_model(
    arm: RobotModel, scene: mujoco.MjModel, fractions: list[float]
) -> None:
    span_rad = arm.joint_upper_rad - arm.joint_lower_rad
    joints_rad = arm.joint_lower_rad + np.array(fractions) * span_rad
    T_room_frame_mujoco = np.concatenate(
        [
            mujoco_link_transforms(scene, joints_rad),
            mujoco_tool_transform(scene, joints_rad)[np.newaxis],
        ]
    )
    T_room_frame_numpy = np.concatenate(
        [
            link_transforms(arm, joints_rad),
            forward_kinematics(arm, joints_rad)[np.newaxis],
        ]
    )
    difference = T_room_frame_mujoco - T_room_frame_numpy
    offset_mm = np.linalg.norm(difference[:, :3, 3], axis=1)
    assert offset_mm.max() < POSITION_TOLERANCE_MM
    assert np.abs(difference[:, :3, :3]).max() < ROTATION_TOLERANCE


def test_scene_joints_carry_the_arm_limits(
    arm: RobotModel, scene: mujoco.MjModel
) -> None:
    assert scene.nq == JOINT_COUNT
    np.testing.assert_array_equal(scene.jnt_range[:, 0], arm.joint_lower_rad)
    np.testing.assert_array_equal(scene.jnt_range[:, 1], arm.joint_upper_rad)


def test_posed_arm_aims_its_beam_from_the_node_at_the_target(
    scene: mujoco.MjModel,
    nodes: NodeSet,
    node_plan: NodePlan,
    scene_config: SceneConfig,
) -> None:
    node = scene_config.posed_node
    T_room_tool = mujoco_tool_transform(scene, node_plan.joints_rad[node])
    source_mm, beam_axis = T_room_tool[:3, 3], T_room_tool[:3, 2]
    to_target_mm = ROOM_ORIGIN_MM - source_mm
    miss_mm = np.linalg.norm(np.cross(beam_axis, to_target_mm))
    assert np.linalg.norm(source_mm - nodes.source_mm[node]) < POSED_NODE_TOLERANCE_MM
    assert miss_mm < POSED_NODE_TOLERANCE_MM
    assert beam_axis @ to_target_mm > 0.0


def test_every_node_has_one_marker_at_its_source(
    scene: mujoco.MjModel, nodes: NodeSet, scene_config: SceneConfig
) -> None:
    markers = coloured(scene, scene_config.nodes.marker_rgba)
    assert len(markers) == len(nodes)
    assert np.all(scene.geom_type[markers] == mujoco.mjtGeom.mjGEOM_SPHERE)
    assert np.all(scene.geom_bodyid[markers] == 0)
    np.testing.assert_allclose(
        millimetres(scene.geom_pos[markers]),
        nodes.source_mm,
        rtol=0.0,
        atol=POSITION_TOLERANCE_MM,
    )
    np.testing.assert_allclose(
        millimetres(scene.geom_size[markers, 0]),
        scene_config.nodes.marker_radius_mm,
        rtol=0.0,
        atol=POSITION_TOLERANCE_MM,
    )


def test_every_node_has_one_beam_from_its_source_to_its_aim_point(
    scene: mujoco.MjModel, nodes: NodeSet, scene_config: SceneConfig
) -> None:
    data = pose_scene(scene, np.zeros(JOINT_COUNT))
    plain = coloured(scene, scene_config.beams.rgba)
    active = coloured(scene, scene_config.beams.active_rgba)
    beams = np.sort(np.concatenate([plain, active]))
    assert len(beams) == len(nodes)
    assert np.all(scene.geom_type[beams] == mujoco.mjtGeom.mjGEOM_CYLINDER)
    for node, geom in enumerate(beams):
        expected_mm = np.array([nodes.source_mm[node], nodes.aim_mm[node]])
        assert same_segment(rod_ends_mm(scene, data, geom), expected_mm), node


def test_every_beam_of_a_non_isocentric_node_set_ends_at_its_own_aim_point(
    layout: RoomLayout, nodes: NodeSet, scene_config: SceneConfig
) -> None:
    # A different aim point for every node, none of them the target itself.
    scale = np.linspace(-30.0, 30.0, len(nodes))[:, np.newaxis]
    aim_mm = scale * np.array([1.0, -0.5, 0.25]) + np.array([4.0, 9.0, -6.0])
    aimed = with_aim_offsets(nodes, aim_mm)
    scene = build_scene(layout, aimed, 0, scene_config)
    data = pose_scene(scene, np.zeros(JOINT_COUNT))
    plain = coloured(scene, scene_config.beams.rgba)
    active = coloured(scene, scene_config.beams.active_rgba)
    beams = np.sort(np.concatenate([plain, active]))
    phantom = coloured(scene, scene_config.phantom.rgba)

    assert np.linalg.norm(aim_mm, axis=1).min() > 1.0
    assert len(np.unique(aim_mm, axis=0)) == len(nodes)
    assert len(beams) == len(nodes)
    for node, geom in enumerate(beams):
        expected_mm = np.array([nodes.source_mm[node], aim_mm[node]])
        assert same_segment(rod_ends_mm(scene, data, geom), expected_mm), node
    # The phantom stays on the planned target, wherever the beams are aimed.
    np.testing.assert_array_equal(scene.geom_pos[phantom], [ROOM_ORIGIN_MM])


@pytest.mark.parametrize("share", [0.0, 0.4, 1.0])
def test_only_the_beam_of_the_active_node_is_highlighted(
    layout: RoomLayout, nodes: NodeSet, scene_config: SceneConfig, share: float
) -> None:
    active_node = round(share * (len(nodes) - 1))
    scene = build_scene(layout, nodes, active_node, scene_config)
    data = pose_scene(scene, np.zeros(JOINT_COUNT))
    style = scene_config.beams
    active = coloured(scene, style.active_rgba)
    assert len(active) == 1
    expected_mm = np.array([nodes.source_mm[active_node], nodes.aim_mm[active_node]])
    assert same_segment(rod_ends_mm(scene, data, active[0]), expected_mm)
    radius_mm = millimetres(scene.geom_size[active[0], 0])
    assert radius_mm == pytest.approx(style.active_radius_mm, rel=0.0, abs=1e-9)
    plain = coloured(scene, style.rgba)
    assert len(plain) == len(nodes) - 1
    np.testing.assert_allclose(
        millimetres(scene.geom_size[plain, 0]),
        style.radius_mm,
        rtol=0.0,
        atol=POSITION_TOLERANCE_MM,
    )


def test_shipped_scene_highlights_the_beam_of_the_posed_node(
    scene: mujoco.MjModel, nodes: NodeSet, scene_config: SceneConfig
) -> None:
    data = pose_scene(scene, np.zeros(JOINT_COUNT))
    node = scene_config.posed_node
    active = coloured(scene, scene_config.beams.active_rgba)
    expected_mm = np.array([nodes.source_mm[node], nodes.aim_mm[node]])
    assert len(active) == 1
    assert same_segment(rod_ends_mm(scene, data, active[0]), expected_mm)


def test_link_shapes_join_consecutive_frame_origins(
    arm: RobotModel, scene: mujoco.MjModel, scene_config: SceneConfig
) -> None:
    joints_rad = joints_at(arm, 0.3)
    data = pose_scene(scene, joints_rad)
    origins_mm = np.concatenate(
        [arm.T_room_base[np.newaxis, :3, 3], link_transforms(arm, joints_rad)[:, :3, 3]]
    )
    rods = of_type(
        scene,
        coloured(scene, scene_config.arm.link_rgba),
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        mujoco.mjtGeom.mjGEOM_CYLINDER,
    )
    links = scene.geom_bodyid[rods] - scene.body(BASE_BODY).id
    assert set(links) <= set(range(JOINT_COUNT))
    drawn_mm = np.zeros(JOINT_COUNT)
    touches = np.zeros((JOINT_COUNT, 2), dtype=np.bool_)
    for geom, link in zip(rods, links, strict=True):
        ends_mm = rod_ends_mm(scene, data, geom)
        drawn_mm[link] += np.linalg.norm(ends_mm[1] - ends_mm[0])
        for end in (0, 1):
            gap_mm = np.linalg.norm(ends_mm - origins_mm[link + end], axis=1).min()
            touches[link, end] |= gap_mm < POSITION_TOLERANCE_MM
    expected_mm = np.abs(arm.a_mm) + np.abs(arm.d_mm)
    np.testing.assert_allclose(
        drawn_mm, expected_mm, rtol=0.0, atol=POSITION_TOLERANCE_MM
    )
    assert touches[expected_mm > 0.0].all()
    np.testing.assert_allclose(
        millimetres(scene.geom_size[rods, 0]),
        np.array(scene_config.arm.link_radius_mm)[links],
        rtol=0.0,
        atol=POSITION_TOLERANCE_MM,
    )
    # The base link is a flat-ended column; every other link has round ends.
    # A link whose two frame origins coincide has no rod at all.
    on_base_link = links == 0
    assert set(links) == set(np.flatnonzero(expected_mm > 0.0))
    assert on_base_link.any()
    assert np.count_nonzero(~on_base_link) >= JOINT_COUNT - 2
    assert np.all(scene.geom_type[rods[on_base_link]] == mujoco.mjtGeom.mjGEOM_CYLINDER)
    assert np.all(scene.geom_type[rods[~on_base_link]] == mujoco.mjtGeom.mjGEOM_CAPSULE)


def test_every_joint_has_a_housing_of_its_own_size_along_its_axis(
    arm: RobotModel, scene: mujoco.MjModel, scene_config: SceneConfig
) -> None:
    joints_rad = joints_at(arm, 0.3)
    data = pose_scene(scene, joints_rad)
    T_room_link = link_transforms(arm, joints_rad)
    style = scene_config.arm
    assert len(set(style.joint_radius_mm)) == JOINT_COUNT
    assert len(set(style.joint_half_length_mm)) == JOINT_COUNT
    for joint in range(JOINT_COUNT):
        body = scene.body(link_body_name(joint + 1)).id
        housing = np.intersect1d(
            coloured(scene, style.joint_rgba), np.flatnonzero(scene.geom_bodyid == body)
        )
        assert len(housing) == 1
        assert scene.geom_type[housing[0]] == mujoco.mjtGeom.mjGEOM_CYLINDER
        half_mm = style.joint_half_length_mm[joint]
        ends_mm = in_frame(T_room_link[joint], rod_ends_mm(scene, data, housing[0]))
        assert same_segment(
            ends_mm, np.array([[0.0, 0.0, -half_mm], [0.0, 0.0, half_mm]])
        )
        assert millimetres(scene.geom_size[housing[0], 0]) == pytest.approx(
            style.joint_radius_mm[joint], rel=0.0, abs=POSITION_TOLERANCE_MM
        )


def test_no_shape_of_the_base_link_reaches_under_the_floor(
    scene: mujoco.MjModel,
) -> None:
    data = pose_scene(scene, np.zeros(JOINT_COUNT))
    floor = int(np.flatnonzero(scene.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)[0])
    on_base = np.flatnonzero(scene.geom_bodyid == scene.body(BASE_BODY).id)
    assert len(on_base) > 0
    for geom in on_base:
        height_mm = shape_gap_mm(scene, data, int(geom), floor)
        assert height_mm > -POSITION_TOLERANCE_MM


def test_linac_housing_is_behind_the_source_and_the_collimator_in_front(
    arm: RobotModel, scene: mujoco.MjModel, scene_config: SceneConfig
) -> None:
    joints_rad = joints_at(arm, 0.3)
    data = pose_scene(scene, joints_rad)
    T_room_tool = forward_kinematics(arm, joints_rad)
    style = scene_config.linac
    on_tool = np.flatnonzero(scene.geom_bodyid == scene.body(TOOL_BODY).id)
    housing = np.intersect1d(
        of_type(scene, coloured(scene, style.housing_rgba), mujoco.mjtGeom.mjGEOM_BOX),
        on_tool,
    )
    collimator = np.intersect1d(coloured(scene, style.collimator_rgba), on_tool)
    assert len(housing) == 1
    assert len(collimator) == 1
    centre_mm = in_frame(T_room_tool, millimetres(data.geom_xpos[housing]))[0]
    box_axes = data.geom_xmat[housing[0]].reshape(3, 3)
    half_width_mm = style.housing_width_mm / 2.0
    np.testing.assert_allclose(
        box_axes, T_room_tool[:3, :3], rtol=0.0, atol=ROTATION_TOLERANCE
    )
    np.testing.assert_allclose(
        centre_mm,
        [0.0, 0.0, -style.housing_length_mm / 2.0],
        rtol=0.0,
        atol=POSITION_TOLERANCE_MM,
    )
    # Square across the beam, its length along it.
    np.testing.assert_allclose(
        millimetres(scene.geom_size[housing[0]]),
        [half_width_mm, half_width_mm, style.housing_length_mm / 2.0],
        rtol=0.0,
        atol=POSITION_TOLERANCE_MM,
    )
    assert style.housing_width_mm != style.housing_length_mm
    ends_mm = in_frame(T_room_tool, rod_ends_mm(scene, data, collimator[0]))
    expected_mm = np.array([np.zeros(3), [0.0, 0.0, style.collimator_length_mm]])
    assert same_segment(ends_mm, expected_mm)
    assert scene.geom_type[collimator[0]] == mujoco.mjtGeom.mjGEOM_CYLINDER
    assert millimetres(scene.geom_size[collimator[0], 0]) == pytest.approx(
        style.collimator_radius_mm, rel=0.0, abs=POSITION_TOLERANCE_MM
    )


def box_faces_mm(scene: mujoco.MjModel, geom: int) -> FloatArray:
    """Return the lower and upper faces of an unturned box of the room body.

    Room frame, mm, shape (2, 3): the least and the greatest x, y and z.
    """
    assert scene.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX
    assert scene.geom_bodyid[geom] == 0
    np.testing.assert_array_equal(scene.geom_quat[geom], [1.0, 0.0, 0.0, 0.0])
    centre_mm = millimetres(scene.geom_pos[geom])
    half_mm = millimetres(scene.geom_size[geom])
    return np.array([centre_mm - half_mm, centre_mm + half_mm])


def test_couch_top_is_the_configured_slab_under_its_top_face(
    scene: mujoco.MjModel, couch: CouchConfig, scene_config: SceneConfig
) -> None:
    style = scene_config.couch
    top = coloured(scene, style.top_rgba)
    assert len(top) == 1
    # Centred across the room, reaching back from its head end by its length,
    # and down from the couch top height by its thickness.
    expected_mm = [
        [
            -style.width_mm / 2.0,
            style.head_end_y_mm - style.length_mm,
            couch.top_z_mm - style.thickness_mm,
        ],
        [style.width_mm / 2.0, style.head_end_y_mm, couch.top_z_mm],
    ]
    np.testing.assert_allclose(
        box_faces_mm(scene, top[0]), expected_mm, rtol=0.0, atol=POSITION_TOLERANCE_MM
    )
    assert len({style.width_mm, style.length_mm, style.thickness_mm}) == 3


def test_pedestal_fills_the_height_from_the_floor_to_the_underside_of_the_couch_top(
    arm: RobotModel,
    scene: mujoco.MjModel,
    couch: CouchConfig,
    scene_config: SceneConfig,
) -> None:
    style = scene_config.couch
    pedestal = of_type(
        scene, coloured(scene, style.pedestal_rgba), mujoco.mjtGeom.mjGEOM_BOX
    )
    assert len(pedestal) == 1
    floor_z_mm = arm.T_room_base[2, 3]
    underside_z_mm = couch.top_z_mm - style.thickness_mm
    half_length_mm = style.pedestal_length_mm / 2.0
    expected_mm = [
        [
            -style.pedestal_width_mm / 2.0,
            style.pedestal_centre_y_mm - half_length_mm,
            floor_z_mm,
        ],
        [
            style.pedestal_width_mm / 2.0,
            style.pedestal_centre_y_mm + half_length_mm,
            underside_z_mm,
        ],
    ]
    np.testing.assert_allclose(
        box_faces_mm(scene, pedestal[0]),
        expected_mm,
        rtol=0.0,
        atol=POSITION_TOLERANCE_MM,
    )
    # The shipped pedestal, worked by hand: the floor is 1000 below the target
    # and the 70 thick couch top has its upper face 150 below it.
    assert floor_z_mm == -1000.0
    assert underside_z_mm == -220.0
    assert style.pedestal_width_mm != style.pedestal_length_mm


def test_phantom_is_a_sphere_about_the_room_origin_held_up_from_the_couch_top(
    scene: mujoco.MjModel, couch: CouchConfig, scene_config: SceneConfig
) -> None:
    data = pose_scene(scene, np.zeros(JOINT_COUNT))
    style = scene_config.phantom
    phantom = coloured(scene, style.rgba)
    support = of_type(
        scene, coloured(scene, style.support_rgba), mujoco.mjtGeom.mjGEOM_CYLINDER
    )
    assert len(phantom) == 1
    assert len(support) == 1
    assert scene.geom_type[phantom[0]] == mujoco.mjtGeom.mjGEOM_SPHERE
    np.testing.assert_array_equal(data.geom_xpos[phantom[0]], ROOM_ORIGIN_MM)
    assert millimetres(scene.geom_size[phantom[0], 0]) == pytest.approx(
        style.radius_mm, rel=0.0, abs=POSITION_TOLERANCE_MM
    )
    # The support stands on the couch top and ends at the underside of the
    # phantom, not inside it.
    expected_mm = np.array([[0.0, 0.0, couch.top_z_mm], [0.0, 0.0, -style.radius_mm]])
    assert same_segment(rod_ends_mm(scene, data, support[0]), expected_mm)
    assert millimetres(scene.geom_size[support[0], 0]) == pytest.approx(
        style.support_radius_mm, rel=0.0, abs=POSITION_TOLERANCE_MM
    )
    assert couch.top_z_mm < -style.radius_mm


def test_target_marker_is_a_sphere_at_the_room_origin(
    scene: mujoco.MjModel, scene_config: SceneConfig
) -> None:
    style = scene_config.phantom
    marker = of_type(
        scene, coloured(scene, style.target_rgba), mujoco.mjtGeom.mjGEOM_SPHERE
    )
    assert len(marker) == 1
    np.testing.assert_array_equal(scene.geom_pos[marker[0]], ROOM_ORIGIN_MM)
    assert millimetres(scene.geom_size[marker[0], 0]) == pytest.approx(
        style.target_radius_mm, rel=0.0, abs=POSITION_TOLERANCE_MM
    )
    assert style.target_radius_mm < style.radius_mm


@pytest.mark.parametrize(("gap_factor", "supports"), [(0.5, 0), (2.0, 1)])
def test_phantom_closer_to_the_couch_top_than_the_shortest_rod_has_no_support(
    layout: RoomLayout, scene_config: SceneConfig, gap_factor: float, supports: int
) -> None:
    style = scene_config.phantom
    gap_mm = gap_factor * scene_config.min_rod_length_mm
    top_z_mm = -style.radius_mm - gap_mm
    couch = CouchConfig(top_z_mm=top_z_mm, clearance_mm=layout.couch.clearance_mm)

    resting = build_solids(replace(layout, couch=couch), scene_config)

    support = of_type(
        resting, coloured(resting, style.support_rgba), mujoco.mjtGeom.mjGEOM_CYLINDER
    )
    assert len(support) == supports
    assert len(coloured(resting, style.rgba)) == 1


def test_solids_are_the_arm_and_the_obstacles_of_the_scene_and_nothing_else(
    solids: mujoco.MjModel, scene: mujoco.MjModel
) -> None:
    decorations = shapes_with_role(scene, ShapeRole.DECORATION)
    assert len(shapes_with_role(solids, ShapeRole.DECORATION)) == 0
    assert len(decorations) > 0
    assert solids.ngeom == scene.ngeom - len(decorations)
    assert solids.nbody == scene.nbody
    for role in (ShapeRole.ARM, ShapeRole.OBSTACLE):
        alone, drawn = shapes_with_role(solids, role), shapes_with_role(scene, role)
        assert len(alone) == len(drawn) > 0
        for field in ("geom_type", "geom_size", "geom_pos", "geom_quat", "geom_bodyid"):
            np.testing.assert_array_equal(
                getattr(solids, field)[alone], getattr(scene, field)[drawn]
            )


def test_every_shape_role_is_in_a_group_mujoco_draws_by_default(
    scene: mujoco.MjModel,
) -> None:
    drawn_by_default = np.array(mujoco.MjvOption().geomgroup)
    assert all(drawn_by_default[int(role)] == 1 for role in ShapeRole)
    assert len({int(role) for role in ShapeRole}) == len(ShapeRole)
    assert np.all(drawn_by_default[scene.geom_group] == 1)


def test_every_camera_has_one_imager_body_at_its_pose(
    odd_scene: mujoco.MjModel, odd_cameras: tuple[PinholeCamera, ...]
) -> None:
    data = pose_scene(odd_scene, np.zeros(JOINT_COUNT))
    for index, camera in enumerate(odd_cameras):
        body = odd_scene.body(imager_body_name(index)).id
        np.testing.assert_allclose(
            millimetres(data.xpos[body]),
            camera.T_room_camera[:3, 3],
            rtol=0.0,
            atol=POSITION_TOLERANCE_MM,
        )
        np.testing.assert_allclose(
            data.xmat[body].reshape(3, 3),
            camera.T_room_camera[:3, :3],
            rtol=0.0,
            atol=ROTATION_TOLERANCE,
        )
        assert np.count_nonzero(odd_scene.geom_bodyid == body) == SHAPES_PER_IMAGER
    with pytest.raises(KeyError):
        odd_scene.body(imager_body_name(len(odd_cameras)))


def test_scene_without_cameras_has_no_imager(
    layout: RoomLayout,
    nodes: NodeSet,
    scene: mujoco.MjModel,
    scene_config: SceneConfig,
) -> None:
    cameras = layout.cameras
    bare = build_scene(
        replace(layout, cameras=()), nodes, scene_config.posed_node, scene_config
    )
    assert scene.nbody - bare.nbody == len(cameras)
    assert scene.ngeom - bare.ngeom == SHAPES_PER_IMAGER * len(cameras)
    with pytest.raises(KeyError):
        bare.body(imager_body_name(0))


def test_source_housing_is_centred_on_the_x_ray_source_and_turned_with_the_camera(
    odd_scene: mujoco.MjModel,
    odd_cameras: tuple[PinholeCamera, ...],
    odd_config: SceneConfig,
) -> None:
    data = pose_scene(odd_scene, np.zeros(JOINT_COUNT))
    for index, camera in enumerate(odd_cameras):
        housing = imager_shapes(
            odd_scene,
            index,
            odd_config.imagers.source_housing_rgba,
            mujoco.mjtGeom.mjGEOM_BOX,
        )
        assert len(housing) == 1
        np.testing.assert_allclose(
            millimetres(data.geom_xpos[housing[0]]),
            camera.T_room_camera[:3, 3],
            rtol=0.0,
            atol=POSITION_TOLERANCE_MM,
        )
        np.testing.assert_allclose(
            data.geom_xmat[housing[0]].reshape(3, 3),
            camera.T_room_camera[:3, :3],
            rtol=0.0,
            atol=ROTATION_TOLERANCE,
        )
        # Half of the 200, 260 and 340 mm sides along camera x, y and z.
        np.testing.assert_allclose(
            millimetres(odd_scene.geom_size[housing[0]]),
            [100.0, 130.0, 170.0],
            rtol=0.0,
            atol=POSITION_TOLERANCE_MM,
        )


def test_detector_panel_covers_the_detector_area_of_its_camera(
    odd_scene: mujoco.MjModel,
    odd_cameras: tuple[PinholeCamera, ...],
    odd_config: SceneConfig,
) -> None:
    data = pose_scene(odd_scene, np.zeros(JOINT_COUNT))
    style = odd_config.imagers
    for index, camera in enumerate(odd_cameras):
        panel = imager_shapes(
            odd_scene, index, style.detector_rgba, mujoco.mjtGeom.mjGEOM_BOX
        )
        assert len(panel) == 1
        np.testing.assert_allclose(
            box_corners_mm(odd_scene, data, panel[0]),
            detector_corners_mm(camera),
            rtol=0.0,
            atol=POSITION_TOLERANCE_MM,
        )
        np.testing.assert_allclose(
            data.geom_xmat[panel[0]].reshape(3, 3)[:, 2],
            camera.T_room_camera[:3, 2],
            rtol=0.0,
            atol=ROTATION_TOLERANCE,
        )
        assert millimetres(odd_scene.geom_size[panel[0], 2]) == pytest.approx(
            style.detector_thickness_mm / 2.0, rel=0.0, abs=POSITION_TOLERANCE_MM
        )


def test_odd_camera_has_its_detector_off_the_central_ray() -> None:
    # The corners used as the reference above must not be symmetric about the
    # central ray, or a panel centred on the ray would pass for the real one.
    camera = odd_camera()
    foot_mm = (
        camera.T_room_camera[:3, 3]
        + camera.source_to_detector_mm * camera.T_room_camera[:3, 2]
    )
    corners_mm = detector_corners_mm(camera)
    offset_mm = np.linalg.norm(corners_mm.mean(axis=0) - foot_mm)
    sides_mm = np.linalg.norm(corners_mm[[1, 2]] - corners_mm[0], axis=1)
    # Hand-worked: the area centre is at pixel (399.5, 599.5), the principal
    # point at (310, 720), so the centre is 89.5 and -120.5 px of 0.3 mm from
    # the foot; the sides are 800 and 1200 px of 0.3 mm.
    assert offset_mm == pytest.approx(
        0.3 * np.hypot(89.5, 120.5), rel=0.0, abs=POSITION_TOLERANCE_MM
    )
    np.testing.assert_allclose(
        sides_mm, [240.0, 360.0], rtol=0.0, atol=POSITION_TOLERANCE_MM
    )


def test_shipped_detectors_face_their_sources_across_the_target(
    scene: mujoco.MjModel, scene_config: SceneConfig
) -> None:
    # Typed by hand from the layout the project describes: each X-ray source
    # is 1500 mm to one side of the target and 1500 mm above it, and its
    # detector is 3300 mm away along the line through the target. A detector
    # of 1024 pixels of 0.4 mm is 409.6 mm on a side, with its rows along +y.
    data = pose_scene(scene, np.zeros(JOINT_COUNT))
    style = scene_config.imagers
    beyond_mm = 1500.0 - 3300.0 / np.sqrt(2.0)
    for index, side in enumerate((1.0, -1.0)):
        panel = imager_shapes(
            scene, index, style.detector_rgba, mujoco.mjtGeom.mjGEOM_BOX
        )
        assert len(panel) == 1
        centre_mm = millimetres(data.geom_xpos[panel[0]])
        axes = data.geom_xmat[panel[0]].reshape(3, 3)
        to_source = np.array([side * 1500.0, 0.0, 1500.0]) - centre_mm
        np.testing.assert_allclose(
            centre_mm,
            [side * beyond_mm, 0.0, beyond_mm],
            rtol=0.0,
            atol=POSITION_TOLERANCE_MM,
        )
        np.testing.assert_allclose(
            millimetres(scene.geom_size[panel[0]]),
            [204.8, 204.8, style.detector_thickness_mm / 2.0],
            rtol=0.0,
            atol=POSITION_TOLERANCE_MM,
        )
        np.testing.assert_allclose(
            -axes[:, 2],
            to_source / np.linalg.norm(to_source),
            rtol=0.0,
            atol=ROTATION_TOLERANCE,
        )
        np.testing.assert_allclose(
            axes[:, 2],
            np.array([-side, 0.0, -1.0]) / np.sqrt(2.0),
            rtol=0.0,
            atol=ROTATION_TOLERANCE,
        )
        np.testing.assert_allclose(
            axes[:, 1], [0.0, 1.0, 0.0], rtol=0.0, atol=ROTATION_TOLERANCE
        )


def test_central_ray_runs_from_the_face_of_the_source_housing_to_the_detector(
    odd_scene: mujoco.MjModel,
    odd_cameras: tuple[PinholeCamera, ...],
    odd_config: SceneConfig,
) -> None:
    data = pose_scene(odd_scene, np.zeros(JOINT_COUNT))
    style = odd_config.imagers
    for index, camera in enumerate(odd_cameras):
        ray = imager_shapes(
            odd_scene, index, style.central_ray_rgba, mujoco.mjtGeom.mjGEOM_CYLINDER
        )
        assert len(ray) == 1
        source_mm = camera.T_room_camera[:3, 3]
        along = camera.T_room_camera[:3, 2]
        # Half of the 340 mm side of the housing along the central ray.
        face_mm = source_mm + 170.0 * along
        foot_mm = source_mm + camera.source_to_detector_mm * along
        assert same_segment(
            rod_ends_mm(odd_scene, data, ray[0]), np.array([face_mm, foot_mm])
        )
        housing = imager_shapes(
            odd_scene, index, style.source_housing_rgba, mujoco.mjtGeom.mjGEOM_BOX
        )
        # The ray starts where the housing ends: the two touch and do not overlap.
        assert shape_gap_mm(odd_scene, data, int(ray[0]), int(housing[0])) == (
            pytest.approx(0.0, rel=0.0, abs=RAY_START_TOLERANCE_MM)
        )
        assert millimetres(odd_scene.geom_size[ray[0], 0]) == pytest.approx(
            style.central_ray_radius_mm, rel=0.0, abs=POSITION_TOLERANCE_MM
        )


def test_shipped_central_rays_cross_at_the_target(
    scene: mujoco.MjModel,
    cameras: tuple[PinholeCamera, ...],
    scene_config: SceneConfig,
) -> None:
    data = pose_scene(scene, np.zeros(JOINT_COUNT))
    for index in range(len(cameras)):
        ray = imager_shapes(
            scene,
            index,
            scene_config.imagers.central_ray_rgba,
            mujoco.mjtGeom.mjGEOM_CYLINDER,
        )
        start_mm, end_mm = rod_ends_mm(scene, data, ray[0])
        along = (end_mm - start_mm) / np.linalg.norm(end_mm - start_mm)
        miss_mm = np.linalg.norm(np.cross(along, ROOM_ORIGIN_MM - start_mm))
        reached = along @ (ROOM_ORIGIN_MM - start_mm)
        assert miss_mm < POSITION_TOLERANCE_MM
        assert 0.0 < reached < np.linalg.norm(end_mm - start_mm)


def test_detector_panels_stand_clear_of_the_floor(
    scene: mujoco.MjModel,
    cameras: tuple[PinholeCamera, ...],
    scene_config: SceneConfig,
) -> None:
    data = pose_scene(scene, np.zeros(JOINT_COUNT))
    floor = int(np.flatnonzero(scene.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)[0])
    for index in range(len(cameras)):
        panel = imager_shapes(
            scene,
            index,
            scene_config.imagers.detector_rgba,
            mujoco.mjtGeom.mjGEOM_BOX,
        )
        assert shape_gap_mm(scene, data, int(panel[0]), floor) > 0.0


@pytest.mark.parametrize(
    "changes",
    [
        {"source_housing_size_mm": (220.0, 220.0)},
        {"source_housing_size_mm": (220.0, 0.0, 320.0)},
        {"detector_thickness_mm": 0.0},
        {"central_ray_radius_mm": -5.0},
        {"detector_rgba": (0.1, 0.4, 0.3)},
        {"central_ray_rgba": (0.1, 0.4, 0.3, 1.5)},
        {"unknown_key": 1.0},
    ],
)
def test_invalid_imager_style_is_rejected(
    scene_config: SceneConfig, changes: dict[str, object]
) -> None:
    ImagerStyle.model_validate(scene_config.imagers.model_dump())
    with pytest.raises(ValidationError):
        ImagerStyle.model_validate(scene_config.imagers.model_dump() | changes)


def test_floor_lies_at_the_height_of_the_arm_base(
    arm: RobotModel, scene: mujoco.MjModel, scene_config: SceneConfig
) -> None:
    floor = np.flatnonzero(scene.geom_type == mujoco.mjtGeom.mjGEOM_PLANE)
    assert len(floor) == 1
    style = scene_config.floor
    np.testing.assert_allclose(
        millimetres(scene.geom_pos[floor[0]]),
        [*style.centre_xy_mm, arm.T_room_base[2, 3]],
        rtol=0.0,
        atol=POSITION_TOLERANCE_MM,
    )
    np.testing.assert_allclose(
        millimetres(scene.geom_size[floor[0], :2]),
        style.half_size_xy_mm,
        rtol=0.0,
        atol=POSITION_TOLERANCE_MM,
    )


def test_renderer_camera_stands_at_the_configured_position(
    scene: mujoco.MjModel, scene_config: SceneConfig
) -> None:
    view = mujoco.MjvScene(scene, maxgeom=scene.ngeom)
    mujoco.mjv_updateScene(
        scene,
        pose_scene(scene, np.zeros(JOINT_COUNT)),
        mujoco.MjvOption(),
        None,
        free_camera(scene_config.camera),
        mujoco.mjtCatBit.mjCAT_ALL,
        view,
    )
    position_mm = millimetres(np.mean([eye.pos for eye in view.camera], axis=0))
    forward = np.array(view.camera[0].forward, dtype=np.float64)
    sight_mm = np.subtract(
        scene_config.camera.target_mm, scene_config.camera.position_mm
    )
    np.testing.assert_allclose(
        position_mm,
        scene_config.camera.position_mm,
        rtol=0.0,
        atol=CAMERA_TOLERANCE_MM,
    )
    np.testing.assert_allclose(
        forward,
        sight_mm / np.linalg.norm(sight_mm),
        rtol=0.0,
        atol=DIRECTION_TOLERANCE,
    )


def test_posed_arm_keeps_the_planned_clearance_from_the_room(
    scene: mujoco.MjModel,
    node_plan: NodePlan,
    node_config: NodeConfig,
    scene_config: SceneConfig,
) -> None:
    joints_rad = node_plan.joints_rad[scene_config.posed_node]

    clearance_mm = arm_clearance_mm(scene, joints_rad)

    assert node_plan.reachable[scene_config.posed_node]
    assert clearance_mm >= node_config.posture_clearance_mm


def test_posed_arm_crosses_no_central_ray(
    scene: mujoco.MjModel,
    node_plan: NodePlan,
    cameras: tuple[PinholeCamera, ...],
    scene_config: SceneConfig,
) -> None:
    # A drawn ray is not a solid, so the clearance check does not see it; the
    # picture should still not show the arm reaching through one.
    data = pose_scene(scene, node_plan.joints_rad[scene_config.posed_node])
    rays = coloured(scene, scene_config.imagers.central_ray_rgba)
    on_arm = arm_shapes(scene)
    assert len(rays) == len(cameras)
    assert len(on_arm) > JOINT_COUNT
    clearance_mm = min(
        shape_gap_mm(scene, data, int(shape), int(ray))
        for shape in on_arm
        for ray in rays
    )
    assert clearance_mm > 0.0


@pytest.mark.parametrize("delta_mm", [TINY_LENGTH_MM, -TINY_LENGTH_MM])
def test_solids_build_for_a_link_length_that_is_tiny_but_not_zero(
    layout: RoomLayout, scene_config: SceneConfig, delta_mm: float
) -> None:
    arm = layout.arm
    zero_length_links = np.flatnonzero(arm.a_mm == 0.0)
    assert len(zero_length_links) > 0
    for link in zero_length_links:
        link_length_delta_mm = np.zeros(JOINT_COUNT)
        link_length_delta_mm[link] = delta_mm
        error = replace(
            KinematicError.none(), link_length_delta_mm=link_length_delta_mm
        )
        real_arm = perturbed_model(arm, error)
        real_scene = build_solids(replace(layout, arm=real_arm), scene_config)
        joints_rad = joints_at(real_arm, 0.3)
        offset_mm = (
            mujoco_tool_transform(real_scene, joints_rad)[:3, 3]
            - forward_kinematics(real_arm, joints_rad)[:3, 3]
        )
        assert np.linalg.norm(offset_mm) < POSITION_TOLERANCE_MM


def test_solids_build_for_a_flange_that_is_almost_on_the_beam_axis(
    layout: RoomLayout, scene_config: SceneConfig
) -> None:
    T_flange_tool = make_transform(np.eye(3), np.array([TINY_LENGTH_MM, 0.0, 300.0]))
    straight_arm = replace(layout.arm, T_flange_tool=T_flange_tool)
    straight_scene = build_solids(replace(layout, arm=straight_arm), scene_config)
    on_tool = straight_scene.geom_bodyid == straight_scene.body(TOOL_BODY).id
    capsules = straight_scene.geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE
    assert not np.any(on_tool & capsules)


def test_linac_mount_joins_the_flange_to_the_beam_axis(
    arm: RobotModel, scene: mujoco.MjModel, scene_config: SceneConfig
) -> None:
    joints_rad = joints_at(arm, 0.3)
    data = pose_scene(scene, joints_rad)
    T_room_tool = forward_kinematics(arm, joints_rad)
    on_tool = np.flatnonzero(scene.geom_bodyid == scene.body(TOOL_BODY).id)
    mount = of_type(scene, on_tool, mujoco.mjtGeom.mjGEOM_CAPSULE)
    assert len(mount) == 1
    flange_mm = invert_transform(arm.T_flange_tool)[:3, 3]
    expected_mm = np.array([flange_mm, [0.0, 0.0, flange_mm[2]]])
    ends_mm = in_frame(T_room_tool, rod_ends_mm(scene, data, mount[0]))
    assert same_segment(ends_mm, expected_mm)
    assert millimetres(scene.geom_size[mount[0], 0]) == pytest.approx(
        scene_config.linac.mount_radius_mm, rel=0.0, abs=POSITION_TOLERANCE_MM
    )


@pytest.mark.parametrize(
    ("schema", "fields"),
    [
        (CameraConfig, {"fov_y_deg": 30.0}),
        (LightConfig, {"intensity": 0.5, "cast_shadow": False}),
    ],
)
def test_a_position_equal_to_its_target_is_rejected(
    schema: type[CameraConfig] | type[LightConfig], fields: dict[str, object]
) -> None:
    point_mm = (100.0, -200.0, 300.0)
    schema.model_validate(
        {"position_mm": point_mm, "target_mm": (0.0, 0.0, 0.0), **fields}
    )
    with pytest.raises(ValidationError, match="position_mm and target_mm must differ"):
        schema.model_validate(
            {"position_mm": point_mm, "target_mm": point_mm, **fields}
        )


def test_build_scene_rejects_an_active_node_outside_the_node_set(
    layout: RoomLayout, nodes: NodeSet, scene_config: SceneConfig
) -> None:
    build_scene(layout, nodes, len(nodes) - 1, scene_config)
    for beyond in (len(nodes), len(nodes) + 7, -1):
        with pytest.raises(ValueError, match="active_node") as raised:
            build_scene(layout, nodes, beyond, scene_config)
        assert str(raised.value) == (
            f"active_node {beyond} is not one of the {len(nodes)} nodes"
        )


def test_render_node_rejects_a_node_outside_the_node_set(room: Room) -> None:
    with pytest.raises(ValueError, match="active_node"):
        render_room_node(room, len(room.nodes))


def test_render_node_rejects_an_unreachable_node(room: Room) -> None:
    node = room.scene_config.posed_node
    reachable = np.ones(len(room.plan.reachable), dtype=np.bool_)
    reachable[node] = False
    unreachable = NodePlan(room.plan.joints_rad, reachable)
    with pytest.raises(ValueError, match="cannot reach") as raised:
        render_node(room.layout, room.nodes, unreachable, node, room.scene_config)
    assert str(raised.value) == f"the arm cannot reach node {node}"


def test_render_node_rejects_a_plan_made_for_another_node_set(room: Room) -> None:
    shorter = NodePlan(room.plan.joints_rad[:5], room.plan.reachable[:5])
    with pytest.raises(ValueError, match="postures for") as raised:
        render_node(room.layout, room.nodes, shorter, 0, room.scene_config)
    assert str(raised.value) == (
        f"the plan holds 5 postures for {len(room.nodes)} nodes"
    )


def ramp_image() -> RgbImage:
    """Return an image whose red rises down the rows and green along the columns."""
    ramp = np.arange(256, dtype=np.uint8)
    image = np.stack(np.broadcast_arrays(ramp[:, None], ramp[None, :], 255), axis=-1)
    return image.astype(np.uint8)


def stored_pixels(path: Path) -> NDArray[np.float64]:
    """Return the red, green and blue values, 0 to 255, held by a PNG file."""
    pixels: NDArray[np.float64] = np.rint(imread(path)[..., :3] * 255)
    return pixels


def png_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    """Return the type and the body of every chunk of a PNG file, in order."""
    assert data[:8] == PNG_SIGNATURE
    chunks = []
    offset = 8
    while offset < len(data):
        (length,) = struct.unpack(">I", data[offset : offset + 4])
        chunks.append(
            (data[offset + 4 : offset + 8], data[offset + 8 : offset + 8 + length])
        )
        offset += 12 + length
    return chunks


def test_write_png_stores_the_pixels_unchanged(tmp_path: Path) -> None:
    image = ramp_image()
    path = write_png(image, tmp_path / "nested" / "ramp.png")
    assert path == tmp_path / "nested" / "ramp.png"
    np.testing.assert_array_equal(stored_pixels(path), image)


def test_written_png_holds_the_image_and_its_resolution_and_nothing_else(
    tmp_path: Path,
) -> None:
    data = write_png(ramp_image()[:100], tmp_path / "ramp.png").read_bytes()

    chunks = png_chunks(data)
    assert {kind for kind, _ in chunks} == BARE_PNG_CHUNKS
    assert struct.unpack(">II", dict(chunks)[b"IHDR"][:8]) == (256, 100)
    assert b"Software" not in data
    assert matplotlib.__version__.encode() not in data


@pytest.mark.parametrize("origin", ["upper", "lower"])
def test_written_png_does_not_depend_on_the_users_image_origin(
    tmp_path: Path, origin: str
) -> None:
    image = ramp_image()
    plain = write_png(image, tmp_path / "plain.png")

    with matplotlib.rc_context({"image.origin": origin}):
        configured = write_png(image, tmp_path / "configured.png")

    # The ramp differs from its own mirror image, top to bottom.
    assert not np.array_equal(image, image[::-1])
    np.testing.assert_array_equal(stored_pixels(configured), image)
    assert configured.read_bytes() == plain.read_bytes()


def grid_line_positions_px(profile: FloatArray) -> FloatArray:
    """Return where the grid lines cross a brightness profile of the bare floor."""
    level = np.median(profile)
    dark = np.flatnonzero(profile < level - GRID_LINE_DEPTH * (level - profile.min()))
    runs = np.split(dark, np.flatnonzero(np.diff(dark) > 1) + 1)
    return np.array([run.mean() for run in runs])


@pytest.mark.usefixtures("opengl")
@pytest.mark.parametrize("spacing_factor", [1.0, 0.8])
def test_floor_grid_is_drawn_at_the_configured_spacing(
    layout: RoomLayout, scene_config: SceneConfig, spacing_factor: float
) -> None:
    floor_z_mm = float(layout.arm.T_room_base[2, 3])
    spacing_mm = spacing_factor * scene_config.floor.grid_spacing_mm
    half_size_mm = max(scene_config.floor.half_size_xy_mm)
    camera_height_mm = half_size_mm / np.tan(np.deg2rad(GRID_VIEW_FOV_DEG / 2.0))
    centre_xy_mm = BARE_FLOOR_CENTRE_XY_MM
    config = with_section(
        scene_config,
        "floor",
        centre_xy_mm=centre_xy_mm,
        half_size_xy_mm=(half_size_mm, half_size_mm),
        grid_spacing_mm=spacing_mm,
    )
    config = with_section(
        config,
        "camera",
        position_mm=(*centre_xy_mm, floor_z_mm + camera_height_mm),
        target_mm=(*centre_xy_mm, floor_z_mm),
        fov_y_deg=GRID_VIEW_FOV_DEG,
    )
    config = with_section(
        config, "image", width_px=GRID_VIEW_PX, height_px=GRID_VIEW_PX
    )
    image = render_scene(build_solids(layout, config), np.zeros(JOINT_COUNT), config)
    brightness = image.astype(np.float64).mean(axis=2)
    off_line = int(GRID_VIEW_PX * (0.5 + 0.25 * spacing_mm / half_size_mm))
    spacing_px = spacing_mm * GRID_VIEW_PX / (2.0 * half_size_mm)
    for profile in (brightness[off_line, :], brightness[:, off_line]):
        lines_px = grid_line_positions_px(profile)
        assert len(lines_px) >= 2.0 * half_size_mm / spacing_mm - 1.0
        np.testing.assert_allclose(
            np.diff(lines_px), spacing_px, rtol=0.0, atol=GRID_TOLERANCE_PX
        )


@pytest.mark.usefixtures("opengl")
def test_render_follows_the_joint_angles(
    scene: mujoco.MjModel, node_plan: NodePlan, scene_config: SceneConfig
) -> None:
    posed = render_scene(
        scene, node_plan.joints_rad[scene_config.posed_node], scene_config
    )
    at_zero = render_scene(scene, np.zeros(JOINT_COUNT), scene_config)
    assert posed.shape == at_zero.shape
    assert not np.array_equal(posed, at_zero)


def test_hero_image_has_the_configured_size(
    hero_image: RgbImage, scene_config: SceneConfig
) -> None:
    expected = (scene_config.image.height_px, scene_config.image.width_px, 3)
    assert hero_image.shape == expected
    assert hero_image.dtype == np.uint8


def test_hero_image_shows_a_scene(hero_image: RgbImage) -> None:
    pixels = hero_image.reshape(-1, 3)
    colours, counts = np.unique(pixels, axis=0, return_counts=True)
    assert len(colours) > 1000
    assert counts.max() < 0.9 * len(pixels)
    assert pixels.std(axis=0).min() > 10.0


def test_hero_image_is_the_scene_with_the_arm_at_the_posed_node(
    hero_image: RgbImage, scene: mujoco.MjModel, room: Room
) -> None:
    node = room.scene_config.posed_node
    other = (node + 1) % len(room.nodes)
    at_node = render_scene(scene, room.plan.joints_rad[node], room.scene_config)
    at_other = render_scene(scene, room.plan.joints_rad[other], room.scene_config)
    np.testing.assert_array_equal(hero_image, at_node)
    assert not np.array_equal(hero_image, at_other)
    assert node != 0


@pytest.mark.usefixtures("opengl")
def test_rendered_node_has_its_own_beam_highlighted_whatever_the_posed_node(
    scene: mujoco.MjModel, room: Room
) -> None:
    # The arm at another node than the one of the hero image: the highlighted
    # beam must follow it, and not stay on the node named in the configuration.
    config = room.scene_config
    other = (config.posed_node + 1) % len(room.nodes)
    joints_rad = room.plan.joints_rad[other]
    own_beam = build_scene(room.layout, room.nodes, other, config)

    image = render_room_node(room, other)

    assert room.plan.reachable[other]
    np.testing.assert_array_equal(image, render_scene(own_beam, joints_rad, config))
    assert not np.array_equal(image, render_scene(scene, joints_rad, config))


def shape_bounds_mm(scene: mujoco.MjModel, data: mujoco.MjData) -> FloatArray:
    """Return points that enclose every drawn shape, room frame, mm, (n, 3).

    The floor contributes the corners of its patch; every other shape the
    corners of the box MuJoCo bounds it with.
    """
    signs = np.array(
        [[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)]
    )
    points = []
    for geom in range(scene.ngeom):
        axes = data.geom_xmat[geom].reshape(3, 3)
        if scene.geom_type[geom] == mujoco.mjtGeom.mjGEOM_PLANE:
            centre_m = np.zeros(3)
            half_m = np.array([*scene.geom_size[geom, :2], 0.0])
        else:
            centre_m, half_m = scene.geom_aabb[geom, :3], scene.geom_aabb[geom, 3:]
        local_m = centre_m + signs * half_m
        points.append(millimetres(data.geom_xpos[geom] + local_m @ axes.T))
    return np.concatenate(points)


def test_hero_view_frames_every_shape_with_a_margin(
    scene: mujoco.MjModel, node_plan: NodePlan, scene_config: SceneConfig
) -> None:
    data = pose_scene(scene, node_plan.joints_rad[scene_config.posed_node])
    aspect = scene_config.image.width_px / scene_config.image.height_px
    bounds_mm = shape_bounds_mm(scene, data)
    seen_at = np.array(
        [image_position(scene_config.camera, aspect, point) for point in bounds_mm]
    )
    assert len(bounds_mm) == 8 * scene.ngeom
    assert np.abs(seen_at).max() < 1.0 - FRAME_MARGIN


def test_shape_bounds_reach_the_x_ray_sources_and_the_floor_corners(
    scene: mujoco.MjModel,
    arm: RobotModel,
    cameras: tuple[PinholeCamera, ...],
    scene_config: SceneConfig,
) -> None:
    bounds_mm = shape_bounds_mm(scene, pose_scene(scene, np.zeros(JOINT_COUNT)))
    half_x_mm, half_y_mm = scene_config.floor.half_size_xy_mm
    floor_corner_mm = [half_x_mm, -half_y_mm, arm.T_room_base[2, 3]]
    highest_source_mm = max(camera.T_room_camera[2, 3] for camera in cameras)
    assert np.abs(bounds_mm - floor_corner_mm).max(axis=1).min() < POSITION_TOLERANCE_MM
    assert bounds_mm[:, 2].max() > highest_source_mm
    assert bounds_mm[:, 2].min() == pytest.approx(
        arm.T_room_base[2, 3], rel=0.0, abs=POSITION_TOLERANCE_MM
    )


def shows_an_imager(pixel: NDArray[np.uint8]) -> bool:
    """Return whether an RGB pixel has the tint of the imager colours."""
    red, green, blue = (float(channel) for channel in pixel)
    return green >= blue > IMAGER_TINT * red


def test_hero_image_shows_both_x_ray_sources_and_both_detectors(
    hero_image: RgbImage, cameras: tuple[PinholeCamera, ...], scene_config: SceneConfig
) -> None:
    assert len(cameras) > 1
    for camera in cameras:
        source_mm = camera.T_room_camera[:3, 3]
        foot_mm = source_mm + camera.source_to_detector_mm * camera.T_room_camera[:3, 2]
        assert shows_an_imager(hero_image[image_pixel(scene_config, source_mm)])
        assert shows_an_imager(hero_image[image_pixel(scene_config, foot_mm)])


@pytest.mark.usefixtures("opengl")
def test_hero_image_has_no_imager_tint_without_cameras(
    room: Room, scene_config: SceneConfig
) -> None:
    cameras = room.imaging.cameras
    bare = render_node(
        replace(room.layout, cameras=()),
        room.nodes,
        room.plan,
        scene_config.posed_node,
        scene_config,
    )
    for camera in cameras:
        source_mm = camera.T_room_camera[:3, 3]
        foot_mm = source_mm + camera.source_to_detector_mm * camera.T_room_camera[:3, 2]
        assert not shows_an_imager(bare[image_pixel(scene_config, source_mm)])
        assert not shows_an_imager(bare[image_pixel(scene_config, foot_mm)])


def shows_the_phantom(pixels: NDArray[np.uint8]) -> NDArray[np.bool_]:
    """Return which RGB pixels, shape (..., 3), have the tint of the phantom."""
    red, green, blue = np.moveaxis(pixels.astype(np.float64), -1, 0)
    shown: NDArray[np.bool_] = (blue > PHANTOM_TINT * red) & (
        red > PHANTOM_TINT * green
    )
    return shown


def shows_the_active_beam(pixels: NDArray[np.uint8]) -> NDArray[np.bool_]:
    """Return which RGB pixels, shape (..., 3), have the tint of the active beam."""
    red, green, blue = np.moveaxis(pixels.astype(np.float64), -1, 0)
    shown: NDArray[np.bool_] = red > ACTIVE_BEAM_TINT * np.maximum(green, blue)
    return shown


def shows_a_beam(pixels: NDArray[np.uint8]) -> NDArray[np.bool_]:
    """Return which RGB pixels, shape (..., 3), have the tint of a beam."""
    red, green, blue = np.moveaxis(pixels.astype(np.float64), -1, 0)
    shown: NDArray[np.bool_] = (red > BEAM_TINT * green) & (green > BEAM_TINT * blue)
    return shown


def shows_a_node_marker(pixels: NDArray[np.uint8]) -> NDArray[np.bool_]:
    """Return which RGB pixels, shape (..., 3), have the tint of a node marker."""
    red, green, blue = np.moveaxis(pixels.astype(np.float64), -1, 0)
    shown: NDArray[np.bool_] = (blue > MARKER_TINT * green) & (
        green > MARKER_TINT * red
    )
    return shown


def sampled(image: RgbImage, config: SceneConfig, points_mm: FloatArray) -> RgbImage:
    """Return the pixels of an image that show room points, shape (n, 3)."""
    return np.array([image[image_pixel(config, point_mm)] for point_mm in points_mm])


def phantom_samples_mm(config: SceneConfig) -> FloatArray:
    """Return room points seen on the lower part of the phantom, shape (n, 3)."""
    _, right, up = view_axes(config.camera)
    offsets = np.array(PHANTOM_SAMPLES) * config.phantom.radius_mm
    points_mm: FloatArray = offsets[:, :1] * right + offsets[:, 1:] * up
    return points_mm


def test_hero_image_shows_the_phantom_where_no_beam_is_drawn_over_it(
    hero_image: RgbImage, room: Room, scene_config: SceneConfig
) -> None:
    points_mm = phantom_samples_mm(scene_config)
    clear_rgba = (*scene_config.phantom.rgba[:3], 0.0)
    clear = replace(
        room, scene_config=with_section(scene_config, "phantom", rgba=clear_rgba)
    )

    without = render_room_node(clear, scene_config.posed_node)

    assert shows_the_phantom(sampled(hero_image, scene_config, points_mm)).all()
    assert not shows_the_phantom(without).any()
    # Seen from the viewpoint, the samples lie within the outline of the phantom.
    assert np.linalg.norm(points_mm, axis=1).max() < scene_config.phantom.radius_mm


def test_hero_image_shows_the_highlighted_beam_on_its_way_to_the_phantom(
    hero_image: RgbImage, bare_image: RgbImage, room: Room, scene_config: SceneConfig
) -> None:
    node = scene_config.posed_node
    other = (node + 1) % len(room.nodes)
    source_mm, direction = room.nodes.source_mm[node], room.nodes.direction[node]
    leaves_collimator_mm = scene_config.linac.collimator_length_mm
    enters_phantom_mm = np.linalg.norm(source_mm) - scene_config.phantom.radius_mm
    along_mm = leaves_collimator_mm + np.array(BEAM_SAMPLES) * (
        enters_phantom_mm - leaves_collimator_mm
    )
    points_mm = source_mm + along_mm[:, np.newaxis] * direction
    other_highlighted = render_scene(
        build_scene(room.layout, room.nodes, other, scene_config),
        room.plan.joints_rad[node],
        scene_config,
    )

    assert enters_phantom_mm > leaves_collimator_mm
    assert shows_the_active_beam(sampled(hero_image, scene_config, points_mm)).all()
    assert not shows_the_active_beam(
        sampled(other_highlighted, scene_config, points_mm)
    ).any()
    assert not shows_the_active_beam(bare_image).any()


def test_hero_image_shows_the_beam_set(
    hero_image: RgbImage,
    bare_image: RgbImage,
    nodes: NodeSet,
    scene_config: SceneConfig,
) -> None:
    halfway_mm = (nodes.source_mm + nodes.aim_mm) / 2.0

    shown = shows_a_beam(sampled(hero_image, scene_config, halfway_mm))

    # The arm and the linac stand in front of a few of the beams.
    assert np.count_nonzero(shown) > 0.75 * len(nodes)
    assert not shows_a_beam(bare_image).any()


def test_hero_image_shows_the_node_markers(
    hero_image: RgbImage,
    bare_image: RgbImage,
    nodes: NodeSet,
    scene_config: SceneConfig,
) -> None:
    behind_mm = MARKER_SAMPLE_SHARE * scene_config.nodes.marker_radius_mm
    points_mm = nodes.source_mm - behind_mm * nodes.direction

    shown = shows_a_node_marker(sampled(hero_image, scene_config, points_mm))

    # The arm, the linac and beams drawn in front hide some of the markers.
    assert np.count_nonzero(shown) > len(nodes) / 2
    assert not shows_a_node_marker(bare_image).any()


def test_hero_image_is_identical_across_renders(
    hero_image: RgbImage, room: Room, tmp_path: Path
) -> None:
    again = render_room_node(room, room.scene_config.posed_node)
    first_png = write_png(hero_image, tmp_path / "first.png")
    second_png = write_png(again, tmp_path / "second.png")
    np.testing.assert_array_equal(again, hero_image)
    assert first_png.read_bytes() == second_png.read_bytes()
