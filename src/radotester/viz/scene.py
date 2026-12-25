"""The treatment room as a MuJoCo model: arm, couch, phantom, imagers and beams.

The MuJoCo world frame is the room frame (origin at the target, +z up, +y to
the head end of the couch). Functions here take and return mm and rad; MuJoCo
holds the same geometry in metres.

Every shape carries a role: part of the arm, obstacle fixed in the room, or
decoration. Two models are compiled from the same solids. ``build_solids``
holds the arm and the obstacles alone, which is all that
``radotester.viz.clearance`` measures and needs no node set. ``build_scene``
adds the decorations of a picture to those solids: node markers, beams, the
central rays of the imagers and the marker at the target. The solids checked
are therefore the ones drawn.
"""

from dataclasses import dataclass

import mujoco
import numpy as np

from radotester.imaging.model import PinholeCamera
from radotester.kinematics.model import JOINT_COUNT, RobotModel
from radotester.nodes.nodeset import PLANNED_TARGET_MM, CouchConfig, NodeSet
from radotester.transforms import FloatArray, make_transform
from radotester.viz.arm import TOOL_BODY, add_arm, link_body_name
from radotester.viz.primitives import (
    ShapeRole,
    add_body,
    add_box,
    add_cylinder,
    add_sphere,
    metres,
    millimetres,
)
from radotester.viz.scene_config import (
    BeamStyle,
    CouchStyle,
    FloorStyle,
    ImagerStyle,
    LightingConfig,
    NodeStyle,
    PhantomStyle,
    SceneConfig,
)

FLOOR_MATERIAL = "floor"
FLOOR_TEXTURE = "floor_grid"
BACKGROUND_TEXTURE = "background"
BACKGROUND_FACE_PX = 1
SKYBOX_FACES = 6


@dataclass(frozen=True, eq=False)
class RoomLayout:
    """What stands in the room besides the phantom: arm, couch and imagers.

    Attributes
    ----------
    arm
        Arm geometry, mm and rad. The floor lies at the height of its base.
    couch
        Couch geometry; the scene takes the height of the couch top from it.
    cameras
        The X-ray imagers, each placed from its pose ``T_room_camera`` (mm).
    """

    arm: RobotModel
    couch: CouchConfig
    cameras: tuple[PinholeCamera, ...]

    def __post_init__(self) -> None:
        """Keep the cameras in a tuple, whatever sequence was given."""
        object.__setattr__(self, "cameras", tuple(self.cameras))


def _grey(level: float) -> list[float]:
    """Return the red, green and blue components of a grey of the given level."""
    return [level, level, level]


def _add_floor(spec: mujoco.MjSpec, floor_z_mm: float, style: FloorStyle) -> None:
    """Add a rectangular floor patch at height ``floor_z_mm`` with a grid on it.

    The floor is an obstacle, and as one it extends past the drawn patch: the
    whole plane at that height.

    The texture is one grid square outlined in the grid colour. It is repeated
    across the patch as many times as squares of ``style.grid_spacing_mm`` fit
    along each side, starting from the patch edge.
    """
    spec.add_texture(
        name=FLOOR_TEXTURE,
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
        mark=mujoco.mjtMark.mjMARK_EDGE,
        rgb1=style.rgb,
        rgb2=style.rgb,
        markrgb=style.grid_rgb,
        width=style.grid_texture_px,
        height=style.grid_texture_px,
    )
    patch_size_mm = 2.0 * np.array(style.half_size_xy_mm)
    material = spec.add_material(
        name=FLOOR_MATERIAL,
        texrepeat=patch_size_mm / style.grid_spacing_mm,
        texuniform=False,
    )
    material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = FLOOR_TEXTURE
    spec.worldbody.add_geom(
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=metres([*style.centre_xy_mm, floor_z_mm]),
        size=[*metres(style.half_size_xy_mm), float(metres(style.grid_spacing_mm))],
        material=FLOOR_MATERIAL,
        group=int(ShapeRole.OBSTACLE),
        contype=0,
        conaffinity=0,
    )


def _add_couch(
    world: mujoco.MjsBody, top_z_mm: float, floor_z_mm: float, style: CouchStyle
) -> None:
    """Add the couch top, its upper face at ``top_z_mm``, and its pedestal."""
    half_top_mm = np.array([style.width_mm, style.length_mm, style.thickness_mm]) / 2.0
    top_centre_mm = [
        0.0,
        style.head_end_y_mm - half_top_mm[1],
        top_z_mm - half_top_mm[2],
    ]
    add_box(world, top_centre_mm, half_top_mm, style.top_rgba, ShapeRole.OBSTACLE)
    underside_z_mm = top_z_mm - style.thickness_mm
    half_pedestal_mm = [
        style.pedestal_width_mm / 2.0,
        style.pedestal_length_mm / 2.0,
        (underside_z_mm - floor_z_mm) / 2.0,
    ]
    pedestal_centre_mm = [
        0.0,
        style.pedestal_centre_y_mm,
        (underside_z_mm + floor_z_mm) / 2.0,
    ]
    add_box(
        world,
        pedestal_centre_mm,
        half_pedestal_mm,
        style.pedestal_rgba,
        ShapeRole.OBSTACLE,
    )


def _add_phantom(world: mujoco.MjsBody, top_z_mm: float, config: SceneConfig) -> None:
    """Add a phantom centred on the planned target, held up from the couch top.

    The support stands on the couch top, at ``top_z_mm``, and ends at the
    underside of the phantom. It is left out when the two are closer than
    ``config.min_rod_length_mm``. The phantom and its support are obstacles.
    """
    style = config.phantom
    target_mm = np.array(PLANNED_TARGET_MM)
    underside_mm = target_mm - [0.0, 0.0, style.radius_mm]
    foot_mm = np.array([target_mm[0], target_mm[1], top_z_mm])
    if underside_mm[2] - top_z_mm >= config.min_rod_length_mm:
        add_cylinder(
            world,
            (foot_mm, underside_mm),
            style.support_radius_mm,
            style.support_rgba,
            ShapeRole.OBSTACLE,
        )
    add_sphere(world, target_mm, style.radius_mm, style.rgba, ShapeRole.OBSTACLE)


def _add_target_marker(world: mujoco.MjsBody, style: PhantomStyle) -> None:
    """Add the marker at the planned target, inside the phantom: a decoration."""
    add_sphere(
        world,
        PLANNED_TARGET_MM,
        style.target_radius_mm,
        style.target_rgba,
        ShapeRole.DECORATION,
    )


def imager_body_name(index: int) -> str:
    """Return the body name of imager ``index``, counted from 0."""
    return f"imager_{index}"


def _detector_centre_mm(camera: PinholeCamera) -> FloatArray:
    """Return the centre of the detector area in the camera frame, shape (3,), mm.

    Pixel centres sit at integer detector coordinates, so the area is centred
    on half the pixel count less one, wherever the principal point lies.
    """
    centre_px = (np.array(camera.detector_size_px) - 1.0) / 2.0
    offset_mm = (centre_px - camera.principal_point_px) * camera.pixel_pitch_mm
    return np.array([*offset_mm, camera.source_to_detector_mm])


def _add_imager(
    world: mujoco.MjsBody, index: int, camera: PinholeCamera, style: ImagerStyle
) -> None:
    """Add the solids of one X-ray imager on a body placed at its camera frame.

    The source housing is centred on the X-ray source. The detector panel has
    the width and height of the detector area, columns along camera x and rows
    along camera y, with the detector plane through the middle of its
    thickness. Both are obstacles.
    """
    body = add_body(world, imager_body_name(index), camera.T_room_camera)
    half_housing_mm = np.array(style.source_housing_size_mm) / 2.0
    add_box(
        body,
        np.zeros(3),
        half_housing_mm,
        style.source_housing_rgba,
        ShapeRole.OBSTACLE,
    )
    half_area_mm = np.array(camera.detector_size_px) * camera.pixel_pitch_mm / 2.0
    half_panel_mm = [*half_area_mm, style.detector_thickness_mm / 2.0]
    add_box(
        body,
        _detector_centre_mm(camera),
        half_panel_mm,
        style.detector_rgba,
        ShapeRole.OBSTACLE,
    )


def _add_central_ray(
    imager: mujoco.MjsBody, camera: PinholeCamera, config: SceneConfig
) -> None:
    """Add the central ray of an imager to its body: a decoration.

    The ray is drawn from where it leaves the source housing to its foot on
    the detector plane, so that no part of it lies inside the housing. It is
    left out when that stretch is shorter than ``config.min_rod_length_mm``.
    """
    style = config.imagers
    leaves_housing_mm = style.source_housing_size_mm[2] / 2.0
    if camera.source_to_detector_mm - leaves_housing_mm >= config.min_rod_length_mm:
        add_cylinder(
            imager,
            ([0.0, 0.0, leaves_housing_mm], [0.0, 0.0, camera.source_to_detector_mm]),
            style.central_ray_radius_mm,
            style.central_ray_rgba,
            ShapeRole.DECORATION,
        )


def _add_node_markers(world: mujoco.MjsBody, nodes: NodeSet, style: NodeStyle) -> None:
    """Add a marker, a decoration, at the source position of every node."""
    for source_mm in nodes.source_mm:
        add_sphere(
            world,
            source_mm,
            style.marker_radius_mm,
            style.marker_rgba,
            ShapeRole.DECORATION,
        )


def _add_beams(
    world: mujoco.MjsBody, nodes: NodeSet, style: BeamStyle, active_node: int
) -> None:
    """Add one beam per node, from its source to its aim point.

    The beam of ``active_node`` is drawn with the active radius and colour.
    Beams are decorations.
    """
    for index, ends_mm in enumerate(zip(nodes.source_mm, nodes.aim_mm, strict=True)):
        active = index == active_node
        radius_mm = style.active_radius_mm if active else style.radius_mm
        rgba = style.active_rgba if active else style.rgba
        add_cylinder(world, ends_mm, radius_mm, rgba, ShapeRole.DECORATION)


def _add_lighting(spec: mujoco.MjSpec, lighting: LightingConfig) -> None:
    """Set the background colour and add the configured lights, all matte."""
    spec.add_texture(
        name=BACKGROUND_TEXTURE,
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
        rgb1=lighting.background_rgb,
        rgb2=lighting.background_rgb,
        width=BACKGROUND_FACE_PX,
        height=SKYBOX_FACES * BACKGROUND_FACE_PX,
    )
    spec.visual.headlight.ambient = _grey(lighting.ambient)
    spec.visual.headlight.diffuse = _grey(lighting.camera_light)
    spec.visual.headlight.specular = _grey(0.0)
    for light in lighting.lights:
        spec.worldbody.add_light(
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            pos=metres(light.position_mm),
            dir=metres(light.target_mm) - metres(light.position_mm),
            diffuse=_grey(light.intensity),
            specular=_grey(0.0),
            castshadow=light.cast_shadow,
        )


def _apply_image_settings(spec: mujoco.MjSpec, config: SceneConfig) -> None:
    """Size the offscreen buffer and set the field of view and sampling."""
    spec.visual.global_.offwidth = config.image.width_px
    spec.visual.global_.offheight = config.image.height_px
    spec.visual.global_.fovy = config.camera.fov_y_deg
    spec.visual.quality.offsamples = config.image.antialias_samples
    spec.visual.quality.shadowsize = config.image.shadow_map_px


def _solids_spec(layout: RoomLayout, config: SceneConfig) -> mujoco.MjSpec:
    """Return the room of solids, lit and sized for rendering, not yet compiled."""
    floor_z_mm = float(layout.arm.T_room_base[2, 3])
    top_z_mm = layout.couch.top_z_mm
    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    _apply_image_settings(spec, config)
    _add_lighting(spec, config.lighting)
    add_arm(spec.worldbody, layout.arm, config)
    _add_floor(spec, floor_z_mm, config.floor)
    _add_couch(spec.worldbody, top_z_mm, floor_z_mm, config.couch)
    _add_phantom(spec.worldbody, top_z_mm, config)
    for index, camera in enumerate(layout.cameras):
        _add_imager(spec.worldbody, index, camera, config.imagers)
    return spec


def build_solids(layout: RoomLayout, config: SceneConfig) -> mujoco.MjModel:
    """Return the solids of the room as a compiled MuJoCo model.

    The arm follows the DH table of ``layout.arm``, the floor lies at the
    height of the arm base and the couch top at ``layout.couch.top_z_mm``.
    The phantom is centred on the planned target, the room origin. Every
    camera of ``layout.cameras`` stands as an X-ray source housing and a
    detector panel of its true size, both placed from its pose
    ``T_room_camera`` (mm). The model's joint vector is the six arm joint
    angles in rad.

    The arm and the linac are solids of the arm; the floor, the couch top and
    its pedestal, the phantom and its support, and the source housing and
    detector panel of every imager are obstacles. The model holds no
    decoration and depends on no node set.
    """
    return _solids_spec(layout, config).compile()


def build_scene(
    layout: RoomLayout, nodes: NodeSet, active_node: int, config: SceneConfig
) -> mujoco.MjModel:
    """Return the room with its decorations as a compiled MuJoCo model.

    The solids are those of ``build_solids``. Added to them, as decorations,
    are a marker at the source of every node of ``nodes``, a beam from every
    source to its aim point with the beam of node ``active_node`` highlighted,
    the central ray of every imager and the marker at the target.

    Raises
    ------
    ValueError
        If ``active_node`` is not the index of a node of ``nodes``.
    """
    if not 0 <= active_node < len(nodes):
        raise ValueError(
            f"active_node {active_node} is not one of the {len(nodes)} nodes"
        )
    spec = _solids_spec(layout, config)
    _add_target_marker(spec.worldbody, config.phantom)
    for index, camera in enumerate(layout.cameras):
        _add_central_ray(spec.body(imager_body_name(index)), camera, config)
    _add_node_markers(spec.worldbody, nodes, config.nodes)
    _add_beams(spec.worldbody, nodes, config.beams, active_node)
    return spec.compile()


def pose_scene(scene: mujoco.MjModel, joints_rad: FloatArray) -> mujoco.MjData:
    """Return the state of ``scene`` with the arm at ``joints_rad``, shape (6,)."""
    joints = np.asarray(joints_rad, dtype=np.float64)
    if joints.shape != (JOINT_COUNT,):
        raise ValueError(f"expected {JOINT_COUNT} joint angles, got {joints.shape}")
    data = mujoco.MjData(scene)
    data.qpos[:] = joints
    mujoco.mj_forward(scene, data)
    return data


def _body_transform(
    scene: mujoco.MjModel, data: mujoco.MjData, name: str
) -> FloatArray:
    """Return the pose ``T_room_body`` of a named body, shape (4, 4), mm."""
    body_id: int = scene.body(name).id
    rotation: FloatArray = np.array(data.xmat[body_id]).reshape(3, 3)
    return make_transform(rotation, millimetres(data.xpos[body_id]))


def mujoco_link_transforms(scene: mujoco.MjModel, joints_rad: FloatArray) -> FloatArray:
    """Return ``T_room_link`` of links 1..6 as MuJoCo computes them.

    ``joints_rad`` has shape (6,); the result has shape (6, 4, 4), in mm.
    """
    data = pose_scene(scene, joints_rad)
    return np.stack(
        [
            _body_transform(scene, data, link_body_name(link))
            for link in range(1, JOINT_COUNT + 1)
        ]
    )


def mujoco_tool_transform(scene: mujoco.MjModel, joints_rad: FloatArray) -> FloatArray:
    """Return the tool pose ``T_room_tool`` as MuJoCo computes it.

    ``joints_rad`` has shape (6,); the result has shape (4, 4), in mm.
    """
    return _body_transform(scene, pose_scene(scene, joints_rad), TOOL_BODY)
