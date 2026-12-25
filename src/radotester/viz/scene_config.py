"""Schema of ``configs/scene.yaml``: the solids of the 3D scene and its appearance.

The outlines of the solids (the sizes under arm, linac, couch, phantom and
imagers, and ``min_rod_length_mm``) decide which arm postures node planning
accepts, because the clearance of a posture is measured on them. Every other
value only decides how the scene is drawn. Lengths are in mm, angles in
degrees, colours are red, green, blue and opacity between 0 and 1.
"""

from pathlib import Path
from typing import Annotated, Self

from pydantic import (
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

from radotester.configio import ConfigModel, Vector3, load_config
from radotester.kinematics.model import JOINT_COUNT

# A GIF file holds the duration of a frame in hundredths of a second.
MS_PER_GIF_TICK = 10

UnitFloat = Annotated[float, Field(ge=0.0, le=1.0)]
Rgb = tuple[UnitFloat, UnitFloat, UnitFloat]
Rgba = tuple[UnitFloat, UnitFloat, UnitFloat, UnitFloat]
PerJoint = Annotated[
    tuple[PositiveFloat, ...],
    Field(min_length=JOINT_COUNT, max_length=JOINT_COUNT),
]


class ImageConfig(ConfigModel):
    """Size and sampling quality of a rendered image."""

    width_px: PositiveInt
    height_px: PositiveInt
    antialias_samples: PositiveInt
    shadow_map_px: PositiveInt


class CameraConfig(ConfigModel):
    """Viewpoint: where the camera stands and the point it looks at, room frame."""

    position_mm: Vector3
    target_mm: Vector3
    fov_y_deg: Annotated[float, Field(gt=0.0, lt=180.0)]

    @model_validator(mode="after")
    def _looks_somewhere(self) -> Self:
        if self.position_mm == self.target_mm:
            raise ValueError("camera position_mm and target_mm must differ")
        return self


class LightConfig(ConfigModel):
    """A distant light whose parallel rays run from its position to its target.

    Both points are in the room frame. Only geometry beyond the position, seen
    along the rays, casts a shadow.
    """

    position_mm: Vector3
    target_mm: Vector3
    intensity: UnitFloat
    cast_shadow: bool

    @model_validator(mode="after")
    def _shines_somewhere(self) -> Self:
        if self.position_mm == self.target_mm:
            raise ValueError("light position_mm and target_mm must differ")
        return self


class LightingConfig(ConfigModel):
    """Background colour and the lights of the scene."""

    background_rgb: Rgb
    ambient: UnitFloat
    camera_light: UnitFloat
    lights: tuple[LightConfig, ...]


class FloorStyle(ConfigModel):
    """Extent of the drawn floor patch and its reference grid."""

    centre_xy_mm: tuple[float, float]
    half_size_xy_mm: tuple[PositiveFloat, PositiveFloat]
    grid_spacing_mm: PositiveFloat
    grid_texture_px: PositiveInt
    rgb: Rgb
    grid_rgb: Rgb


class ArmStyle(ConfigModel):
    """Thickness and colour of the arm, one entry per joint from the base up.

    Link entry i is the link that ends at joint i; joint entry i is the housing
    of joint i.
    """

    link_radius_mm: PerJoint
    joint_radius_mm: PerJoint
    joint_half_length_mm: PerJoint
    link_rgba: Rgba
    joint_rgba: Rgba


class LinacStyle(ConfigModel):
    """Outline of the linac head drawn on the tool frame."""

    housing_length_mm: PositiveFloat
    housing_width_mm: PositiveFloat
    collimator_length_mm: PositiveFloat
    collimator_radius_mm: PositiveFloat
    mount_radius_mm: PositiveFloat
    housing_rgba: Rgba
    collimator_rgba: Rgba


class CouchStyle(ConfigModel):
    """Outline of the couch top and of the pedestal that carries it."""

    length_mm: PositiveFloat
    width_mm: PositiveFloat
    thickness_mm: PositiveFloat
    head_end_y_mm: float
    pedestal_length_mm: PositiveFloat
    pedestal_width_mm: PositiveFloat
    pedestal_centre_y_mm: float
    top_rgba: Rgba
    pedestal_rgba: Rgba


class PhantomStyle(ConfigModel):
    """Phantom drawn around the target, with a marker at the target itself."""

    radius_mm: PositiveFloat
    support_radius_mm: PositiveFloat
    target_radius_mm: PositiveFloat
    rgba: Rgba
    support_rgba: Rgba
    target_rgba: Rgba


class ImagerStyle(ConfigModel):
    """Outline of every X-ray imager: source housing, detector panel, central ray.

    The housing size is given along the camera x, y and z axes. The detector
    panel takes its width and height from the imaging model; only its
    thickness is set here.
    """

    source_housing_size_mm: tuple[PositiveFloat, PositiveFloat, PositiveFloat]
    detector_thickness_mm: PositiveFloat
    central_ray_radius_mm: PositiveFloat
    source_housing_rgba: Rgba
    detector_rgba: Rgba
    central_ray_rgba: Rgba


class NodeStyle(ConfigModel):
    """Marker drawn at the source position of every node."""

    marker_radius_mm: PositiveFloat
    marker_rgba: Rgba


class BeamStyle(ConfigModel):
    """Beam drawn for every node, and for the node the arm is posed at."""

    radius_mm: PositiveFloat
    rgba: Rgba
    active_radius_mm: PositiveFloat
    active_rgba: Rgba


class AnimationConfig(ConfigModel):
    """Frames of the animation of the arm stepping from node to node.

    ``width_px`` and ``height_px`` size every frame, ``frame_count`` is the
    number of nodes shown and ``frame_duration_ms`` the time each frame stays
    on screen, in ms: a whole number of hundredths of a second, the unit in
    which a GIF file holds it.
    """

    width_px: PositiveInt
    height_px: PositiveInt
    frame_count: PositiveInt
    frame_duration_ms: Annotated[int, Field(gt=0, multiple_of=MS_PER_GIF_TICK)]


class SceneConfig(ConfigModel):
    """Schema of ``configs/scene.yaml``.

    ``min_rod_length_mm`` is the shortest link leg, linac mount, phantom
    support or central ray that is built, in mm; ``posed_node`` is the index
    of the node the arm aims from in the hero image and in the first frame of
    the animation.
    """

    image: ImageConfig
    animation: AnimationConfig
    camera: CameraConfig
    lighting: LightingConfig
    floor: FloorStyle
    arm: ArmStyle
    linac: LinacStyle
    couch: CouchStyle
    phantom: PhantomStyle
    imagers: ImagerStyle
    nodes: NodeStyle
    beams: BeamStyle
    min_rod_length_mm: PositiveFloat
    posed_node: NonNegativeInt


def load_scene_config(path: Path) -> SceneConfig:
    """Read and validate the scene configuration file at ``path``."""
    return load_config(path, SceneConfig)
