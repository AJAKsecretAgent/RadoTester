"""Stereo X-ray imaging geometry and its YAML schema. Lengths in mm, pixels in px.

Each imager is a pinhole camera. Its ``camera`` frame has its origin at the
X-ray source, +z along the central ray from the source toward the detector, +x
along detector columns (u) and +y along detector rows (v). Detector coordinates
are continuous, with pixel centres at integer values: a point (x, y, z) in the
camera frame is seen at ``u = principal_u + (source_to_detector_mm /
pixel_pitch_mm) * x / z``, and ``v`` likewise from ``y``.

The ``target`` frame is fixed in the phantom, with its origin at the planned
target centre, and carries the fiducials. With a perfect setup it coincides
with the room frame.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Self

import numpy as np
from pydantic import Field, PositiveFloat, PositiveInt, model_validator

from radotester.configio import ConfigModel, PoseConfig, Vector3, load_config
from radotester.imaging.registration import MIN_POINT_COUNT, points_are_collinear
from radotester.transforms import FloatArray, freeze_fields

MIN_CAMERA_COUNT = 2


@dataclass(frozen=True, eq=False)
class PinholeCamera:
    """One X-ray imager: a point source and a flat detector.

    Attributes
    ----------
    T_room_camera
        Pose of the camera frame in the room frame, shape (4, 4), mm.
    source_to_detector_mm
        Distance from the X-ray source to the detector plane along the central
        ray.
    pixel_pitch_mm
        Side of one square detector pixel.
    principal_point_px
        Detector coordinates (u, v) of the foot of the central ray, shape (2,).
    detector_size_px
        Number of detector columns and rows.
    """

    T_room_camera: FloatArray
    source_to_detector_mm: float
    pixel_pitch_mm: float
    principal_point_px: FloatArray
    detector_size_px: tuple[int, int]

    def __post_init__(self) -> None:
        """Freeze both arrays, check their shapes and store the size as a tuple."""
        freeze_fields(self, {"T_room_camera": (4, 4), "principal_point_px": (2,)})
        object.__setattr__(self, "detector_size_px", tuple(self.detector_size_px))


@dataclass(frozen=True, eq=False)
class ImagingModel:
    """The imaging system as the localisation software assumes it to be.

    Attributes
    ----------
    cameras
        The X-ray imagers.
    fiducials_mm
        Fiducial positions in the target frame, shape (n, 3).
    """

    cameras: tuple[PinholeCamera, ...]
    fiducials_mm: FloatArray

    def __post_init__(self) -> None:
        """Freeze the fiducials, check their shape and store the cameras as a tuple."""
        freeze_fields(self, {"fiducials_mm": (-1, 3)})
        object.__setattr__(self, "cameras", tuple(self.cameras))


class CameraConfig(ConfigModel):
    """One X-ray imager as written in YAML; ``pose`` is ``T_room_camera``."""

    pose: PoseConfig
    source_to_detector_mm: PositiveFloat
    pixel_pitch_mm: PositiveFloat
    principal_point_px: tuple[float, float]
    detector_size_px: tuple[PositiveInt, PositiveInt]


class ImagingConfig(ConfigModel):
    """Schema of ``configs/imaging.yaml``."""

    cameras: Annotated[tuple[CameraConfig, ...], Field(min_length=MIN_CAMERA_COUNT)]
    fiducials_mm: Annotated[tuple[Vector3, ...], Field(min_length=MIN_POINT_COUNT)]

    @model_validator(mode="after")
    def _fiducials_fix_an_orientation(self) -> Self:
        if points_are_collinear(np.array(self.fiducials_mm)):
            raise ValueError("fiducials must not all lie on one line")
        return self


def pinhole_camera(config: CameraConfig) -> PinholeCamera:
    """Build one camera (mm, rad, px) from its validated configuration."""
    return PinholeCamera(
        T_room_camera=config.pose.transform(),
        source_to_detector_mm=config.source_to_detector_mm,
        pixel_pitch_mm=config.pixel_pitch_mm,
        principal_point_px=np.array(config.principal_point_px),
        detector_size_px=config.detector_size_px,
    )


def imaging_model(config: ImagingConfig) -> ImagingModel:
    """Build the imaging model (mm, rad, px) from a validated configuration."""
    return ImagingModel(
        cameras=tuple(pinhole_camera(camera) for camera in config.cameras),
        fiducials_mm=np.array(config.fiducials_mm),
    )


def load_imaging_config(path: Path) -> ImagingConfig:
    """Read and validate the imaging configuration file at ``path``."""
    return load_config(path, ImagingConfig)
