"""Imaging error model: how the real imaging system differs from the assumed one.

Lengths in mm, angles in rad, detector coordinates in px.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Self

import numpy as np

from radotester.imaging.localization import estimate_target_pose, image_points
from radotester.imaging.model import ImagingModel, PinholeCamera
from radotester.imaging.projection import on_detector
from radotester.transforms import (
    FloatArray,
    freeze_fields,
    make_transform,
    rotation_from_vector,
    transform_points,
)


@dataclass(frozen=True, eq=False)
class ImagingError:
    """Deviation of the real imaging and registration chain from the assumed one.

    Attributes
    ----------
    camera_translation_mm
        Real minus assumed X-ray source position of each camera in the room
        frame, shape (n_cameras, 3).
    camera_rotation_rad
        Axis-angle vector in the room frame of the rotation that takes each
        assumed camera orientation to the real one, about the camera's own
        X-ray source, shape (n_cameras, 3).
    pixel_noise_px
        Standard deviation of the noise on each detector coordinate.
    registration_noise_mm
        Standard deviation per axis of the noise on the estimated target
        position, room frame.
    registration_noise_rad
        Standard deviation per axis of the rotation-vector noise that turns
        the estimated target orientation, room frame.

    Raises
    ------
    ValueError
        If the arrays do not hold one row of three per camera, a value is NaN
        or infinite, or a standard deviation is negative.
    """

    camera_translation_mm: FloatArray
    camera_rotation_rad: FloatArray
    pixel_noise_px: float
    registration_noise_mm: float
    registration_noise_rad: float

    def __post_init__(self) -> None:
        """Freeze both arrays, check their shapes and the noise levels."""
        freeze_fields(self, {"camera_translation_mm": (-1, 3)})
        freeze_fields(self, {"camera_rotation_rad": self.camera_translation_mm.shape})
        for name in (
            "pixel_noise_px",
            "registration_noise_mm",
            "registration_noise_rad",
        ):
            value = getattr(self, name)
            if not (np.isfinite(value) and value >= 0.0):
                raise ValueError(
                    f"{name}: a standard deviation must be finite and zero or "
                    f"positive, got {value}"
                )

    @classmethod
    def none(cls, camera_count: int) -> Self:
        """Return the error of a perfect system of ``camera_count`` cameras."""
        zeros = np.zeros((camera_count, 3))
        return cls(zeros, zeros, 0.0, 0.0, 0.0)


def perturbed_cameras(
    cameras: Sequence[PinholeCamera], error: ImagingError
) -> tuple[PinholeCamera, ...]:
    """Return the cameras as they really are: ``cameras`` with ``error`` applied.

    Each camera is turned about its own X-ray source and then shifted, both in
    the room frame (mm, rad). Its detector geometry is unchanged.

    Raises
    ------
    ValueError
        If ``error`` does not hold one row per camera.
    """
    if len(cameras) != len(error.camera_translation_mm):
        raise ValueError(
            f"error describes {len(error.camera_translation_mm)} cameras, "
            f"got {len(cameras)}"
        )
    turns = rotation_from_vector(error.camera_rotation_rad)
    return tuple(
        replace(
            camera,
            T_room_camera=make_transform(
                turn @ camera.T_room_camera[:3, :3],
                camera.T_room_camera[:3, 3] + shift_mm,
            ),
        )
        for camera, turn, shift_mm in zip(
            cameras, turns, error.camera_translation_mm, strict=True
        )
    )


def _require_on_detectors(
    cameras: Sequence[PinholeCamera], pixels_px: FloatArray
) -> None:
    """Raise if an image, shape (n_cameras, n_fiducials, 2) in px, is off its detector.

    Raises
    ------
    ValueError
        Naming the first camera and fiducial, by index, whose image lies off
        the detector.
    """
    for camera_index, (camera, images_px) in enumerate(
        zip(cameras, pixels_px, strict=True)
    ):
        missed = np.flatnonzero(~on_detector(camera, images_px))
        if missed.size:
            u_px, v_px = images_px[missed[0]]
            columns, rows = camera.detector_size_px
            raise ValueError(
                f"fiducial {missed[0]} is imaged off the detector of camera "
                f"{camera_index}: (u, v) = ({u_px:.1f}, {v_px:.1f}) px on a "
                f"detector of {columns} by {rows} px"
            )


def localize_target(
    model: ImagingModel,
    T_room_target: FloatArray,
    error: ImagingError,
    rng: np.random.Generator,
) -> FloatArray:
    """Return the target pose as estimated by imaging and registration.

    The fiducials, placed by the true pose, are imaged by the real cameras; the
    images are triangulated with the assumed cameras of ``model`` and the
    fiducial layout is registered to the result.

    Parameters
    ----------
    model
        The imaging system as the localisation software assumes it to be.
    T_room_target
        True pose of the target frame in the room frame, shape (4, 4), mm.
    error
        Deviation of the real imaging chain from ``model``.
    rng
        Source of the noise.

    Returns
    -------
    The estimated ``T_room_target``, shape (4, 4), mm.

    Raises
    ------
    ValueError
        If the true image of a fiducial in a real camera, before the detector
        noise is added, lies off that camera's detector: a fiducial that is
        not seen leaves no pose to report. The detector noise itself may carry
        a coordinate past an edge. Also if ``error`` does not hold one row per
        camera or a fiducial does not lie in front of a real X-ray source.

    Notes
    -----
    Every call that returns a pose draws three arrays of standard normal
    numbers from ``rng``, in this order, and multiplies each by its standard
    deviation; a call that raises draws nothing:

    1. detector noise in px, shape (n_cameras, n_fiducials, 2);
    2. noise on the estimated position in mm, shape (3,);
    3. rotation-vector noise on the estimated orientation in rad, shape (3,),
       applied in the room frame: ``R_noisy = Exp(noise) R_estimated``.

    The numbers consumed therefore do not depend on the standard deviations,
    and a standard deviation of zero adds exactly nothing.
    """
    real_cameras = perturbed_cameras(model.cameras, error)
    pixels_px = image_points(
        real_cameras, transform_points(T_room_target, model.fiducials_mm)
    )
    _require_on_detectors(real_cameras, pixels_px)
    pixels_px = pixels_px + rng.standard_normal(pixels_px.shape) * error.pixel_noise_px
    T_room_target_fit = estimate_target_pose(model, pixels_px)
    position_noise_mm = rng.standard_normal(3) * error.registration_noise_mm
    rotation_noise_rad = rng.standard_normal(3) * error.registration_noise_rad
    return make_transform(
        rotation_from_vector(rotation_noise_rad) @ T_room_target_fit[:3, :3],
        T_room_target_fit[:3, 3] + position_noise_mm,
    )
