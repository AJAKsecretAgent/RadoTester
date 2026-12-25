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
    registration_bias_mm
        Constant offset that the registration adds to every estimated target
        position, room frame, shape (3,).

    Raises
    ------
    ValueError
        If the camera arrays do not hold one row of three per camera, the bias
        is not a 3-vector, a value is NaN or infinite, or a standard deviation
        is negative.
    """

    camera_translation_mm: FloatArray
    camera_rotation_rad: FloatArray
    pixel_noise_px: float
    registration_noise_mm: float
    registration_noise_rad: float
    registration_bias_mm: FloatArray

    def __post_init__(self) -> None:
        """Freeze the arrays, check their shapes and the noise levels."""
        freeze_fields(self, {"camera_translation_mm": (-1, 3)})
        freeze_fields(self, {"camera_rotation_rad": self.camera_translation_mm.shape})
        freeze_fields(self, {"registration_bias_mm": (3,)})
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
        return cls(zeros, zeros, 0.0, 0.0, 0.0, np.zeros(3))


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


@dataclass(frozen=True, eq=False)
class LocalizationNoise:
    """Unit-variance normal draws behind a number of independent acquisitions.

    One acquisition is one pair of images of the fiducials and the
    registration that follows it. The draws carry no unit: each is multiplied
    by the standard deviation of its noise term in an ``ImagingError``.

    Attributes
    ----------
    detector
        Draws for the noise on each detector coordinate, shape
        (count, n_cameras, n_fiducials, 2).
    position
        Draws for the noise on each axis of the estimated target position,
        room frame, shape (count, 3).
    rotation
        Draws for the rotation-vector noise on the estimated target
        orientation, room frame, shape (count, 3).

    Raises
    ------
    ValueError
        If the arrays do not have these shapes with one common count, or a
        value is NaN or infinite.
    """

    detector: FloatArray
    position: FloatArray
    rotation: FloatArray

    def __post_init__(self) -> None:
        """Freeze the arrays and check that they describe the same acquisitions."""
        freeze_fields(self, {"detector": (-1, -1, -1, 2)})
        per_acquisition = (len(self.detector), 3)
        freeze_fields(self, dict.fromkeys(("position", "rotation"), per_acquisition))

    def __len__(self) -> int:
        """Return the number of acquisitions."""
        return len(self.detector)


def draw_localization_noise(
    rng: np.random.Generator, model: ImagingModel, count: int
) -> LocalizationNoise:
    """Return the noise draws of ``count`` independent acquisitions with ``model``.

    Three arrays of standard normal numbers are drawn from ``rng``, in the
    order of the fields of ``LocalizationNoise``: detector, position, rotation.
    """
    images_shape = (len(model.cameras), len(model.fiducials_mm), 2)
    detector = rng.standard_normal((count, *images_shape))
    position = rng.standard_normal((count, 3))
    rotation = rng.standard_normal((count, 3))
    return LocalizationNoise(detector, position, rotation)


def _true_images(
    model: ImagingModel, T_room_target: FloatArray, error: ImagingError
) -> FloatArray:
    """Return the noise-free fiducial images in the real cameras, in px.

    ``T_room_target`` is the true target pose, shape (4, 4), mm; the result
    has shape (n_cameras, n_fiducials, 2).

    Raises
    ------
    ValueError
        If an image lies off its detector, ``error`` does not hold one row
        per camera, or a fiducial is not in front of a real X-ray source.
    """
    real_cameras = perturbed_cameras(model.cameras, error)
    pixels_px = image_points(
        real_cameras, transform_points(T_room_target, model.fiducials_mm)
    )
    _require_on_detectors(real_cameras, pixels_px)
    return pixels_px


def _estimates(
    model: ImagingModel,
    pixels_px: FloatArray,
    error: ImagingError,
    noise: LocalizationNoise,
) -> FloatArray:
    """Return the estimated target pose of each acquisition, shape (count, 4, 4), mm.

    ``pixels_px`` holds the noise-free images common to all acquisitions,
    shape (n_cameras, n_fiducials, 2), in px.

    Raises
    ------
    ValueError
        If ``noise`` was not drawn for the cameras and fiducials of ``model``.
    """
    if noise.detector.shape[1:] != pixels_px.shape:
        raise ValueError(
            f"noise holds detector draws of shape {noise.detector.shape[1:]} per "
            f"acquisition, the images have shape {pixels_px.shape}"
        )
    T_room_target_fit = estimate_target_pose(
        model, pixels_px + noise.detector * error.pixel_noise_px
    )
    position_noise_mm = noise.position * error.registration_noise_mm
    rotation_noise_rad = noise.rotation * error.registration_noise_rad
    return make_transform(
        rotation_from_vector(rotation_noise_rad) @ T_room_target_fit[:, :3, :3],
        T_room_target_fit[:, :3, 3] + position_noise_mm + error.registration_bias_mm,
    )


def localize_with_noise(
    model: ImagingModel,
    T_room_target: FloatArray,
    error: ImagingError,
    noise: LocalizationNoise,
) -> FloatArray:
    """Return the target pose as estimated in each of several acquisitions.

    The fiducials, placed by the true pose, are imaged by the real cameras.
    Those true images are common to all acquisitions; each acquisition adds
    its own detector noise, triangulates with the assumed cameras of
    ``model``, registers the fiducial layout to the result and adds its own
    registration noise. The registration bias is common to all. The result is
    fully determined by the arguments.

    Parameters
    ----------
    model
        The imaging system as the localisation software assumes it to be.
    T_room_target
        True pose of the target frame in the room frame, shape (4, 4), mm.
    error
        Deviation of the real imaging chain from ``model``: its standard
        deviations (px, mm, rad) scale the draws of ``noise``.
    noise
        Unit-variance draws, one set per acquisition.

    Returns
    -------
    The estimated ``T_room_target`` of each acquisition, shape (count, 4, 4),
    mm. The rotation noise is applied in the room frame, ``R_noisy =
    Exp(noise) R_estimated``; the position noise and the bias are added to
    the estimated position.

    Raises
    ------
    ValueError
        If the true image of a fiducial in a real camera lies off that
        camera's detector, ``error`` does not hold one row per camera, a
        fiducial does not lie in front of a real X-ray source, or ``noise``
        was not drawn for the cameras and fiducials of ``model``.
    """
    return _estimates(model, _true_images(model, T_room_target, error), error, noise)


def localize_target(
    model: ImagingModel,
    T_room_target: FloatArray,
    error: ImagingError,
    rng: np.random.Generator,
) -> FloatArray:
    """Return the target pose as estimated by imaging and registration.

    This is one acquisition of ``localize_with_noise`` with its noise drawn
    from ``rng`` by ``draw_localization_noise``: the fiducials, placed by the
    true pose, are imaged by the real cameras; the images are triangulated
    with the assumed cameras of ``model`` and the fiducial layout is
    registered to the result.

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
    and a standard deviation of zero adds exactly nothing. The registration
    bias of ``error``, in mm, is added to the estimated position last.
    """
    pixels_px = _true_images(model, T_room_target, error)
    noise = draw_localization_noise(rng, model, 1)
    T_room_target_estimate: FloatArray = _estimates(model, pixels_px, error, noise)[0]
    return T_room_target_estimate
