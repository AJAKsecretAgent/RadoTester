"""Sweeps of the imaging error model against the localised target position.

Three sweeps, each with every other error at zero and the target at its
planned pose, so the true target position is the room origin. Lengths in mm,
angles in rad, detector coordinates in px.

Detector noise
    Root-mean-square length, over the trials, of the estimated minus the true
    target position, against the standard deviation of the detector noise.

Camera tilt
    Each tilted camera is turned by the swept angle about the room axis named
    by ``tilt_axis``, about its own X-ray source and in the right-handed sense.

Camera shift
    Each shifted camera is moved by the swept distance along the room axis
    named by ``shift_axis``, in the positive direction.

The tilt and the shift are each swept twice: for one camera, the first of the
model, with the other left in place, and for both cameras alike, which is the
same rotation vector or the same displacement in the room frame given to each
camera. Both cameras alike is the case of one cause acting on both imagers,
such as a movement of the structure that carries them. A shift of both alike
is a rigid translation of the imaging system. A tilt of both alike is not a
rigid rotation of the system, because each camera turns about its own source:
a rigid rotation about the target would leave the estimated target position
where it is and show nothing here.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Literal

import numpy as np

from radotester.errors.imaging import ImagingError, localize_target
from radotester.imaging.model import ImagingModel
from radotester.transforms import FloatArray, freeze_fields

RoomAxis = Literal["x", "y", "z"]
ROOM_AXES = "xyz"

# The sweeps move one camera or both: the imaging system is a stereo pair.
STEREO_CAMERA_COUNT = 2


@dataclass(frozen=True, eq=False)
class SweepSettings:
    """What the localisation error sweeps run over.

    Attributes
    ----------
    trial_count
        Number of noise trials behind each detector-noise point.
    pixel_noise_px
        Swept standard deviations of the detector noise, shape (n,).
    tilt_axis
        Room axis about which cameras are tilted.
    camera_tilt_rad
        Swept tilt angles, shape (m,).
    shift_axis
        Room axis along which cameras are shifted.
    camera_shift_mm
        Swept shift distances, shape (k,).
    """

    trial_count: int
    pixel_noise_px: FloatArray
    tilt_axis: RoomAxis
    camera_tilt_rad: FloatArray
    shift_axis: RoomAxis
    camera_shift_mm: FloatArray

    def __post_init__(self) -> None:
        """Freeze the swept magnitudes and check their shapes."""
        swept = ("pixel_noise_px", "camera_tilt_rad", "camera_shift_mm")
        freeze_fields(self, dict.fromkeys(swept, (-1,)))


@dataclass(frozen=True, eq=False)
class LocalizationSweep:
    """Target position error against each swept imaging error.

    Every position error is the estimated minus the true target position in
    the room frame, in mm.

    Attributes
    ----------
    trial_count
        Number of noise trials behind each detector-noise point.
    pixel_noise_px
        Swept standard deviations of the detector noise, shape (n,).
    noise_rms_error_mm
        Root-mean-square length of the position error over the trials at each
        noise level, shape (n,).
    tilt_axis
        Room axis about which the cameras were tilted.
    camera_tilt_rad
        Swept tilt angles, shape (m,).
    one_camera_tilt_error_mm
        Position error with the first camera tilted, shape (m, 3).
    both_cameras_tilt_error_mm
        Position error with both cameras tilted alike, shape (m, 3).
    shift_axis
        Room axis along which the cameras were shifted.
    camera_shift_mm
        Swept shift distances, shape (k,).
    one_camera_shift_error_mm
        Position error with the first camera shifted, shape (k, 3).
    both_cameras_shift_error_mm
        Position error with both cameras shifted alike, shape (k, 3).
    """

    trial_count: int
    pixel_noise_px: FloatArray
    noise_rms_error_mm: FloatArray
    tilt_axis: RoomAxis
    camera_tilt_rad: FloatArray
    one_camera_tilt_error_mm: FloatArray
    both_cameras_tilt_error_mm: FloatArray
    shift_axis: RoomAxis
    camera_shift_mm: FloatArray
    one_camera_shift_error_mm: FloatArray
    both_cameras_shift_error_mm: FloatArray

    def __post_init__(self) -> None:
        """Freeze every array and check that each curve matches its sweep."""
        swept = ("pixel_noise_px", "camera_tilt_rad", "camera_shift_mm")
        freeze_fields(self, dict.fromkeys(swept, (-1,)))
        tilt_shape = (len(self.camera_tilt_rad), 3)
        shift_shape = (len(self.camera_shift_mm), 3)
        freeze_fields(
            self,
            {
                "noise_rms_error_mm": self.pixel_noise_px.shape,
                "one_camera_tilt_error_mm": tilt_shape,
                "both_cameras_tilt_error_mm": tilt_shape,
                "one_camera_shift_error_mm": shift_shape,
                "both_cameras_shift_error_mm": shift_shape,
            },
        )


def axis_vector(axis: RoomAxis) -> FloatArray:
    """Return the unit vector along the positive named room axis, shape (3,)."""
    unit: FloatArray = np.eye(3)[ROOM_AXES.index(axis)]
    return unit


def rms_length_mm(vectors_mm: FloatArray) -> float:
    """Return the root-mean-square length in mm of vectors of shape (n, 3), mm."""
    return float(np.sqrt(np.mean(np.sum(vectors_mm**2, axis=-1))))


def position_error_mm(
    model: ImagingModel, error: ImagingError, rng: np.random.Generator
) -> FloatArray:
    """Return the estimated minus the true target position, shape (3,), mm.

    The target is at its planned pose, where the target frame coincides with
    the room frame; ``error`` is the deviation of the real imaging chain from
    ``model`` and ``rng`` the source of its noise.
    """
    T_room_target = np.eye(4)
    T_room_target_estimate = localize_target(model, T_room_target, error, rng)
    error_mm: FloatArray = T_room_target_estimate[:3, 3] - T_room_target[:3, 3]
    return error_mm


def camera_rows(vector: FloatArray, *, both: bool) -> FloatArray:
    """Return per-camera rows of a stereo pair, shape (2, 3), holding ``vector``.

    With ``both`` every camera gets ``vector``, shape (3,); otherwise only the
    first camera does and the second row is zero.
    """
    rows = np.zeros((STEREO_CAMERA_COUNT, 3))
    rows[: STEREO_CAMERA_COUNT if both else 1] = vector
    return rows


def _noise_rms_error_mm(
    model: ImagingModel, pixel_noise_px: float, trial_seeds: Sequence[int]
) -> float:
    """Return the RMS position error in mm at one detector noise level in px.

    One trial is run from each seed of ``trial_seeds``.
    """
    error = replace(
        ImagingError.none(STEREO_CAMERA_COUNT), pixel_noise_px=pixel_noise_px
    )
    return rms_length_mm(
        np.stack(
            [
                position_error_mm(model, error, np.random.default_rng(seed))
                for seed in trial_seeds
            ]
        )
    )


def tilt_error(tilt_rad: FloatArray, *, both: bool) -> ImagingError:
    """Return the imaging error of a stereo pair with one or both cameras tilted.

    ``tilt_rad`` is the rotation vector in rad, shape (3,), room frame, by
    which the first camera, or with ``both`` each camera, is turned about its
    own X-ray source.
    """
    return replace(
        ImagingError.none(STEREO_CAMERA_COUNT),
        camera_rotation_rad=camera_rows(tilt_rad, both=both),
    )


def shift_error(shift_mm: FloatArray, *, both: bool) -> ImagingError:
    """Return the imaging error of a stereo pair with one or both cameras shifted.

    ``shift_mm`` is the displacement in mm, shape (3,), room frame, of the
    first camera, or with ``both`` of each camera.
    """
    return replace(
        ImagingError.none(STEREO_CAMERA_COUNT),
        camera_translation_mm=camera_rows(shift_mm, both=both),
    )


def _swept_errors_mm(
    model: ImagingModel,
    perturb: Callable[[FloatArray], ImagingError],
    vectors: FloatArray,
    rng: np.random.Generator,
) -> FloatArray:
    """Return the position error, shape (n, 3) in mm, at each swept vector.

    ``perturb`` turns one row of ``vectors``, shape (n, 3), into the imaging
    error to apply.
    """
    return np.stack(
        [position_error_mm(model, perturb(vector), rng) for vector in vectors]
    )


def localization_sweep(
    model: ImagingModel, settings: SweepSettings, rng: np.random.Generator
) -> LocalizationSweep:
    """Return the target position error against each swept imaging error.

    Parameters
    ----------
    model
        The imaging system as the localisation software assumes it to be: a
        stereo pair of cameras.
    settings
        The swept magnitudes (px, rad, mm), the room axes of the tilt and of
        the shift, and the number of noise trials.
    rng
        Source of the detector noise.

    Raises
    ------
    ValueError
        If ``model`` does not hold exactly two cameras.

    Notes
    -----
    A tilt is a right-handed rotation by the swept angle about the positive
    room axis ``settings.tilt_axis``, turning a camera about its own X-ray
    source. A shift is a displacement by the swept distance along the positive
    room axis ``settings.shift_axis``. One camera is the first of
    ``model.cameras``, the second left in place; both cameras is the same
    room-frame rotation vector, or the same room-frame displacement, given to
    each of the two.

    One seed per trial is drawn from ``rng`` first and reused at every noise
    level, so the points of the noise curve differ by the noise level alone
    and not by the luck of the draw. The tilt and shift sweeps have no noise.
    """
    high = np.iinfo(np.int64).max
    trial_seeds = rng.integers(high, size=settings.trial_count).tolist()
    tilts_rad = np.outer(settings.camera_tilt_rad, axis_vector(settings.tilt_axis))
    shifts_mm = np.outer(settings.camera_shift_mm, axis_vector(settings.shift_axis))
    return LocalizationSweep(
        trial_count=settings.trial_count,
        pixel_noise_px=settings.pixel_noise_px,
        noise_rms_error_mm=np.array(
            [
                _noise_rms_error_mm(model, float(sigma_px), trial_seeds)
                for sigma_px in settings.pixel_noise_px
            ]
        ),
        tilt_axis=settings.tilt_axis,
        camera_tilt_rad=settings.camera_tilt_rad,
        one_camera_tilt_error_mm=_swept_errors_mm(
            model, partial(tilt_error, both=False), tilts_rad, rng
        ),
        both_cameras_tilt_error_mm=_swept_errors_mm(
            model, partial(tilt_error, both=True), tilts_rad, rng
        ),
        shift_axis=settings.shift_axis,
        camera_shift_mm=settings.camera_shift_mm,
        one_camera_shift_error_mm=_swept_errors_mm(
            model, partial(shift_error, both=False), shifts_mm, rng
        ),
        both_cameras_shift_error_mm=_swept_errors_mm(
            model, partial(shift_error, both=True), shifts_mm, rng
        ),
    )
