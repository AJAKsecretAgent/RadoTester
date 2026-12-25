"""The nominal error budget and one random draw of every error source.

The budget holds one standard deviation per quantity of the error models, for
a machine in normal working order: no fault, no registration bias and no stale
calibration. A sample holds standard normal numbers, one per quantity, which
the budget scales into a machine state. Lengths in mm, angles in rad, detector
coordinates in px; the configuration file holds the small angles in mrad.
"""

from collections.abc import Collection
from dataclasses import dataclass, fields
from pathlib import Path
from types import MappingProxyType

import numpy as np
from pydantic import NonNegativeFloat

from radotester.configio import ConfigModel, load_config
from radotester.dose.e2e import SPACE_DIMENSIONS
from radotester.errors.imaging import ImagingError, LocalizationNoise
from radotester.errors.kinematic import KinematicError
from radotester.errors.sources import ErrorSource
from radotester.errors.state import MachineState
from radotester.kinematics.model import JOINT_COUNT
from radotester.simulation import Simulator
from radotester.transforms import FloatArray, freeze_fields

MRAD_PER_RAD = 1e3

# Components of the tool offset and of the tool tilt of a ``KinematicError``.
TOOL_OFFSET_SIZE = 3
TOOL_TILT_SIZE = 2


class EncoderOffsetBudget(ConfigModel):
    """Standard deviation of the encoder offset of each joint, in mrad."""

    joint_mrad: NonNegativeFloat


class LinkGeometryBudget(ConfigModel):
    """Standard deviations of the change of each link length, offset and twist.

    The length and the offset are in mm, the twist in mrad.
    """

    length_mm: NonNegativeFloat
    offset_mm: NonNegativeFloat
    twist_mrad: NonNegativeFloat


class ToolPoseBudget(ConfigModel):
    """Standard deviations of each tool offset (mm) and tool tilt (mrad) component."""

    offset_mm: NonNegativeFloat
    tilt_mrad: NonNegativeFloat


class CameraTiltBudget(ConfigModel):
    """Standard deviation of the tilt of each camera about each room axis, mrad."""

    tilt_mrad: NonNegativeFloat


class CameraShiftBudget(ConfigModel):
    """Standard deviation of the shift of each camera along each room axis, mm."""

    shift_mm: NonNegativeFloat


class DetectorNoiseBudget(ConfigModel):
    """Standard deviation of the noise on each detector coordinate, px."""

    noise_px: NonNegativeFloat


class RegistrationNoiseBudget(ConfigModel):
    """Standard deviations per axis of the registration noise.

    The noise on the estimated target position is in mm, the rotation-vector
    noise on the estimated orientation in mrad.
    """

    position_mm: NonNegativeFloat
    rotation_mrad: NonNegativeFloat


class ErrorBudgetConfig(ConfigModel):
    """Schema of ``configs/errors.yaml``: one entry per error source."""

    encoder_offset: EncoderOffsetBudget
    link_geometry: LinkGeometryBudget
    tool_pose: ToolPoseBudget
    camera_tilt: CameraTiltBudget
    camera_shift: CameraShiftBudget
    detector_noise: DetectorNoiseBudget
    registration_noise: RegistrationNoiseBudget


def load_error_budget_config(path: Path) -> ErrorBudgetConfig:
    """Read and validate the error budget file at ``path``."""
    return load_config(path, ErrorBudgetConfig)


@dataclass(frozen=True, eq=False)
class ErrorBudget:
    """Standard deviation of every quantity of the error models (mm, rad, px).

    Attributes
    ----------
    encoder_offset_rad
        Of the encoder offset of each joint.
    link_length_mm, link_twist_rad, link_offset_mm
        Of the change of each link length, twist and offset.
    tool_offset_mm, tool_tilt_rad
        Of each component of the tool offset and of the tool tilt.
    camera_tilt_rad
        Of the tilt of each camera about each room axis.
    camera_shift_mm
        Of the shift of each camera along each room axis.
    pixel_noise_px
        Of the noise on each detector coordinate.
    registration_noise_mm, registration_noise_rad
        Per axis, of the noise on the estimated target position and of the
        rotation-vector noise on the estimated orientation.

    Raises
    ------
    ValueError
        If a standard deviation is negative, NaN or infinite.
    """

    encoder_offset_rad: float
    link_length_mm: float
    link_twist_rad: float
    link_offset_mm: float
    tool_offset_mm: float
    tool_tilt_rad: float
    camera_tilt_rad: float
    camera_shift_mm: float
    pixel_noise_px: float
    registration_noise_mm: float
    registration_noise_rad: float

    def __post_init__(self) -> None:
        """Check that every standard deviation is finite and not negative."""
        for field in fields(self):
            value = getattr(self, field.name)
            if not (np.isfinite(value) and value >= 0.0):
                raise ValueError(
                    f"{field.name}: a standard deviation must be finite and zero "
                    f"or positive, got {value}"
                )


# The error source that each standard deviation of the budget belongs to.
BUDGET_SOURCES: MappingProxyType[str, ErrorSource] = MappingProxyType(
    {
        "encoder_offset_rad": ErrorSource.ENCODER_OFFSET,
        "link_length_mm": ErrorSource.LINK_GEOMETRY,
        "link_twist_rad": ErrorSource.LINK_GEOMETRY,
        "link_offset_mm": ErrorSource.LINK_GEOMETRY,
        "tool_offset_mm": ErrorSource.TOOL_POSE,
        "tool_tilt_rad": ErrorSource.TOOL_POSE,
        "camera_tilt_rad": ErrorSource.CAMERA_TILT,
        "camera_shift_mm": ErrorSource.CAMERA_SHIFT,
        "pixel_noise_px": ErrorSource.DETECTOR_NOISE,
        "registration_noise_mm": ErrorSource.REGISTRATION_NOISE,
        "registration_noise_rad": ErrorSource.REGISTRATION_NOISE,
    }
)


def error_budget(config: ErrorBudgetConfig) -> ErrorBudget:
    """Build the budget (mm, rad, px) from a validated configuration (mm, mrad, px)."""
    return ErrorBudget(
        encoder_offset_rad=config.encoder_offset.joint_mrad / MRAD_PER_RAD,
        link_length_mm=config.link_geometry.length_mm,
        link_twist_rad=config.link_geometry.twist_mrad / MRAD_PER_RAD,
        link_offset_mm=config.link_geometry.offset_mm,
        tool_offset_mm=config.tool_pose.offset_mm,
        tool_tilt_rad=config.tool_pose.tilt_mrad / MRAD_PER_RAD,
        camera_tilt_rad=config.camera_tilt.tilt_mrad / MRAD_PER_RAD,
        camera_shift_mm=config.camera_shift.shift_mm,
        pixel_noise_px=config.detector_noise.noise_px,
        registration_noise_mm=config.registration_noise.position_mm,
        registration_noise_rad=config.registration_noise.rotation_mrad / MRAD_PER_RAD,
    )


def scaled_budget(budget: ErrorBudget, factor: float) -> ErrorBudget:
    """Return ``budget`` with every standard deviation multiplied by ``factor``."""
    return ErrorBudget(
        **{name: factor * getattr(budget, name) for name in BUDGET_SOURCES}
    )


def restricted_budget(
    budget: ErrorBudget, sources: Collection[ErrorSource]
) -> ErrorBudget:
    """Return ``budget`` with the standard deviations of unlisted sources at zero."""
    return ErrorBudget(
        **{
            name: getattr(budget, name) if source in sources else 0.0
            for name, source in BUDGET_SOURCES.items()
        }
    )


# The error source that each array of scalar draws of a sample belongs to, in
# the order in which the scalars of a sample are counted.
SCALAR_SOURCES: MappingProxyType[str, ErrorSource] = MappingProxyType(
    {
        "encoder_offset": ErrorSource.ENCODER_OFFSET,
        "link_length": ErrorSource.LINK_GEOMETRY,
        "link_twist": ErrorSource.LINK_GEOMETRY,
        "link_offset": ErrorSource.LINK_GEOMETRY,
        "tool_offset": ErrorSource.TOOL_POSE,
        "tool_tilt": ErrorSource.TOOL_POSE,
        "camera_tilt": ErrorSource.CAMERA_TILT,
        "camera_shift": ErrorSource.CAMERA_SHIFT,
    }
)


def scalar_shapes(camera_count: int) -> dict[str, tuple[int, ...]]:
    """Return the shape of each array of scalar draws of an ``ErrorSample``.

    The arrays are named in the order of ``SCALAR_SOURCES``, for a machine
    with ``camera_count`` cameras.
    """
    per_joint = (JOINT_COUNT,)
    per_camera = (camera_count, SPACE_DIMENSIONS)
    return {
        "encoder_offset": per_joint,
        "link_length": per_joint,
        "link_twist": per_joint,
        "link_offset": per_joint,
        "tool_offset": (TOOL_OFFSET_SIZE,),
        "tool_tilt": (TOOL_TILT_SIZE,),
        "camera_tilt": per_camera,
        "camera_shift": per_camera,
    }


def scalar_sources(camera_count: int) -> tuple[ErrorSource, ...]:
    """Return the error source of each scalar draw of a sample, in order.

    The order is that of ``sample_from_scalars``: the arrays of
    ``SCALAR_SOURCES`` one after the other, each flattened row by row.
    """
    shapes = scalar_shapes(camera_count)
    return tuple(
        source
        for name, source in SCALAR_SOURCES.items()
        for _ in range(int(np.prod(shapes[name])))
    )


@dataclass(frozen=True, eq=False)
class ErrorSample:
    """One draw of every error source, as unit-variance normal numbers.

    The numbers carry no unit: each is multiplied by its standard deviation
    in an ``ErrorBudget``.

    Attributes
    ----------
    encoder_offset
        For the encoder offset of each joint, shape (6,).
    link_length, link_twist, link_offset
        For the change of each link length, twist and offset, shape (6,) each.
    tool_offset
        For the tool offset, shape (3,).
    tool_tilt
        For the tool tilt, shape (2,).
    camera_tilt
        For the rotation vector of each camera, room frame, shape
        (n_cameras, 3).
    camera_shift
        For the displacement of each camera, room frame, shape (n_cameras, 3).
    noise
        Draws of the localisations of one delivery: one acquisition per node.

    Raises
    ------
    ValueError
        If an array does not have its shape, the two camera arrays differ in
        shape, or a value is NaN or infinite.
    """

    encoder_offset: FloatArray
    link_length: FloatArray
    link_twist: FloatArray
    link_offset: FloatArray
    tool_offset: FloatArray
    tool_tilt: FloatArray
    camera_tilt: FloatArray
    camera_shift: FloatArray
    noise: LocalizationNoise

    def __post_init__(self) -> None:
        """Freeze every array and check its shape."""
        freeze_fields(self, {"camera_tilt": (-1, SPACE_DIMENSIONS)})
        freeze_fields(self, scalar_shapes(len(self.camera_tilt)))


def scalar_count(camera_count: int) -> int:
    """Return how many scalar draws a sample of ``camera_count`` cameras holds."""
    return len(scalar_sources(camera_count))


def sample_from_scalars(scalars: FloatArray, noise: LocalizationNoise) -> ErrorSample:
    """Return the sample whose scalar draws are ``scalars``, with ``noise``.

    Parameters
    ----------
    scalars
        Unit-variance draws, shape (n,), in the order of ``scalar_sources``
        for the number of cameras of ``noise``.
    noise
        Draws of the localisations of one delivery.

    Raises
    ------
    ValueError
        If ``scalars`` does not hold one draw per scalar of the sample.
    """
    shapes = scalar_shapes(noise.detector.shape[1])
    sizes = [int(np.prod(shape)) for shape in shapes.values()]
    if scalars.shape != (sum(sizes),):
        raise ValueError(
            f"scalars: expected shape ({sum(sizes)},), got {scalars.shape}"
        )
    parts = np.split(scalars, np.cumsum(sizes)[:-1])
    arrays = {
        name: part.reshape(shape)
        for (name, shape), part in zip(shapes.items(), parts, strict=True)
    }
    return ErrorSample(**arrays, noise=noise)


def draw_error_sample(rng: np.random.Generator, simulator: Simulator) -> ErrorSample:
    """Return one draw of every error source for one delivery of ``simulator``.

    The scalar draws are taken from ``rng`` first, as one array of standard
    normal numbers, and the noise of the delivery after them, as
    ``simulator.draw_noise`` states.
    """
    camera_count = len(simulator.room.imaging.cameras)
    scalars = rng.standard_normal(scalar_count(camera_count))
    return sample_from_scalars(scalars, simulator.draw_noise(rng))


def machine_state(
    sample: ErrorSample, budget: ErrorBudget, sources: Collection[ErrorSource]
) -> MachineState:
    """Return the machine state of ``sample`` with only ``sources`` active.

    Every quantity of a listed source is its draw times its standard
    deviation in ``budget`` (mm, rad, px); every quantity of an unlisted
    source is zero, the noise standard deviations included, so the noise of
    ``sample`` can be passed to the simulator whatever the sources. The arm
    deviation is the one accumulated since the path was last calibrated: the
    arm at calibration is free of error. There is no registration bias.
    """
    active = restricted_budget(budget, sources)
    arm = KinematicError(
        encoder_offset_rad=sample.encoder_offset * active.encoder_offset_rad,
        link_length_delta_mm=sample.link_length * active.link_length_mm,
        link_twist_delta_rad=sample.link_twist * active.link_twist_rad,
        link_offset_delta_mm=sample.link_offset * active.link_offset_mm,
        tool_offset_mm=sample.tool_offset * active.tool_offset_mm,
        tool_tilt_rad=sample.tool_tilt * active.tool_tilt_rad,
    )
    imaging = ImagingError(
        camera_translation_mm=sample.camera_shift * active.camera_shift_mm,
        camera_rotation_rad=sample.camera_tilt * active.camera_tilt_rad,
        pixel_noise_px=active.pixel_noise_px,
        registration_noise_mm=active.registration_noise_mm,
        registration_noise_rad=active.registration_noise_rad,
        registration_bias_mm=np.zeros(SPACE_DIMENSIONS),
    )
    return MachineState(arm, KinematicError.none(), imaging)
