"""The fault catalogue: named, parameterised perturbations of the machine state.

Inside the machine state lengths are in mm and angles in rad. The magnitude
of a fault is given in the unit that the fault itself names (mrad, mm, K or a
fraction), which is the unit of ``configs/faults.yaml``; it is converted
where the fault is applied.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Annotated

import numpy as np
from pydantic import Field, PositiveFloat

from radotester.configio import ConfigModel, load_config
from radotester.errors.kinematic import KinematicError
from radotester.errors.sources import ErrorSource
from radotester.errors.state import MachineState
from radotester.kinematics.model import JOINT_COUNT, RobotModel
from radotester.transforms import FloatArray, freeze_fields

RAD_PER_MRAD = 1e-3

MILLIRADIANS = "mrad"
MILLIMETRES = "mm"
KELVIN = "K"
FRACTION = "fraction"

Perturbation = Callable[[MachineState, float, np.random.Generator], MachineState]


class RangeMradConfig(ConfigModel):
    """Sweep range of a fault whose magnitude is an angle in mrad."""

    max_mrad: PositiveFloat


class RangeMmConfig(ConfigModel):
    """Sweep range of a fault whose magnitude is a length in mm."""

    max_mm: PositiveFloat


class ThermalConfig(ConfigModel):
    """Thermal growth of the links: sweep range in K and expansion per K."""

    max_kelvin: PositiveFloat
    expansion_per_kelvin: PositiveFloat


class AsBuiltConfig(ConfigModel):
    """Standard deviations of the as-built deviation of an arm, mrad and mm."""

    encoder_offset_mrad: PositiveFloat
    link_dimension_mm: PositiveFloat
    link_twist_mrad: PositiveFloat


class StaleCalibrationConfig(ConfigModel):
    """Stale path calibration: sweep range as a fraction and the as-built arm."""

    max_fraction: Annotated[float, Field(gt=0.0, le=1.0)]
    as_built: AsBuiltConfig


class FaultsConfig(ConfigModel):
    """Schema of ``configs/faults.yaml``: one entry per kind of fault."""

    encoder_offset: RangeMradConfig
    thermal_expansion: ThermalConfig
    link_length: RangeMmConfig
    tool_offset: RangeMmConfig
    tool_tilt: RangeMradConfig
    imager_shift_one: RangeMmConfig
    imager_shift_both: RangeMmConfig
    imager_tilt_one: RangeMradConfig
    imager_tilt_both: RangeMradConfig
    registration_noise: RangeMmConfig
    registration_bias: RangeMmConfig
    stale_calibration: StaleCalibrationConfig


def load_faults_config(path: Path) -> FaultsConfig:
    """Read and validate the fault catalogue file at ``path``."""
    return load_config(path, FaultsConfig)


@dataclass(frozen=True, eq=False)
class Fault:
    """One kind of fault: a perturbation of the machine state with a magnitude.

    Attributes
    ----------
    key
        Short name that identifies the fault.
    label
        Plain-language name for figures and tables.
    unit
        Unit in which the magnitude is given: ``"mrad"``, ``"mm"``, ``"K"`` or
        ``"fraction"``.
    max_magnitude
        Largest magnitude of interest, in ``unit``: the end of the range this
        project sweeps, not a tolerance.
    source
        The error source the fault belongs to.
    perturb
        The perturbation itself: from a state, a magnitude in ``unit`` and a
        random generator to the state with the fault added. Called through
        ``apply``.
    """

    key: str
    label: str
    unit: str
    max_magnitude: float
    source: ErrorSource
    perturb: Perturbation


def apply(
    fault: Fault, state: MachineState, magnitude: float, rng: np.random.Generator
) -> MachineState:
    """Return ``state`` with ``fault`` of the given magnitude added to it.

    The fault adds to whatever error ``state`` already holds. Where a fault
    leaves a direction, a sign or a choice open, it is drawn from ``rng``, so
    an average over ``rng`` is an average over the ways the fault can occur.

    Parameters
    ----------
    fault
        The kind of fault.
    state
        The state of the machine before the fault.
    magnitude
        Size of the fault in ``fault.unit``, zero or positive.
    rng
        Source of the directions, signs and choices.

    Returns
    -------
    The state with the fault. A magnitude of zero returns ``state`` itself
    and draws nothing from ``rng``.

    Raises
    ------
    ValueError
        If the magnitude is negative, NaN or infinite, or the fault cannot
        occur in ``state`` (a path calibration that does not exist cannot go
        stale).
    """
    if not (np.isfinite(magnitude) and magnitude >= 0.0):
        raise ValueError(
            f"{fault.key}: the magnitude must be finite and zero or positive, "
            f"got {magnitude}"
        )
    if magnitude == 0.0:
        return state
    return fault.perturb(state, magnitude, rng)


def _sign(rng: np.random.Generator) -> float:
    """Return +1 or -1, each with probability one half."""
    return float(rng.choice((-1.0, 1.0)))


def _direction(rng: np.random.Generator) -> FloatArray:
    """Return a unit vector of uniformly random direction, shape (3,)."""
    vector = rng.standard_normal(3)
    unit: FloatArray = vector / np.linalg.norm(vector)
    return unit


def _direction_in_plane(rng: np.random.Generator) -> FloatArray:
    """Return a unit vector of uniformly random direction in a plane, shape (2,)."""
    angle_rad = rng.uniform(0.0, 2.0 * np.pi)
    return np.array([np.cos(angle_rad), np.sin(angle_rad)])


def _with_arm(state: MachineState, **added: FloatArray) -> MachineState:
    """Return ``state`` with arrays added to the named fields of its arm error."""
    fields = {name: getattr(state.arm, name) + delta for name, delta in added.items()}
    return replace(state, arm=replace(state.arm, **fields))


def _with_imaging(state: MachineState, **added: FloatArray) -> MachineState:
    """Return ``state`` with arrays added to the named fields of its imaging error."""
    fields = {
        name: getattr(state.imaging, name) + delta for name, delta in added.items()
    }
    return replace(state, imaging=replace(state.imaging, **fields))


def _encoder_offset(
    joint: int, state: MachineState, mrad: float, rng: np.random.Generator
) -> MachineState:
    """Add an encoder offset of ``mrad`` to joint ``joint`` (from 0), sign drawn."""
    offset_rad = np.zeros(JOINT_COUNT)
    offset_rad[joint] = _sign(rng) * mrad * RAD_PER_MRAD
    return _with_arm(state, encoder_offset_rad=offset_rad)


@dataclass(frozen=True, eq=False)
class LinkDimensions:
    """Nominal link lengths and link offsets of the arm, mm.

    Attributes
    ----------
    length_mm
        DH link length ``a`` of each table row, shape (6,).
    offset_mm
        DH link offset ``d`` of each table row, shape (6,).
    """

    length_mm: FloatArray
    offset_mm: FloatArray

    def __post_init__(self) -> None:
        """Freeze both arrays and check their shapes."""
        freeze_fields(self, dict.fromkeys(("length_mm", "offset_mm"), (JOINT_COUNT,)))


def _thermal_growth(
    links: LinkDimensions,
    expansion_per_kelvin: float,
    state: MachineState,
    kelvin: float,
    _rng: np.random.Generator,
) -> MachineState:
    """Grow every link length and link offset by the expansion of ``kelvin``."""
    growth = expansion_per_kelvin * kelvin
    return _with_arm(
        state,
        link_length_delta_mm=growth * links.length_mm,
        link_offset_delta_mm=growth * links.offset_mm,
    )


def _link_change(
    links: LinkDimensions, state: MachineState, mm: float, rng: np.random.Generator
) -> MachineState:
    """Change one non-zero link dimension by ``mm``; which one and the sign are drawn.

    The link is drawn first, then the sign.
    """
    dimensions = np.concatenate([links.length_mm, links.offset_mm])
    change_mm = np.zeros(dimensions.shape)
    chosen = rng.choice(np.flatnonzero(dimensions))
    change_mm[chosen] = _sign(rng) * mm
    return _with_arm(
        state,
        link_length_delta_mm=change_mm[:JOINT_COUNT],
        link_offset_delta_mm=change_mm[JOINT_COUNT:],
    )


def _tool_offset(
    state: MachineState, mm: float, rng: np.random.Generator
) -> MachineState:
    """Shift the radiation source by ``mm`` across the beam, direction drawn."""
    offset_mm = np.append(mm * _direction_in_plane(rng), 0.0)
    return _with_arm(state, tool_offset_mm=offset_mm)


def _tool_tilt(
    state: MachineState, mrad: float, rng: np.random.Generator
) -> MachineState:
    """Tilt the radiation axis by ``mrad``, direction drawn."""
    tilt_rad = mrad * RAD_PER_MRAD * _direction_in_plane(rng)
    return _with_arm(state, tool_tilt_rad=tilt_rad)


def _affected_cameras(
    both: bool, camera_count: int, rng: np.random.Generator
) -> FloatArray:
    """Return a column of ones for the cameras a fault moves, shape (n, 1).

    Every camera when ``both`` is true; otherwise one camera, drawn from
    ``rng``.
    """
    if both:
        return np.ones((camera_count, 1))
    chosen = rng.integers(camera_count)
    affected: FloatArray = (np.arange(camera_count) == chosen)[:, None].astype(float)
    return affected


def _imager_shift(
    both: bool, state: MachineState, mm: float, rng: np.random.Generator
) -> MachineState:
    """Shift one camera or both by ``mm``; the direction, then the camera, drawn."""
    shift_mm = mm * _direction(rng)
    count = len(state.imaging.camera_translation_mm)
    affected = _affected_cameras(both, count, rng)
    return _with_imaging(state, camera_translation_mm=affected * shift_mm)


def _imager_tilt(
    both: bool, state: MachineState, mrad: float, rng: np.random.Generator
) -> MachineState:
    """Tilt one camera or both by ``mrad``; the axis, then the camera, drawn."""
    tilt_rad = mrad * RAD_PER_MRAD * _direction(rng)
    count = len(state.imaging.camera_rotation_rad)
    affected = _affected_cameras(both, count, rng)
    return _with_imaging(state, camera_rotation_rad=affected * tilt_rad)


def _registration_noise(
    state: MachineState, mm: float, _rng: np.random.Generator
) -> MachineState:
    """Add ``mm`` per axis of registration noise, in quadrature."""
    noise_mm = float(np.hypot(state.imaging.registration_noise_mm, mm))
    return replace(
        state, imaging=replace(state.imaging, registration_noise_mm=noise_mm)
    )


def _registration_bias(
    state: MachineState, mm: float, rng: np.random.Generator
) -> MachineState:
    """Add a registration bias of ``mm``, direction drawn."""
    return _with_imaging(state, registration_bias_mm=mm * _direction(rng))


@dataclass(frozen=True)
class AsBuiltSpread:
    """Standard deviations of the as-built deviation of an arm from nominal.

    Attributes
    ----------
    encoder_offset_rad
        Of the encoder offset of each joint, rad.
    link_dimension_mm
        Of each link length and each link offset, mm.
    link_twist_rad
        Of each link twist, rad.
    """

    encoder_offset_rad: float
    link_dimension_mm: float
    link_twist_rad: float


def _as_built_deviation(
    spread: AsBuiltSpread, rng: np.random.Generator
) -> KinematicError:
    """Return an as-built deviation of the arm, drawn from ``rng``; the tool is exact.

    Four arrays of six standard normal numbers are drawn, in the order of the
    fields of ``KinematicError``: encoder offsets, link lengths, link twists,
    link offsets.
    """
    encoder_rad = spread.encoder_offset_rad * rng.standard_normal(JOINT_COUNT)
    length_mm = spread.link_dimension_mm * rng.standard_normal(JOINT_COUNT)
    twist_rad = spread.link_twist_rad * rng.standard_normal(JOINT_COUNT)
    offset_mm = spread.link_dimension_mm * rng.standard_normal(JOINT_COUNT)
    return KinematicError(
        encoder_rad, length_mm, twist_rad, offset_mm, np.zeros(3), np.zeros(2)
    )


def _plus(
    error: KinematicError, deviation: KinematicError, share: float
) -> KinematicError:
    """Return ``error`` plus ``share`` times the arm part of ``deviation``."""
    return replace(
        error,
        encoder_offset_rad=error.encoder_offset_rad
        + share * deviation.encoder_offset_rad,
        link_length_delta_mm=error.link_length_delta_mm
        + share * deviation.link_length_delta_mm,
        link_twist_delta_rad=error.link_twist_delta_rad
        + share * deviation.link_twist_delta_rad,
        link_offset_delta_mm=error.link_offset_delta_mm
        + share * deviation.link_offset_delta_mm,
    )


def _stale_calibration(
    spread: AsBuiltSpread,
    state: MachineState,
    fraction: float,
    rng: np.random.Generator,
) -> MachineState:
    """Make the path calibration stale by ``fraction`` of an as-built deviation.

    The arm gains an as-built deviation drawn from ``rng``. The calibration
    record gains that deviation less ``fraction`` of it: the record is for an
    arm that differs from the present one by that fraction, so a fraction of
    one leaves a record that corrects nothing of the deviation.

    Raises
    ------
    ValueError
        If the path of ``state`` was never calibrated.
    """
    if state.arm_at_calibration is None:
        raise ValueError(
            "stale_calibration: the path was never calibrated, so no "
            "calibration can go stale"
        )
    deviation = _as_built_deviation(spread, rng)
    return replace(
        state,
        arm=_plus(state.arm, deviation, 1.0),
        arm_at_calibration=_plus(state.arm_at_calibration, deviation, 1.0 - fraction),
    )


def _encoder_faults(config: RangeMradConfig) -> tuple[Fault, ...]:
    """Return the encoder offset faults, one per joint, in joint order."""
    return tuple(
        Fault(
            key=f"encoder_offset_joint_{joint + 1}",
            label=f"encoder offset, joint {joint + 1}",
            unit=MILLIRADIANS,
            max_magnitude=config.max_mrad,
            source=ErrorSource.ENCODER_OFFSET,
            perturb=partial(_encoder_offset, joint),
        )
        for joint in range(JOINT_COUNT)
    )


def _arm_faults(config: FaultsConfig, arm: RobotModel) -> tuple[Fault, ...]:
    """Return the faults of the links, of the tool and of the path calibration.

    The stale path calibration mixes encoder offsets and link geometry; it is
    filed under the encoder offsets, which make up most of its effect.
    """
    links = LinkDimensions(arm.a_mm, arm.d_mm)
    thermal = config.thermal_expansion
    as_built = config.stale_calibration.as_built
    spread = AsBuiltSpread(
        encoder_offset_rad=as_built.encoder_offset_mrad * RAD_PER_MRAD,
        link_dimension_mm=as_built.link_dimension_mm,
        link_twist_rad=as_built.link_twist_mrad * RAD_PER_MRAD,
    )
    return (
        Fault(
            key="thermal_expansion",
            label="thermal growth of the links",
            unit=KELVIN,
            max_magnitude=thermal.max_kelvin,
            source=ErrorSource.LINK_GEOMETRY,
            perturb=partial(_thermal_growth, links, thermal.expansion_per_kelvin),
        ),
        Fault(
            key="link_length",
            label="length change of one link",
            unit=MILLIMETRES,
            max_magnitude=config.link_length.max_mm,
            source=ErrorSource.LINK_GEOMETRY,
            perturb=partial(_link_change, links),
        ),
        Fault(
            key="tool_offset",
            label="tool offset",
            unit=MILLIMETRES,
            max_magnitude=config.tool_offset.max_mm,
            source=ErrorSource.TOOL_POSE,
            perturb=_tool_offset,
        ),
        Fault(
            key="tool_tilt",
            label="tool tilt",
            unit=MILLIRADIANS,
            max_magnitude=config.tool_tilt.max_mrad,
            source=ErrorSource.TOOL_POSE,
            perturb=_tool_tilt,
        ),
        Fault(
            key="stale_calibration",
            label="stale path calibration",
            unit=FRACTION,
            max_magnitude=config.stale_calibration.max_fraction,
            source=ErrorSource.ENCODER_OFFSET,
            perturb=partial(_stale_calibration, spread),
        ),
    )


def _imaging_faults(config: FaultsConfig) -> tuple[Fault, ...]:
    """Return the faults of the imagers and of the registration."""
    return (
        Fault(
            key="imager_shift_one",
            label="shift of one imager",
            unit=MILLIMETRES,
            max_magnitude=config.imager_shift_one.max_mm,
            source=ErrorSource.CAMERA_SHIFT,
            perturb=partial(_imager_shift, False),
        ),
        Fault(
            key="imager_shift_both",
            label="shift of both imagers",
            unit=MILLIMETRES,
            max_magnitude=config.imager_shift_both.max_mm,
            source=ErrorSource.CAMERA_SHIFT,
            perturb=partial(_imager_shift, True),
        ),
        Fault(
            key="imager_tilt_one",
            label="tilt of one imager",
            unit=MILLIRADIANS,
            max_magnitude=config.imager_tilt_one.max_mrad,
            source=ErrorSource.CAMERA_TILT,
            perturb=partial(_imager_tilt, False),
        ),
        Fault(
            key="imager_tilt_both",
            label="tilt of both imagers",
            unit=MILLIRADIANS,
            max_magnitude=config.imager_tilt_both.max_mrad,
            source=ErrorSource.CAMERA_TILT,
            perturb=partial(_imager_tilt, True),
        ),
        Fault(
            key="registration_noise",
            label="registration noise",
            unit=MILLIMETRES,
            max_magnitude=config.registration_noise.max_mm,
            source=ErrorSource.REGISTRATION_NOISE,
            perturb=_registration_noise,
        ),
        Fault(
            key="registration_bias",
            label="registration bias",
            unit=MILLIMETRES,
            max_magnitude=config.registration_bias.max_mm,
            source=ErrorSource.REGISTRATION_NOISE,
            perturb=_registration_bias,
        ),
    )


def fault_catalogue(config: FaultsConfig, arm: RobotModel) -> tuple[Fault, ...]:
    """Return every fault of the catalogue, in a fixed order.

    The order is: the encoder offset of each joint, the thermal growth and
    the mechanical change of the links, the tool offset and tilt, the stale
    path calibration, the shift and the tilt of one imager and of both, and
    the registration noise and bias.

    Parameters
    ----------
    config
        Sweep ranges and model settings of ``configs/faults.yaml``.
    arm
        The nominal arm, whose link lengths and offsets in mm the faults of
        the links act on.
    """
    return (
        *_encoder_faults(config.encoder_offset),
        *_arm_faults(config, arm),
        *_imaging_faults(config),
    )
