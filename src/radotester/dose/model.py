"""Dose model settings: beam, virtual films, target ball and their YAML schema.

Lengths in mm. Every position is in the ``target`` frame: fixed in the phantom,
with its origin at the target centre. The phantom is a sphere centred on that
origin. Levels are fractions of a maximum, between 0 and 1.
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self, get_args

import numpy as np
from pydantic import (
    AfterValidator,
    Field,
    NonNegativeFloat,
    PositiveFloat,
    model_validator,
)
from scipy.special import ndtri

from radotester.configio import ConfigModel, load_config
from radotester.transforms import FloatArray, freeze_fields

AxisName = Literal["x", "y", "z"]
AXIS_NAMES: tuple[AxisName, ...] = get_args(AxisName)

# Fewest films from which a displacement in three dimensions can be measured.
MIN_FILM_COUNT = 2


def _positive(value: float, name: str) -> None:
    """Raise ``ValueError`` unless ``value`` is finite and above zero."""
    if not (np.isfinite(value) and value > 0.0):
        raise ValueError(f"{name}: must be finite and positive, got {value}")


def _is_whole(ratio: float) -> bool:
    """Return whether ``ratio`` is a whole number, to the round-off of a division."""
    return math.isclose(ratio, round(ratio))


def _level_pair(levels: tuple[float, float], name: str) -> None:
    """Raise ``ValueError`` unless ``levels`` are fractions, the upper one first."""
    upper, lower = levels
    if not 0.0 < lower < upper < 1.0:
        raise ValueError(
            f"{name}: expected (upper, lower) with 0 < lower < upper < 1, got {levels}"
        )


@dataclass(frozen=True, eq=False)
class BeamModel:
    """One treatment beam and the phantom it is attenuated in.

    Attributes
    ----------
    reference_distance_mm
        Distance from the source at which the field is stated.
    field_radius_mm
        Radius, at the reference distance, at which the profile is one half.
    penumbra_sigma_mm
        Standard deviation of the Gaussian edge of the profile at the
        reference distance.
    attenuation_per_mm
        Exponential attenuation per mm of depth in the phantom; zero switches
        attenuation off.
    phantom_radius_mm
        Radius of the spherical phantom about the target centre.

    Raises
    ------
    ValueError
        If a length is not finite and positive, or the attenuation is not
        finite and zero or positive.
    """

    reference_distance_mm: float
    field_radius_mm: float
    penumbra_sigma_mm: float
    attenuation_per_mm: float
    phantom_radius_mm: float

    def __post_init__(self) -> None:
        """Check every value."""
        for name in (
            "reference_distance_mm",
            "field_radius_mm",
            "penumbra_sigma_mm",
            "phantom_radius_mm",
        ):
            _positive(getattr(self, name), name)
        if not (np.isfinite(self.attenuation_per_mm) and self.attenuation_per_mm >= 0):
            raise ValueError(
                "attenuation_per_mm: must be finite and zero or positive, got "
                f"{self.attenuation_per_mm}"
            )


@dataclass(frozen=True, eq=False)
class FilmPlane:
    """A square virtual film through the target centre.

    Pixel centres lie at whole multiples of the pixel size from the target
    centre along both film axes, so one pixel centre lies on the target centre.

    Attributes
    ----------
    name
        Label of the film.
    u_axis, v_axis
        The two in-plane axes in the target frame, unit vectors at right
        angles, shape (3,) each.
    half_width_mm
        Distance from the target centre to the outermost pixel centres along
        either axis; a whole number of pixels.
    pixel_mm
        Side of one square pixel.

    Raises
    ------
    ValueError
        If an axis is not of shape (3,), the two axes are not unit vectors at
        right angles, a size is not finite and positive, or the half width is
        not a whole number of pixels.
    """

    name: str
    u_axis: FloatArray
    v_axis: FloatArray
    half_width_mm: float
    pixel_mm: float

    def __post_init__(self) -> None:
        """Freeze both axes and check them and the sizes."""
        freeze_fields(self, {"u_axis": (3,), "v_axis": (3,)})
        axes = np.stack([self.u_axis, self.v_axis])
        if not np.allclose(axes @ axes.T, np.eye(len(axes))):
            raise ValueError(
                f"film {self.name}: u_axis and v_axis must be unit vectors at "
                f"right angles, got {self.u_axis.tolist()} and {self.v_axis.tolist()}"
            )
        _positive(self.half_width_mm, "half_width_mm")
        _positive(self.pixel_mm, "pixel_mm")
        if not _is_whole(self.half_width_mm / self.pixel_mm):
            raise ValueError(
                f"half_width_mm: {self.half_width_mm} is not a whole number of "
                f"pixels of {self.pixel_mm} mm"
            )

    @property
    def pixel_centres_mm(self) -> FloatArray:
        """Film coordinate of the pixel centres along either axis, ascending, mm."""
        half_count = round(self.half_width_mm / self.pixel_mm)
        steps = np.arange(-half_count, half_count + 1, dtype=np.float64)
        centres: FloatArray = self.pixel_mm * steps
        return centres


@dataclass(frozen=True, eq=False)
class TargetBall:
    """The ball target at the target centre and the grid its dose is sampled on.

    Attributes
    ----------
    radius_mm
        Radius of the ball.
    voxel_mm
        Side of one cubic voxel.

    Raises
    ------
    ValueError
        If a size is not finite and positive.
    """

    radius_mm: float
    voxel_mm: float

    def __post_init__(self) -> None:
        """Check both sizes."""
        _positive(self.radius_mm, "radius_mm")
        _positive(self.voxel_mm, "voxel_mm")


@dataclass(frozen=True, eq=False)
class E2EMetric:
    """Levels at which the end-to-end test reads a film, and how finely.

    Attributes
    ----------
    isodose_level
        Fraction of a film's maximum above which its dose enters the centroid.
    penumbra_levels
        Upper and lower fraction of a film's maximum between which the blur
        is measured.
    profile_step_px
        Distance, in pixels of a film, between the samples of the dose
        profiles on which the two penumbra levels are located.

    Raises
    ------
    ValueError
        If a level is not strictly between 0 and 1, the penumbra levels are
        not given upper first, or the step is not above 0 and at most 1.
    """

    isodose_level: float
    penumbra_levels: tuple[float, float]
    profile_step_px: float

    def __post_init__(self) -> None:
        """Check the levels and the step, and store the pair as a tuple."""
        if not 0.0 < self.isodose_level < 1.0:
            raise ValueError(
                f"isodose_level: must lie between 0 and 1, got {self.isodose_level}"
            )
        _level_pair(self.penumbra_levels, "penumbra_levels")
        object.__setattr__(self, "penumbra_levels", tuple(self.penumbra_levels))
        if not 0.0 < self.profile_step_px <= 1.0:
            raise ValueError(
                "profile_step_px: must be above 0 and at most 1 pixel, got "
                f"{self.profile_step_px}"
            )


@dataclass(frozen=True, eq=False)
class DoseModel:
    """Everything the dose calculation and the end-to-end metric are run with.

    Attributes
    ----------
    beam
        The beam and the phantom.
    films
        The films at the pixel size used for analysis.
    display_films
        The same planes at the pixel size used for display.
    ball
        The ball target.
    metric
        Levels of the end-to-end metric.

    Raises
    ------
    ValueError
        If a film or the ball reaches outside the phantom.
    """

    beam: BeamModel
    films: tuple[FilmPlane, ...]
    display_films: tuple[FilmPlane, ...]
    ball: TargetBall
    metric: E2EMetric

    def __post_init__(self) -> None:
        """Store the films as tuples and check that all lies inside the phantom."""
        object.__setattr__(self, "films", tuple(self.films))
        object.__setattr__(self, "display_films", tuple(self.display_films))
        radius_mm = self.beam.phantom_radius_mm
        for film in (*self.films, *self.display_films):
            if np.hypot(film.half_width_mm, film.half_width_mm) > radius_mm:
                raise ValueError(
                    f"film {film.name}: a square of half width {film.half_width_mm} "
                    f"mm does not fit in a phantom of radius {radius_mm} mm"
                )
        if self.ball.radius_mm > radius_mm:
            raise ValueError(
                f"target ball of radius {self.ball.radius_mm} mm does not fit in "
                f"a phantom of radius {radius_mm} mm"
            )


def _ordered_levels(levels: tuple[float, float]) -> tuple[float, float]:
    """Return ``levels`` unchanged if the upper one comes first."""
    _level_pair(levels, "levels")
    return levels


Level = Annotated[float, Field(gt=0.0, lt=1.0)]
LevelPair = Annotated[tuple[Level, Level], AfterValidator(_ordered_levels)]


class PenumbraConfig(ConfigModel):
    """Lateral fall-off of a beam: the distance in mm between two profile levels."""

    width_mm: PositiveFloat
    levels: LevelPair

    def sigma_mm(self) -> float:
        """Return the standard deviation in mm of the Gaussian edge of that width."""
        upper, lower = self.levels
        return float(self.width_mm / (ndtri(upper) - ndtri(lower)))


class BeamConfig(ConfigModel):
    """One beam as written in YAML, stated at the reference distance."""

    field_diameter_mm: PositiveFloat
    penumbra: PenumbraConfig
    attenuation_per_mm: NonNegativeFloat


class MetricConfig(ConfigModel):
    """Levels of the end-to-end metric; ``penumbra_levels`` is upper, then lower.

    ``profile_step_px`` is the distance between two samples of the dose
    profiles of the blur, in pixels of a film.
    """

    isodose_level: Level
    penumbra_levels: LevelPair
    profile_step_px: Annotated[float, Field(gt=0.0, le=1.0)]


class TargetConfig(ConfigModel):
    """The ball target and the voxel size its dose is sampled with, mm."""

    radius_mm: PositiveFloat
    voxel_mm: PositiveFloat


class FilmPlaneConfig(ConfigModel):
    """One film: its name and the target axes along its u and v directions."""

    name: Annotated[str, Field(min_length=1)]
    axes: tuple[AxisName, AxisName]

    @model_validator(mode="after")
    def _axes_differ(self) -> Self:
        if self.axes[0] == self.axes[1]:
            raise ValueError("a film must span two different axes")
        return self


class FilmsConfig(ConfigModel):
    """The virtual films: one size, two pixel sizes and the planes, mm."""

    half_width_mm: PositiveFloat
    analysis_pixel_mm: PositiveFloat
    display_pixel_mm: PositiveFloat
    planes: Annotated[tuple[FilmPlaneConfig, ...], Field(min_length=MIN_FILM_COUNT)]

    @model_validator(mode="after")
    def _whole_number_of_pixels(self) -> Self:
        for pixel_mm in (self.analysis_pixel_mm, self.display_pixel_mm):
            if not _is_whole(self.half_width_mm / pixel_mm):
                raise ValueError(
                    "half_width_mm must be a whole number of pixels of either size"
                )
        return self

    @model_validator(mode="after")
    def _planes_see_every_axis(self) -> Self:
        names = [plane.name for plane in self.planes]
        if len(set(names)) != len(names):
            raise ValueError("film names must differ")
        seen = {axis for plane in self.planes for axis in plane.axes}
        if seen != set(AXIS_NAMES):
            raise ValueError("the films together must span the x, y and z axes")
        return self


class DoseConfig(ConfigModel):
    """Schema of ``configs/dose.yaml``."""

    beam: BeamConfig
    metric: MetricConfig
    target: TargetConfig
    films: FilmsConfig


def _film_planes(config: FilmsConfig, pixel_mm: float) -> tuple[FilmPlane, ...]:
    """Build the configured films with pixels of side ``pixel_mm``."""
    axes = np.eye(len(AXIS_NAMES))
    return tuple(
        FilmPlane(
            name=plane.name,
            u_axis=axes[AXIS_NAMES.index(plane.axes[0])],
            v_axis=axes[AXIS_NAMES.index(plane.axes[1])],
            half_width_mm=config.half_width_mm,
            pixel_mm=pixel_mm,
        )
        for plane in config.planes
    )


def dose_model(
    config: DoseConfig, source_to_target_mm: float, phantom_radius_mm: float
) -> DoseModel:
    """Build the dose model (mm) from a validated configuration.

    Parameters
    ----------
    config
        The beam, the metric levels, the ball target and the films.
    source_to_target_mm
        Distance from the source to the target of the node set, taken as the
        reference distance at which the field of ``config`` is stated.
    phantom_radius_mm
        Radius of the spherical phantom about the target centre.

    Raises
    ------
    ValueError
        If a film or the ball reaches outside the phantom.
    """
    beam = BeamModel(
        reference_distance_mm=source_to_target_mm,
        field_radius_mm=config.beam.field_diameter_mm / 2.0,
        penumbra_sigma_mm=config.beam.penumbra.sigma_mm(),
        attenuation_per_mm=config.beam.attenuation_per_mm,
        phantom_radius_mm=phantom_radius_mm,
    )
    return DoseModel(
        beam=beam,
        films=_film_planes(config.films, config.films.analysis_pixel_mm),
        display_films=_film_planes(config.films, config.films.display_pixel_mm),
        ball=TargetBall(config.target.radius_mm, config.target.voxel_mm),
        metric=E2EMetric(
            config.metric.isodose_level,
            config.metric.penumbra_levels,
            config.metric.profile_step_px,
        ),
    )


def load_dose_config(path: Path) -> DoseConfig:
    """Read and validate the dose configuration file at ``path``."""
    return load_config(path, DoseConfig)
