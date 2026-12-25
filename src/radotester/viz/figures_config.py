"""Schema of ``configs/figures.yaml``: what each 2D figure sweeps and how large it is.

One section per figure. Nothing in the file is a property of the machine.
Lengths are in mm, detector coordinates in px, image sizes in px, and angles
in the unit named by the field: the small tilts swept here are in milliradians
and are converted to rad when the sweep settings are built.
"""

from pathlib import Path
from typing import Annotated, Self

import numpy as np
from pydantic import (
    Field,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

from radotester.configio import ConfigModel, Vector3, load_config
from radotester.montecarlo.localization import RoomAxis, SweepSettings
from radotester.montecarlo.parallel import RunSettings
from radotester.montecarlo.sensitivity import SobolSettings, StudySettings

MRAD_PER_RAD = 1e3

# Fewest magnitudes that make a line.
MIN_SWEEP_LENGTH = 2

# Fewest deliveries that have a standard deviation.
MIN_HISTOGRAM_SAMPLES = 2

Magnitudes = Annotated[tuple[NonNegativeFloat, ...], Field(min_length=MIN_SWEEP_LENGTH)]


class LocalizationFigureConfig(ConfigModel):
    """Sweeps and size of the localisation error figure as written in YAML.

    ``trial_count`` is the number of noise trials behind each point of the
    detector-noise curve. The three sweeps list their magnitudes in increasing
    order: ``pixel_noise_px`` in px, ``camera_tilt_mrad`` in milliradians about
    the room axis ``tilt_axis``, and ``camera_shift_mm`` in mm along the room
    axis ``shift_axis``. ``size_px`` is the width and height of the image.
    """

    trial_count: PositiveInt
    pixel_noise_px: Magnitudes
    tilt_axis: RoomAxis
    camera_tilt_mrad: Magnitudes
    shift_axis: RoomAxis
    camera_shift_mm: Magnitudes
    size_px: tuple[PositiveInt, PositiveInt]

    @model_validator(mode="after")
    def _magnitudes_increase(self) -> Self:
        for name in ("pixel_noise_px", "camera_tilt_mrad", "camera_shift_mm"):
            if np.any(np.diff(getattr(self, name)) <= 0.0):
                raise ValueError(f"{name} must be strictly increasing")
        return self


class DoseFigureConfig(ConfigModel):
    """Size and axis ticks of the planned dose figure as written in YAML.

    ``size_px`` is the width and height of the image and ``tick_step_mm`` the
    distance in mm between neighbouring ticks on both axes of a film.
    """

    size_px: tuple[PositiveInt, PositiveInt]
    tick_step_mm: PositiveFloat


class BlurFigureConfig(ConfigModel):
    """Error and layout of the systematic against random figure as written in YAML.

    ``magnitude_mm`` is the length in mm of the systematic registration bias
    and the root-mean-square length per beam of the random registration noise.
    ``direction`` is the direction of the bias in the room frame, of any
    length above zero. ``film`` names the film of the dose model that is
    shown; the dose profiles run along its first axis. ``view_half_width_mm``
    is how far from the target centre each film panel and the profiles reach,
    ``tick_step_mm`` the distance between neighbouring ticks along a film
    axis, both in mm, and ``size_px`` the width and height of the image.
    """

    magnitude_mm: NonNegativeFloat
    direction: Vector3
    film: str
    view_half_width_mm: PositiveFloat
    tick_step_mm: PositiveFloat
    size_px: tuple[PositiveInt, PositiveInt]

    @model_validator(mode="after")
    def _direction_has_a_length(self) -> Self:
        if not np.linalg.norm(self.direction) > 0.0:
            raise ValueError("direction must not be the zero vector")
        return self


class ErrorBudgetFigureConfig(ConfigModel):
    """Runs and size of the error budget figure as written in YAML.

    ``base_sample_count`` is the size of the base sample of the Sobol design,
    a power of two; ``resample_count`` and ``confidence_level`` are the number
    of bootstrap resamples and the level, between zero and one, of the
    confidence intervals of the indices. ``comparison_sample_count`` is the
    number of samples behind the root-sum-square comparison. ``worker_count``
    processes each take ``chunk_size`` deliveries at a time; neither changes
    a result. ``size_px`` is the width and height of the image.
    """

    base_sample_count: PositiveInt
    resample_count: PositiveInt
    confidence_level: Annotated[float, Field(gt=0.0, lt=1.0)]
    comparison_sample_count: PositiveInt
    worker_count: PositiveInt
    chunk_size: PositiveInt
    size_px: tuple[PositiveInt, PositiveInt]

    @model_validator(mode="after")
    def _base_sample_is_a_power_of_two(self) -> Self:
        if self.base_sample_count & (self.base_sample_count - 1):
            raise ValueError("base_sample_count must be a power of two")
        return self


class E2EHistogramFigureConfig(ConfigModel):
    """Run and layout of the end-to-end histogram as written in YAML.

    ``sample_count`` is the number of simulated deliveries, at least
    ``MIN_HISTOGRAM_SAMPLES``, and ``bin_width_mm`` the width in mm of a bin
    of the histogram. ``worker_count`` processes each take ``chunk_size``
    deliveries at a time; neither changes a result. ``size_px`` is the width
    and height of the image.
    """

    sample_count: Annotated[int, Field(ge=MIN_HISTOGRAM_SAMPLES)]
    bin_width_mm: PositiveFloat
    worker_count: PositiveInt
    chunk_size: PositiveInt
    size_px: tuple[PositiveInt, PositiveInt]


class CoverageFiguresConfig(ConfigModel):
    """Sizes of the two figures of the coverage analysis as written in YAML.

    ``matrix_size_px`` is the width and height of the coverage matrix and
    ``undetected_size_px`` those of the ranking of the faults that pass every
    test. What the analysis runs is in ``configs/coverage.yaml``.
    """

    matrix_size_px: tuple[PositiveInt, PositiveInt]
    undetected_size_px: tuple[PositiveInt, PositiveInt]


class DiagnosisFigureConfig(ConfigModel):
    """Sizes of the two figures of the fault classifier as written in YAML.

    ``confusion_size_px`` is the width and height of the confusion matrix and
    ``nodes_size_px`` those of the accuracy against nodes measured and fault
    size. ``min_cell_percent`` is the smallest share of a row, in per cent,
    that is written in a cell of the matrix. What the study runs is in
    ``configs/diagnosis.yaml``.
    """

    confusion_size_px: tuple[PositiveInt, PositiveInt]
    nodes_size_px: tuple[PositiveInt, PositiveInt]
    min_cell_percent: PositiveFloat


class FiguresConfig(ConfigModel):
    """Schema of ``configs/figures.yaml``."""

    localization: LocalizationFigureConfig
    dose_plan: DoseFigureConfig
    systematic_vs_random: BlurFigureConfig
    error_budget: ErrorBudgetFigureConfig
    e2e_histogram: E2EHistogramFigureConfig
    coverage: CoverageFiguresConfig
    diagnosis: DiagnosisFigureConfig


def load_figures_config(path: Path) -> FiguresConfig:
    """Read and validate the figure configuration file at ``path``."""
    return load_config(path, FiguresConfig)


def sweep_settings(config: LocalizationFigureConfig) -> SweepSettings:
    """Build the sweep settings (mm, rad, px) from a validated configuration."""
    return SweepSettings(
        trial_count=config.trial_count,
        pixel_noise_px=np.array(config.pixel_noise_px),
        tilt_axis=config.tilt_axis,
        camera_tilt_rad=np.array(config.camera_tilt_mrad) / MRAD_PER_RAD,
        shift_axis=config.shift_axis,
        camera_shift_mm=np.array(config.camera_shift_mm),
    )


def study_settings(config: ErrorBudgetFigureConfig) -> StudySettings:
    """Build the settings of the error budget study from a validated configuration."""
    return StudySettings(
        sobol=SobolSettings(
            base_sample_count=config.base_sample_count,
            resample_count=config.resample_count,
            confidence_level=config.confidence_level,
        ),
        comparison_sample_count=config.comparison_sample_count,
        run=RunSettings(config.worker_count, config.chunk_size),
    )


def histogram_run_settings(config: E2EHistogramFigureConfig) -> RunSettings:
    """Build the settings of the run behind the end-to-end histogram."""
    return RunSettings(config.worker_count, config.chunk_size)
