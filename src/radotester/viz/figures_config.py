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

from radotester.configio import ConfigModel, load_config
from radotester.montecarlo.localization import RoomAxis, SweepSettings

MRAD_PER_RAD = 1e3

# Fewest magnitudes that make a line.
MIN_SWEEP_LENGTH = 2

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


class FiguresConfig(ConfigModel):
    """Schema of ``configs/figures.yaml``."""

    localization: LocalizationFigureConfig
    dose_plan: DoseFigureConfig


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
