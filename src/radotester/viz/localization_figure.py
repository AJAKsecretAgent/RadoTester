"""Figure: how imaging errors become an error in the localised target position.

The drawing of the sweeps computed by ``radotester.montecarlo.localization``,
which states what is swept and how. Three panels share the axis of target
position error in mm: detector noise in px, camera tilt in mrad and camera
shift in mm. The tilt and the shift each show two lines, one for each case of
camera motion: one camera moved, and both cameras moved the same way.

The figure has two keys. The colours, one per error source, are named below
the panels. The line styles of the two cases are named above the panels, at
the right, over the tilt and the shift and clear of the noise panel.
"""

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from radotester.errors.sources import ErrorSource
from radotester.montecarlo.localization import LocalizationSweep
from radotester.transforms import FloatArray
from radotester.viz.figures_config import MRAD_PER_RAD
from radotester.viz.style import (
    ERROR_SOURCES,
    SECONDARY_INK,
    SURFACE,
    new_figure,
    project_style,
    settle_layout,
)

# The two cases of a camera motion, the line style that tells them apart and
# the words for them in their key. The words say what was done to the
# cameras, so they cannot be read onto the detector noise, which is no camera
# motion and belongs to neither case.
ONE_CAMERA = "one"
BOTH_CAMERAS = "both"
CASE_LINESTYLES: MappingProxyType[str, Literal["--", "-"]] = MappingProxyType(
    {ONE_CAMERA: "--", BOTH_CAMERAS: "-"}
)
CASE_LABELS = MappingProxyType(
    {ONE_CAMERA: "one camera moved", BOTH_CAMERAS: "both cameras moved the same way"}
)


def line_name(source: ErrorSource, case: str | None) -> str:
    """Return the name under which the line of one error source is drawn.

    A line that shows one case of a camera motion is named by its source and
    that ``case``; a line that shows none, by its source alone.
    """
    return source.value if case is None else f"{source.value}:{case}"


def _draw_curve(
    axes: Axes,
    source: ErrorSource,
    case: str | None,
    magnitude: FloatArray,
    error_mm: FloatArray,
) -> None:
    """Draw position error in mm, shape (n,), against ``magnitude``, shape (n,).

    The line takes the colour of ``source``. With a ``case`` of camera motion
    it takes the line style of that case; with none it keeps the line style of
    the project, which is solid.
    """
    axes.plot(
        magnitude,
        error_mm,
        color=ERROR_SOURCES[source].colour,
        linestyle=None if case is None else CASE_LINESTYLES[case],
        marker="o",
        markeredgecolor=SURFACE,
        clip_on=False,
        gid=line_name(source, case),
    )


def _draw_systematic(
    axes: Axes,
    source: ErrorSource,
    magnitude: FloatArray,
    error_mm_by_case: Mapping[str, FloatArray],
) -> None:
    """Draw the length in mm of each case's position errors, shape (n, 3), mm."""
    for case, error_mm in error_mm_by_case.items():
        length_mm = np.linalg.norm(error_mm, axis=-1)
        _draw_curve(axes, source, case, magnitude, length_mm)


def _draw_curves(panels: Sequence[Axes], sweep: LocalizationSweep) -> None:
    """Draw the noise, tilt and shift curves of ``sweep`` on the three panels.

    Tilts are drawn in mrad, everything else in the units of ``sweep``. The
    noise curve is no case of a camera motion; the tilt and the shift are
    drawn once for each case.
    """
    noise_axes, tilt_axes, shift_axes = panels
    _draw_curve(
        noise_axes,
        ErrorSource.DETECTOR_NOISE,
        None,
        sweep.pixel_noise_px,
        sweep.noise_rms_error_mm,
    )
    _draw_systematic(
        tilt_axes,
        ErrorSource.CAMERA_TILT,
        sweep.camera_tilt_rad * MRAD_PER_RAD,
        {
            ONE_CAMERA: sweep.one_camera_tilt_error_mm,
            BOTH_CAMERAS: sweep.both_cameras_tilt_error_mm,
        },
    )
    _draw_systematic(
        shift_axes,
        ErrorSource.CAMERA_SHIFT,
        sweep.camera_shift_mm,
        {
            ONE_CAMERA: sweep.one_camera_shift_error_mm,
            BOTH_CAMERAS: sweep.both_cameras_shift_error_mm,
        },
    )


def _label_panels(panels: Sequence[Axes], sweep: LocalizationSweep) -> None:
    """Give the three panels their titles and their axis labels with units."""
    noise_axes, tilt_axes, shift_axes = panels
    noise_axes.set_title("Noisy X-ray images (random)")
    tilt_axes.set_title("Tilted X-ray camera (systematic)")
    shift_axes.set_title("Shifted X-ray camera (systematic)")
    noise_axes.set_xlabel("detector noise, standard deviation (px)")
    tilt_axes.set_xlabel(f"camera tilt about room {sweep.tilt_axis} (mrad)")
    shift_axes.set_xlabel(f"camera shift along room {sweep.shift_axis} (mm)")
    noise_axes.set_ylabel("target position error (mm)")
    noise_axes.set_ylim(bottom=0.0)


def _source_handles(sweep: LocalizationSweep) -> list[Line2D]:
    """Return the entries of the colour key: one per error source drawn."""
    notes = {ErrorSource.DETECTOR_NOISE: f" (RMS of {sweep.trial_count} trials)"}
    return [
        Line2D(
            [],
            [],
            color=ERROR_SOURCES[source].colour,
            label=ERROR_SOURCES[source].label + notes.get(source, ""),
        )
        for source in (
            ErrorSource.DETECTOR_NOISE,
            ErrorSource.CAMERA_TILT,
            ErrorSource.CAMERA_SHIFT,
        )
    ]


def _case_handles() -> list[Line2D]:
    """Return the entries of the line-style key: one per case of camera motion.

    Each is a line in a neutral ink, so that it keys the line style alone.
    """
    return [
        Line2D([], [], color=SECONDARY_INK, linestyle=linestyle, label=label)
        for linestyle, label in zip(
            CASE_LINESTYLES.values(), CASE_LABELS.values(), strict=True
        )
    ]


def _draw_keys(figure: Figure, sweep: LocalizationSweep) -> None:
    """Add the two keys of the figure, each one row outside the panels.

    The colour key is centred below the panels. The line-style key is above
    them at the right, over the tilt and the shift panels.
    """
    sources = _source_handles(sweep)
    cases = _case_handles()
    figure.legend(handles=sources, loc="outside lower center", ncols=len(sources))
    figure.legend(handles=cases, loc="outside upper right", ncols=len(cases))


def draw_localization_figure(
    sweep: LocalizationSweep, size_px: tuple[int, int]
) -> Figure:
    """Return the figure of target position error against imaging errors.

    Three panels share the axis of position error in mm: detector noise in px,
    camera tilt in mrad about ``sweep.tilt_axis`` and camera shift in mm along
    ``sweep.shift_axis``. Each error source is drawn in its colour of the
    project registry. A tilt or shift of one camera is dashed and one of both
    cameras moved the same way is solid; the noise curve is solid and belongs
    to neither case. ``size_px`` is the width and height of the image.
    """
    with project_style():
        figure = new_figure(size_px)
        panels: Sequence[Axes] = tuple(figure.subplots(1, 3, sharey=True))
        _draw_curves(panels, sweep)
        _label_panels(panels, sweep)
        _draw_keys(figure, sweep)
        settle_layout(figure)
    return figure
