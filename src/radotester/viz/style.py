"""Shared look of every 2D figure: the Matplotlib style and one colour per error source.

Nothing here changes a computed result. Figures are built with the
object-oriented Matplotlib interface on an Agg canvas, so no figure is kept in
a global registry, and the style is applied only inside ``project_style``.
Sizes are in pixels of the saved image; Matplotlib's own settings below are in
its units (points for fonts and line widths, dots per inch for resolution).
"""

from contextlib import AbstractContextManager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any

import matplotlib.style
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

# Resolution of every saved figure. A figure 1800 px wide is 9 inches wide at
# this resolution and is shown at half size, about 900 px, on the project page,
# so the text sizes below are read at about half their pixel size.
DPI = 200

# Ink and chrome: near-black for titles, mid grey for axis text, pale greys
# for the axis lines and the grid so that the data carries the colour.
PRIMARY_INK = "#191919"
SECONDARY_INK = "#666666"
AXIS_INK = "#c2c2c2"
GRID_INK = "#e7e7e7"
SURFACE = "#ffffff"

# The typeface ships with Matplotlib, so the text does not depend on the fonts
# installed on the machine.
STYLE_RC: MappingProxyType[str, Any] = MappingProxyType(
    {
        "figure.dpi": DPI,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "text.color": PRIMARY_INK,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 8.0,
        "axes.titlecolor": PRIMARY_INK,
        "axes.labelsize": 9.0,
        "axes.labelcolor": SECONDARY_INK,
        "axes.labelpad": 6.0,
        "axes.edgecolor": AXIS_INK,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID_INK,
        "grid.linewidth": 0.6,
        "grid.linestyle": "-",
        "xtick.color": AXIS_INK,
        "ytick.color": AXIS_INK,
        "xtick.labelcolor": SECONDARY_INK,
        "ytick.labelcolor": SECONDARY_INK,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "lines.linewidth": 1.8,
        "lines.markersize": 4.5,
        "lines.solid_capstyle": "round",
        "lines.dash_capstyle": "round",
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "legend.labelcolor": SECONDARY_INK,
        "legend.handlelength": 2.6,
    }
)


class ErrorSource(StrEnum):
    """The error sources of the targeting chain that a figure can show.

    Every quantity of the kinematic and of the imaging error model belongs to
    exactly one source. The link lengths, twists and offsets are one source,
    the geometry of the links. The tool offset and the tool tilt are one
    source, the pose of the real radiation source in the tool frame. The two
    registration noises, on position and on orientation, and the constant
    registration bias are one source.
    """

    ENCODER_OFFSET = "encoder_offset"
    LINK_GEOMETRY = "link_geometry"
    TOOL_POSE = "tool_pose"
    CAMERA_TILT = "camera_tilt"
    CAMERA_SHIFT = "camera_shift"
    DETECTOR_NOISE = "detector_noise"
    REGISTRATION_NOISE = "registration_noise"


@dataclass(frozen=True, eq=False)
class SourceStyle:
    """How one error source is shown: its plain-language name and its colour.

    ``colour`` is a ``#rrggbb`` string.
    """

    label: str
    colour: str


# One colour per error source, the same in every figure. The colours are the
# Okabe-Ito colour-blind-safe categorical palette, less its yellow, which is
# too pale to read as a line on white: orange, reddish purple and sky blue for
# the arm; vermillion, blue, bluish green and black for imaging.
ERROR_SOURCES: MappingProxyType[ErrorSource, SourceStyle] = MappingProxyType(
    {
        ErrorSource.ENCODER_OFFSET: SourceStyle("joint encoder offset", "#e69f00"),
        ErrorSource.LINK_GEOMETRY: SourceStyle("link geometry", "#cc79a7"),
        ErrorSource.TOOL_POSE: SourceStyle("tool offset and tilt", "#56b4e9"),
        ErrorSource.CAMERA_TILT: SourceStyle("camera tilt", "#d55e00"),
        ErrorSource.CAMERA_SHIFT: SourceStyle("camera shift", "#0072b2"),
        ErrorSource.DETECTOR_NOISE: SourceStyle("detector noise", "#009e73"),
        ErrorSource.REGISTRATION_NOISE: SourceStyle(
            "registration noise and bias", "#000000"
        ),
    }
)


def project_style() -> AbstractContextManager[None]:
    """Return a context inside which Matplotlib draws in the project style.

    Inside it every setting is Matplotlib's default except those of
    ``STYLE_RC``, whatever the user's own configuration says; the settings in
    force before are restored when the context is left.
    """
    return matplotlib.style.context(["default", dict(STYLE_RC)])


def new_figure(size_px: tuple[int, int]) -> Figure:
    """Return an empty figure of ``size_px`` (width, height) on an Agg canvas.

    The figure belongs to no global registry. Create it, and everything drawn
    on it, inside ``project_style``, and finish there with ``settle_layout``.
    """
    width_px, height_px = size_px
    figure = Figure(
        figsize=(width_px / DPI, height_px / DPI), dpi=DPI, layout="constrained"
    )
    FigureCanvasAgg(figure)
    return figure


def settle_layout(figure: Figure) -> None:
    """Lay ``figure`` out once and keep that layout in every later drawing.

    Call it inside ``project_style`` once everything is on the figure. A
    layout solved again at each drawing differs from the first in its last
    digits, enough to change a few pixels of the saved image.
    """
    figure.draw_without_rendering()
    figure.set_layout_engine("none")


def save_png(figure: Figure, path: Path) -> Path:
    """Write ``figure`` to ``path`` as a PNG and return ``path``.

    The file depends only on the figure: it is written at the figure's own
    size and resolution, whatever the user's Matplotlib configuration says,
    and holds no timestamp and no software version.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with project_style():
        figure.savefig(path, format="png", metadata={"Software": None})
    return path
