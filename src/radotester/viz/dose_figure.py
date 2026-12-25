"""Figure: the dose on the virtual films, one panel per film on one colour scale.

Each panel shows one film in its own (u, v) coordinates in mm, which lie
along two axes of the ``target`` frame. The dose is drawn as a fraction of a
reference maximum common to all panels. Over it lie the isodose line above
which the dose enters the centroid that the end-to-end test reads, a marker
at that centroid and the outline of the ball target.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from radotester.dose.film import isodose_centroid_mm
from radotester.dose.model import AXIS_NAMES, FilmPlane
from radotester.transforms import FloatArray, freeze_fields
from radotester.viz.figures_config import DoseFigureConfig
from radotester.viz.style import (
    PRIMARY_INK,
    SURFACE,
    new_figure,
    project_style,
    settle_layout,
)

# Dose is a magnitude: one hue, from the surface colour at no dose to this
# blue at the reference maximum. The blue is pale enough for the dark lines
# drawn over it to stay readable.
FULL_DOSE_COLOUR = "#0072b2"

# The lines drawn over the dose are thinner than data lines, in points,
# because the isodose line and the ball outline run close to each other.
OVERLAY_LINE_WIDTH = 0.9
CENTROID_MARKER_SIZE = 7.0

# Names under which the artists of a panel are drawn.
DOSE_NAME = "dose"
ISODOSE_NAME = "isodose"
BALL_NAME = "target_ball"
CENTROID_NAME = "centroid"

COLOUR_BAR_LABEL = "dose (fraction of the planned maximum)"

# The colour scale runs from no dose to the reference maximum.
SCALE_LIMITS = (0.0, 1.0)


@dataclass(frozen=True, eq=False)
class FilmView:
    """One film as a panel shows it.

    Attributes
    ----------
    film
        The film plane.
    fraction
        Dose on the film as a fraction of the reference maximum, shape
        (rows, cols), rows along the film's v axis and columns along u.
    isodose_level
        Level of the isodose line, as a fraction of this film's own maximum.
    centroid_mm
        Film coordinates (u, v) in mm of the centroid of the dose in excess
        of the isodose level, shape (2,).
    """

    film: FilmPlane
    fraction: FloatArray
    isodose_level: float
    centroid_mm: FloatArray

    def __post_init__(self) -> None:
        """Freeze the arrays and check them against the film."""
        count = self.film.pixel_centres_mm.size
        freeze_fields(self, {"fraction": (count, count), "centroid_mm": (2,)})


def film_view(
    film: FilmPlane, dose: FloatArray, reference_max: float, isodose_level: float
) -> FilmView:
    """Return a film dose as a panel shows it.

    ``dose``, shape (rows, cols), is divided by ``reference_max``, a dose in
    the same unit. The centroid is that of the dose above ``isodose_level``
    times the maximum of ``dose``, in mm, as the end-to-end test reads it.

    Raises
    ------
    ValueError
        If the dose does not match the film or its isodose region touches the
        edge of the film.
    """
    centroid_mm = isodose_centroid_mm(film, dose, isodose_level)
    return FilmView(film, dose / reference_max, isodose_level, centroid_mm)


def _axis_name(axis: FloatArray) -> str:
    """Return the name of the target axis that a film axis, shape (3,), lies along."""
    return AXIS_NAMES[int(np.argmax(np.abs(axis)))]


def _dose_colours() -> LinearSegmentedColormap:
    """Return the colour scale of the dose, from none to the reference maximum."""
    return LinearSegmentedColormap.from_list(DOSE_NAME, [SURFACE, FULL_DOSE_COLOUR])


def colour_bar_extend(views: Iterable[FilmView]) -> Literal["neither", "max"]:
    """Return how the colour bar of ``views`` ends: pointed if a dose is off the scale.

    A delivered dose can exceed the reference maximum, the top of the colour
    scale, and is then drawn in the colour of that maximum. The colour bar
    says so with a pointed upper end, ``"max"``, when the largest fraction of
    a view lies above one by more than one step of the colour scale, the
    smallest excess that could be shown; otherwise it ends square,
    ``"neither"``.
    """
    bottom, top = SCALE_LIMITS
    colour_step = (top - bottom) / _dose_colours().N
    peak = max(float(np.max(view.fraction)) for view in views)
    return "max" if peak - top > colour_step else "neither"


def _draw_overlays(axes: Axes, view: FilmView, ball_radius_mm: float) -> None:
    """Draw the isodose line, the ball outline (mm) and the centroid of a film."""
    centres_mm = view.film.pixel_centres_mm
    isodose = axes.contour(
        centres_mm,
        centres_mm,
        view.fraction,
        levels=[view.isodose_level * float(np.max(view.fraction))],
        colors=[PRIMARY_INK],
        linewidths=[OVERLAY_LINE_WIDTH],
    )
    isodose.set_gid(ISODOSE_NAME)
    axes.add_patch(
        Circle(
            (0.0, 0.0),
            ball_radius_mm,
            fill=False,
            edgecolor=PRIMARY_INK,
            linestyle="--",
            linewidth=OVERLAY_LINE_WIDTH,
            gid=BALL_NAME,
        )
    )
    axes.plot(
        *view.centroid_mm,
        marker="+",
        markersize=CENTROID_MARKER_SIZE,
        markeredgewidth=OVERLAY_LINE_WIDTH,
        linestyle="none",
        color=PRIMARY_INK,
        gid=CENTROID_NAME,
    )


def draw_dose_panel(
    axes: Axes, view: FilmView, ball_radius_mm: float, tick_step_mm: float
) -> AxesImage:
    """Draw one film on ``axes`` and return its dose image.

    The dose is drawn as a fraction between 0 and 1 of the reference maximum
    of ``view``, so panels drawn by this function share one colour scale. A
    fraction above 1 takes the colour of 1; ``colour_bar_extend`` tells the
    colour bar to show that. The axes are the film's u and v in mm, each
    labelled with the target axis it lies along and ticked every
    ``tick_step_mm``. Over the dose lie the isodose line of the view, its
    centroid and the outline of a ball of ``ball_radius_mm`` about the target
    centre. Call it inside ``project_style``.
    """
    film = view.film
    edge_mm = film.half_width_mm + film.pixel_mm / 2.0
    image = axes.imshow(
        view.fraction,
        origin="lower",
        extent=(-edge_mm, edge_mm, -edge_mm, edge_mm),
        cmap=_dose_colours(),
        vmin=SCALE_LIMITS[0],
        vmax=SCALE_LIMITS[1],
        interpolation="nearest",
        gid=DOSE_NAME,
    )
    _draw_overlays(axes, view, ball_radius_mm)
    u_name, v_name = _axis_name(film.u_axis), _axis_name(film.v_axis)
    axes.set_title(f"{film.name.capitalize()} film: target {u_name}-{v_name} plane")
    axes.set_xlabel(f"target {u_name} (mm)")
    axes.set_ylabel(f"target {v_name} (mm)")
    ticks_mm = np.arange(-film.half_width_mm, edge_mm, tick_step_mm)
    axes.set_xticks(ticks_mm)
    axes.set_yticks(ticks_mm)
    axes.grid(visible=False)
    return image


def _line_handle(linestyle: Literal["-", "--"], label: str) -> Line2D:
    """Return the key entry of a line drawn over the dose in ``linestyle``."""
    return Line2D(
        [],
        [],
        color=PRIMARY_INK,
        linewidth=OVERLAY_LINE_WIDTH,
        linestyle=linestyle,
        label=label,
    )


def _overlay_handles(isodose_level: float, ball_radius_mm: float) -> list[Line2D]:
    """Return the entries of the key: isodose line, ball outline and centroid."""
    level = f"{isodose_level:.0%}"
    centroid = Line2D(
        [],
        [],
        color=PRIMARY_INK,
        marker="+",
        markersize=CENTROID_MARKER_SIZE,
        markeredgewidth=OVERLAY_LINE_WIDTH,
        linestyle="none",
        label=f"centroid of the dose in excess of {level}",
    )
    return [
        _line_handle("-", f"{level} of the film's maximum dose"),
        _line_handle("--", f"target ball, radius {ball_radius_mm:g} mm"),
        centroid,
    ]


def _fit_colour_bar(bar: Axes, panel: Axes) -> None:
    """Give the colour bar the height of ``panel``, once the layout is settled.

    A layout engine sizes the bar to the whole row of panels, titles and
    axis labels included, which is taller than the square panels themselves.
    """
    own, frame = bar.get_position(), panel.get_position()
    bar.set_position((own.x0, frame.y0, own.width, frame.height))


def draw_dose_figure(
    views: Sequence[FilmView], ball_radius_mm: float, config: DoseFigureConfig
) -> Figure:
    """Return the figure of the dose on several films, one panel per view.

    The panels stand side by side and share one colour scale, shown by a
    colour bar of their height as a fraction of the planned maximum; its
    upper end is pointed when a view holds a dose above that maximum. Each
    panel is drawn by ``draw_dose_panel`` with the ball target of
    ``ball_radius_mm`` in mm; one key below the panels names the lines.
    ``config`` gives the size of the image in px and the tick distance in mm.
    The views must share one isodose level, which the key states.
    """
    with project_style():
        figure = new_figure(config.size_px)
        panels: Sequence[Axes] = tuple(figure.subplots(1, len(views), squeeze=False)[0])
        images = [
            draw_dose_panel(axes, view, ball_radius_mm, config.tick_step_mm)
            for axes, view in zip(panels, views, strict=True)
        ]
        bar = figure.colorbar(
            images[0],
            ax=list(panels),
            label=COLOUR_BAR_LABEL,
            extend=colour_bar_extend(views),
        )
        handles = _overlay_handles(views[0].isodose_level, ball_radius_mm)
        figure.legend(handles=handles, loc="outside lower center", ncols=len(handles))
        settle_layout(figure)
        _fit_colour_bar(bar.ax, panels[0])
    return figure
