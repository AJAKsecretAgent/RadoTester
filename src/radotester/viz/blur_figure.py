"""Figure: a systematic error shifts the dose, a random error of the same size blurs it.

The drawing of the comparison computed by
``radotester.montecarlo.systematic_random``, which states what the two errors
are. The top row shows one film three times on one colour scale: the plan,
the delivery with a constant registration bias and the delivery with
registration noise of the same root-mean-square length per beam. Each panel
carries the isodose line above which the dose enters the centroid that the
end-to-end test reads, a marker at that centroid and, in words, the centroid
shift, which is the offset from the planned dose, and the blur in mm; the two
error panels also carry the isodose line of the plan, dashed. The bottom
panel shows the dose of the three deliveries along the first axis of the film
through the target centre. Lengths in mm.
"""

from collections.abc import Sequence
from types import MappingProxyType
from typing import Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from radotester.dose.model import AXIS_NAMES
from radotester.errors.sources import ErrorSource
from radotester.montecarlo.systematic_random import Delivery, DeliveryComparison
from radotester.transforms import FloatArray
from radotester.viz.dose_figure import (
    BALL_NAME,
    CENTROID_MARKER_SIZE,
    FULL_DOSE_COLOUR,
    OVERLAY_LINE_WIDTH,
    FilmView,
    colour_bar_extend,
    draw_dose_panel,
    film_view,
)
from radotester.viz.figures_config import BlurFigureConfig
from radotester.viz.style import (
    ERROR_SOURCES,
    PRIMARY_INK,
    new_figure,
    project_style,
    settle_layout,
)

# The three deliveries, in the order of the panels.
PLAN = "plan"
SYSTEMATIC = "systematic"
RANDOM = "random"
CASES = (PLAN, SYSTEMATIC, RANDOM)

# Both errors are registration errors, so both profiles take the colour of
# that error source and differ in line style. The plan is the thin dashed
# line that it also is on the films, over a pale area in the colour of the
# dose, so that it reads as the shape the two deliveries are compared with.
CASE_LINESTYLES: MappingProxyType[str, Literal["--", "-", ":"]] = MappingProxyType(
    {PLAN: "--", SYSTEMATIC: "-", RANDOM: ":"}
)
PLAN_AREA_ALPHA = 0.15
REGISTRATION = ErrorSource.REGISTRATION_NOISE

# Names under which the artists added by this figure are drawn.
PLAN_ISODOSE_NAME = "plan_isodose"
PLAN_AREA_NAME = "plan_area"
READING_NAME = "reading"

# The dose axis of the colour bar and of the profiles, on two lines to fit
# the height of a film panel.
DOSE_LABEL = "dose (fraction of the\nplanned maximum)"

# Rows of the figure: the films, their key and the profiles, by height.
ROW_HEIGHTS = (1.0, 0.08, 0.8)

# Where the reading of a panel is written, as fractions of the panel from its
# lower left corner: over the pale dose far from the target.
READING_ANCHOR = (0.03, 0.03)


def _deliveries(comparison: DeliveryComparison) -> dict[str, Delivery]:
    """Return the three deliveries of ``comparison`` by case, in panel order."""
    return dict(
        zip(
            CASES,
            (comparison.plan, comparison.systematic, comparison.random),
            strict=True,
        )
    )


def _film_index(comparison: DeliveryComparison, name: str) -> int:
    """Return the place of the display film called ``name``.

    Raises
    ------
    ValueError
        If the dose model of ``comparison`` has no film of that name.
    """
    names = [film.name for film in comparison.dose.display_films]
    if name not in names:
        raise ValueError(f"film: no film is called {name!r}; the films are {names}")
    return names.index(name)


def case_views(comparison: DeliveryComparison, film_name: str) -> dict[str, FilmView]:
    """Return the film called ``film_name`` as each delivery's panel shows it.

    The doses are fractions of the reference maximum of ``comparison`` and
    the isodose level is that of its end-to-end metric. The keys are the
    three cases in the order of the panels.

    Raises
    ------
    ValueError
        If no film has that name, or an isodose region touches the edge of
        the film.
    """
    index = _film_index(comparison, film_name)
    film = comparison.dose.display_films[index]
    return {
        case: film_view(
            film,
            delivery.films[index],
            comparison.reference_max,
            comparison.dose.metric.isodose_level,
        )
        for case, delivery in _deliveries(comparison).items()
    }


def case_titles(magnitude_mm: float) -> dict[str, str]:
    """Return the title of each case for an error of ``magnitude_mm`` in mm."""
    return {
        PLAN: "Plan: no error",
        SYSTEMATIC: f"Systematic: {magnitude_mm:g} mm, every beam",
        RANDOM: f"Random: {magnitude_mm:g} mm RMS per beam",
    }


def reading_text(delivery: Delivery, levels: tuple[float, float]) -> str:
    """Return the centroid shift and the blur of a delivery in words, mm.

    ``levels`` are the upper and the lower dose level between which the blur
    was measured, as fractions of a film's maximum.
    """
    upper, lower = levels
    return (
        f"centroid shift {delivery.result.total_mm:.2f} mm\n"
        f"{upper:.0%} to {lower:.0%} width {delivery.result.penumbra_mm:.2f} mm"
    )


def _draw_plan_isodose(axes: Axes, plan: FilmView) -> None:
    """Draw the isodose line of the plan on ``axes`` as a dashed reference."""
    centres_mm = plan.film.pixel_centres_mm
    reference = axes.contour(
        centres_mm,
        centres_mm,
        plan.fraction,
        levels=[plan.isodose_level * float(np.max(plan.fraction))],
        colors=[PRIMARY_INK],
        linewidths=[OVERLAY_LINE_WIDTH],
        linestyles=["--"],
    )
    reference.set_gid(PLAN_ISODOSE_NAME)


def _draw_reading(axes: Axes, text: str) -> None:
    """Write the reading of a delivery in the lower left corner of its panel."""
    axes.text(
        *READING_ANCHOR,
        text,
        transform=axes.transAxes,
        ha="left",
        va="bottom",
        fontsize="small",
        gid=READING_NAME,
    )


def _remove_ball(axes: Axes) -> None:
    """Take the outline of the ball target off a panel of ``draw_dose_panel``."""
    for patch in list(axes.patches):
        if patch.get_gid() == BALL_NAME:
            patch.remove()


def _draw_film_row(
    panels: Sequence[Axes],
    comparison: DeliveryComparison,
    views: dict[str, FilmView],
    config: BlurFigureConfig,
) -> None:
    """Draw the film of each case on its panel, with its title and its reading.

    Each panel is drawn by ``draw_dose_panel`` and then cut to the half width
    of ``config`` in mm. The ball outline of that function is taken off,
    because here the reference is the isodose line of the plan, which the two
    error panels show dashed.
    """
    titles = case_titles(comparison.magnitude_mm)
    deliveries = _deliveries(comparison)
    dose = comparison.dose
    reach_mm = config.view_half_width_mm
    for axes, case in zip(panels, CASES, strict=True):
        draw_dose_panel(axes, views[case], dose.ball.radius_mm, config.tick_step_mm)
        _remove_ball(axes)
        if case != PLAN:
            _draw_plan_isodose(axes, views[PLAN])
        _draw_reading(axes, reading_text(deliveries[case], dose.metric.penumbra_levels))
        axes.set_title(titles[case])
        axes.set(xlim=(-reach_mm, reach_mm), ylim=(-reach_mm, reach_mm))


def profile_through_centre(view: FilmView) -> tuple[FloatArray, FloatArray]:
    """Return the dose of a film along its first axis through the target centre.

    Returns
    -------
    The film coordinate u of the pixel centres in mm and the dose there as a
    fraction of the reference maximum of ``view``, shape (cols,) each, on the
    row of pixels whose centres have v = 0.
    """
    centres_mm = view.film.pixel_centres_mm
    return centres_mm, view.fraction[centres_mm.size // 2]


def _case_line(case: str, profile: tuple[FloatArray, FloatArray], label: str) -> Line2D:
    """Return the line of one case's dose ``profile``, named ``label`` in the key.

    The plan is the thin dashed line that it is on the films; the two errors
    take the colour of the registration error source and their own line style.
    """
    is_plan = case == PLAN
    return Line2D(
        *profile,
        color=PRIMARY_INK if is_plan else ERROR_SOURCES[REGISTRATION].colour,
        linestyle=CASE_LINESTYLES[case],
        linewidth=OVERLAY_LINE_WIDTH if is_plan else None,
        label=label,
        gid=case,
    )


def _draw_profiles(
    axes: Axes, views: dict[str, FilmView], titles: dict[str, str]
) -> None:
    """Draw the dose profile of each case along the first film axis, mm.

    The plan also fills a pale area under its line. The key names each line
    by the title of its case.
    """
    for case, view in views.items():
        axes.add_line(_case_line(case, profile_through_centre(view), titles[case]))
    axes.fill_between(
        *profile_through_centre(views[PLAN]),
        color=FULL_DOSE_COLOUR,
        alpha=PLAN_AREA_ALPHA,
        linewidth=0.0,
        gid=PLAN_AREA_NAME,
    )
    film = views[PLAN].film
    u_name = AXIS_NAMES[int(np.argmax(np.abs(film.u_axis)))]
    v_name = AXIS_NAMES[int(np.argmax(np.abs(film.v_axis)))]
    axes.set_title(f"Dose along target {u_name}, at target {v_name} = 0")
    axes.set_xlabel(f"target {u_name} (mm)")
    axes.set_ylabel(DOSE_LABEL)
    axes.set_ylim(bottom=0.0)
    axes.legend(loc="lower center")


def _overlay_handle(linestyle: Literal["-", "--"], label: str) -> Line2D:
    """Return the key entry of a line drawn over the dose in ``linestyle``."""
    return Line2D(
        [],
        [],
        color=PRIMARY_INK,
        linewidth=OVERLAY_LINE_WIDTH,
        linestyle=linestyle,
        label=label,
    )


def _film_handles(isodose_level: float) -> list[Line2D]:
    """Return the key of the film panels: the two isodose lines and the centroid."""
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
        _overlay_handle("-", f"{level} of the film's maximum dose"),
        _overlay_handle("--", "the same line of the plan"),
        centroid,
    ]


def _draw_film_key(axes: Axes, isodose_level: float) -> None:
    """Fill ``axes`` with the key of the film panels, in one row, and nothing else."""
    handles = _film_handles(isodose_level)
    axes.set_axis_off()
    axes.legend(handles=handles, loc="center", ncols=len(handles))


def _fit_colour_bar(bar: Axes, panel: Axes) -> None:
    """Give the colour bar the height of ``panel``, once the layout is settled.

    A layout engine sizes the bar to every row of the figure, which is taller
    than the square film panels it belongs to.
    """
    own, frame = bar.get_position(), panel.get_position()
    bar.set_position((own.x0, frame.y0, own.width, frame.height))


def draw_blur_figure(
    comparison: DeliveryComparison, config: BlurFigureConfig
) -> Figure:
    """Return the figure of the plan against a systematic and a random error.

    The top row shows the film named by ``config`` for the plan, the
    systematic and the random delivery of ``comparison``, side by side on one
    colour scale as fractions of the planned maximum, whose colour bar ends
    pointed when a delivered dose exceeds that maximum, each with its isodose
    line, its centroid and its centroid shift and blur in mm; the two error
    panels also show the isodose line of the plan, dashed. The bottom panel
    shows the dose of the three deliveries along the first axis of that film
    through the target centre. ``config`` gives the size of the image in px
    and, in mm, the reach of the panels and the tick distance.

    Raises
    ------
    ValueError
        If the dose model of ``comparison`` has no film of the configured
        name, or an isodose region touches the edge of that film.
    """
    views = case_views(comparison, config.film)
    with project_style():
        figure = new_figure(config.size_px)
        grid = figure.add_gridspec(
            len(ROW_HEIGHTS), len(CASES), height_ratios=ROW_HEIGHTS
        )
        panels = [figure.add_subplot(grid[0, column]) for column in range(len(CASES))]
        key_axes = figure.add_subplot(grid[1, :])
        profile_axes = figure.add_subplot(grid[2, :])
        _draw_film_row(panels, comparison, views, config)
        bar = figure.colorbar(
            panels[0].images[0],
            ax=panels,
            label=DOSE_LABEL,
            extend=colour_bar_extend(views.values()),
        )
        _draw_film_key(key_axes, comparison.dose.metric.isodose_level)
        _draw_profiles(profile_axes, views, case_titles(comparison.magnitude_mm))
        profile_axes.set_xlim(-config.view_half_width_mm, config.view_half_width_mm)
        settle_layout(figure)
        _fit_colour_bar(bar.ax, panels[0])
    return figure
