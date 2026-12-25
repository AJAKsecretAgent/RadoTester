"""Figures of the error budget: who causes the end-to-end error, and how large it is.

Drawing only: the numbers come from ``radotester.montecarlo.sensitivity`` and
``radotester.montecarlo.e2e``. Lengths in mm.

The error budget figure has three panels of horizontal bars, one row per
error source, each source in its colour of the project registry. The first
panel shows the root-mean-square end-to-end offset in mm that each source
causes when it acts alone, with two vertical lines: the root sum of squares of
those bars and the root-mean-square offset with all sources together. The
other two show Sobol indices, of the total end-to-end offset and of the blur
of the films: the first-order index of each source, solid, and its total-order
index, pale and hatched, each with its confidence interval.

The histogram shows the total end-to-end offset of the simulated deliveries
with three vertical lines: their mean, their 95th percentile and the
end-to-end tolerance.
"""

from types import MappingProxyType

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from radotester.errors.sources import ErrorSource
from radotester.montecarlo.e2e import UPPER_PERCENTILE, E2ESummary, RssComparison
from radotester.montecarlo.sensitivity import BudgetStudy, SobolIndices
from radotester.transforms import FloatArray
from radotester.viz.figures_config import E2EHistogramFigureConfig
from radotester.viz.style import (
    ERROR_SOURCES,
    PRIMARY_INK,
    SECONDARY_INK,
    SURFACE,
    new_figure,
    project_style,
    settle_layout,
)

# The bar of a source acting alone, and the names under which the two vertical
# lines of that panel are drawn, with the line style of each.
ALONE = "alone"
ALL_SOURCES_NAME = "all_sources"
RSS_NAME = "root_sum_of_squares"
REFERENCE_LINESTYLES = MappingProxyType({ALL_SOURCES_NAME: "-", RSS_NAME: "--"})

# The two indices of a source: the words for each in the key, and how its bar
# is told from the other without a second colour.
FIRST_ORDER = "first"
TOTAL_ORDER = "total"
ORDER_LABELS = MappingProxyType(
    {
        FIRST_ORDER: "first order: the source on its own",
        TOTAL_ORDER: "total order: with its interactions",
    }
)
TOTAL_ORDER_OPACITY = 0.4
TOTAL_ORDER_HATCH = "////"

# Height of one bar of an index, where the bars of two neighbouring sources are
# one unit apart, and the width in points of the line that edges a bar and of
# the confidence interval drawn over it. The bar of a source acting alone is
# as high as its two bars of an index together.
BAR_HEIGHT = 0.36
ALONE_BAR_HEIGHT = 2.0 * BAR_HEIGHT
THIN_LINE_WIDTH = 0.8
ERROR_BAR_CAP_SIZE = 2.0

# The value written at the end of the bar of a source acting alone: its
# distance from the bar and the margin of its background, both in points, and
# the room kept for it right of the farther vertical line, as a fraction of
# the reach of that line. The background is of the colour of the surface, so
# that a value written over a vertical line stays readable.
VALUE_LABEL_GAP = 3.0
VALUE_LABEL_PAD = 1.0
VALUE_LABEL_ROOM = 0.25

# Colour of the histogram bars: a grey that is the colour of no error source.
HISTOGRAM_COLOUR = "#9a9a9a"

# Names under which the vertical lines of the histogram are drawn, with the
# line style of each.
MEAN_NAME = "mean"
PERCENTILE_NAME = "upper_percentile"
TOLERANCE_NAME = "tolerance"
MARKER_LINESTYLES = MappingProxyType(
    {MEAN_NAME: "--", PERCENTILE_NAME: ":", TOLERANCE_NAME: "-"}
)

PERCENT = 100.0


def bar_name(source: ErrorSource, order: str) -> str:
    """Return the name under which one bar of one error source is drawn."""
    return f"{source.value}:{order}"


def _name_rows(axes: Axes, sources: tuple[ErrorSource, ...]) -> None:
    """Name the row of every source on ``axes`` and mark where the bars start."""
    rows = np.arange(len(sources), dtype=np.float64)
    axes.set_yticks(rows, [ERROR_SOURCES[source].label for source in sources])
    axes.grid(visible=False, axis="y")
    axes.axvline(0.0, color=SECONDARY_INK, linewidth=THIN_LINE_WIDTH)


def _reference_labels(comparison: RssComparison) -> dict[str, str]:
    """Return the words of the key for each vertical line, its value in mm."""
    return {
        ALL_SOURCES_NAME: f"all sources together: {comparison.full_rms_mm:.3f} mm",
        RSS_NAME: (
            f"root sum of squares of the sources alone: {comparison.rss_mm:.3f} mm"
        ),
    }


def _draw_alone_bars(
    axes: Axes, sources: tuple[ErrorSource, ...], comparison: RssComparison
) -> list[Line2D]:
    """Draw the offset each source causes alone on ``axes``; return the two lines.

    One bar per source, one row per source in the order of ``sources``, each
    as long as the root-mean-square end-to-end offset in mm with that source
    alone active and with that value written at its end. The two vertical
    lines are the root-mean-square offset with all sources together and the
    root sum of squares of the bars, each labelled with its value in mm.
    """
    alone_mm = dict(zip(comparison.sources, comparison.source_rms_mm, strict=True))
    bars = axes.barh(
        np.arange(len(sources), dtype=np.float64),
        [alone_mm[source] for source in sources],
        height=ALONE_BAR_HEIGHT,
        color=[ERROR_SOURCES[source].colour for source in sources],
        edgecolor=SURFACE,
        linewidth=THIN_LINE_WIDTH,
    )
    for source, bar in zip(sources, bars.patches, strict=True):
        bar.set_gid(bar_name(source, ALONE))
    positions_mm = {
        ALL_SOURCES_NAME: comparison.full_rms_mm,
        RSS_NAME: comparison.rss_mm,
    }
    labels = _reference_labels(comparison)
    lines = [
        axes.axvline(
            position_mm,
            color=PRIMARY_INK,
            linewidth=THIN_LINE_WIDTH,
            linestyle=REFERENCE_LINESTYLES[name],
            label=labels[name],
            gid=name,
        )
        for name, position_mm in positions_mm.items()
    ]
    axes.bar_label(
        bars,
        fmt="{:.3f}",
        padding=VALUE_LABEL_GAP,
        fontsize="small",
        color=PRIMARY_INK,
        bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": VALUE_LABEL_PAD},
    )
    axes.set_xlim(0.0, (1.0 + VALUE_LABEL_ROOM) * max(positions_mm.values()))
    _name_rows(axes, sources)
    return lines


def _draw_index_bars(
    axes: Axes, sources: tuple[ErrorSource, ...], indices: SobolIndices
) -> None:
    """Draw the two bars of every source on ``axes``, one row per source.

    On an axis that runs downward the first source is on top and the
    first-order index lies above the total-order index of the same source;
    each carries its confidence interval as an error bar.
    """
    rows = np.arange(len(sources), dtype=np.float64)
    drawn = {
        FIRST_ORDER: (indices.first_order, indices.first_order_conf, -0.5),
        TOTAL_ORDER: (indices.total_order, indices.total_order_conf, 0.5),
    }
    for order, (values, half_widths, side) in drawn.items():
        bars = axes.barh(
            rows + side * BAR_HEIGHT,
            values,
            height=BAR_HEIGHT,
            xerr=half_widths,
            color=[ERROR_SOURCES[source].colour for source in sources],
            alpha=TOTAL_ORDER_OPACITY if order == TOTAL_ORDER else None,
            hatch=TOTAL_ORDER_HATCH if order == TOTAL_ORDER else None,
            edgecolor=SURFACE,
            linewidth=THIN_LINE_WIDTH,
            error_kw={
                "ecolor": PRIMARY_INK,
                "elinewidth": THIN_LINE_WIDTH,
                "capsize": ERROR_BAR_CAP_SIZE,
                "capthick": THIN_LINE_WIDTH,
            },
        )
        for source, bar in zip(sources, bars.patches, strict=True):
            bar.set_gid(bar_name(source, order))
    _name_rows(axes, sources)


def _order_handles() -> list[Patch]:
    """Return the entries of the key of the two indices, in a neutral ink."""
    return [
        Patch(
            facecolor=SECONDARY_INK,
            edgecolor=SURFACE,
            alpha=TOTAL_ORDER_OPACITY if order == TOTAL_ORDER else None,
            hatch=TOTAL_ORDER_HATCH if order == TOTAL_ORDER else None,
            label=label,
        )
        for order, label in ORDER_LABELS.items()
    ]


def _label_budget_panels(panels: tuple[Axes, Axes, Axes], study: BudgetStudy) -> None:
    """Give the three panels their titles and their axis labels."""
    alone_axes, offset_axes, penumbra_axes = panels
    alone_axes.set_title("Each source alone")
    alone_axes.set_xlabel(
        "root-mean-square end-to-end offset\n"
        f"of {study.comparison.sample_count} simulated deliveries (mm)"
    )
    offset_axes.set_title("Offset sensitivity")
    penumbra_axes.set_title("Blur sensitivity")
    level = study.sensitivity.confidence_level * PERCENT
    for axes in (offset_axes, penumbra_axes):
        axes.set_xlabel(f"Sobol index: share of the variance\n({level:.0f} % interval)")


def draw_budget_figure(study: BudgetStudy, size_px: tuple[int, int]) -> Figure:
    """Return the figure of the error budget: each source alone and its Sobol indices.

    Three panels share the axis of the error sources, each source in its
    colour of the project registry. Left, the root-mean-square end-to-end
    offset in mm with each source alone active, its value at the end of its
    bar, and two vertical lines named in the key below the panels: that
    offset with all sources together and the root sum of squares of the bars.
    Then the Sobol indices of the total end-to-end offset in mm and of the
    blur of the films in mm, the first-order index solid and the total-order
    index pale and hatched, with the confidence intervals of ``study`` as
    error bars. ``size_px`` is the width and height of the image.
    """
    sensitivity = study.sensitivity
    with project_style():
        figure = new_figure(size_px)
        alone_axes, offset_axes, penumbra_axes = figure.subplots(1, 3, sharey=True)
        references = _draw_alone_bars(alone_axes, sensitivity.sources, study.comparison)
        _draw_index_bars(offset_axes, sensitivity.sources, sensitivity.offset)
        _draw_index_bars(penumbra_axes, sensitivity.sources, sensitivity.penumbra)
        alone_axes.invert_yaxis()
        _label_budget_panels((alone_axes, offset_axes, penumbra_axes), study)
        handles = _order_handles()
        figure.legend(handles=handles, loc="outside upper right", ncols=len(handles))
        figure.legend(handles=references, loc="outside lower left")
        settle_layout(figure)
    return figure


def _marker_labels(summary: E2ESummary) -> dict[str, str]:
    """Return the words of the key for each vertical line of the histogram."""
    above = summary.fraction_above * PERCENT
    return {
        MEAN_NAME: f"mean {summary.mean_mm:.2f} mm",
        PERCENTILE_NAME: (
            f"{UPPER_PERCENTILE:.0f}th percentile {summary.upper_percentile_mm:.2f} mm"
        ),
        TOLERANCE_NAME: (
            f"tolerance {summary.tolerance_mm:.2f} mm: "
            f"{above:.1f} % of deliveries above it"
        ),
    }


def _draw_markers(axes: Axes, summary: E2ESummary) -> list[Line2D]:
    """Draw the mean, the upper percentile and the tolerance; return the lines."""
    positions_mm = {
        MEAN_NAME: summary.mean_mm,
        PERCENTILE_NAME: summary.upper_percentile_mm,
        TOLERANCE_NAME: summary.tolerance_mm,
    }
    labels = _marker_labels(summary)
    return [
        axes.axvline(
            position_mm,
            color=PRIMARY_INK,
            linestyle=MARKER_LINESTYLES[name],
            label=labels[name],
            gid=name,
        )
        for name, position_mm in positions_mm.items()
    ]


def draw_histogram_figure(
    total_mm: FloatArray, summary: E2ESummary, config: E2EHistogramFigureConfig
) -> Figure:
    """Return the histogram of the total end-to-end offset of a run.

    Parameters
    ----------
    total_mm
        Total offset of each simulated delivery, shape (n,), mm.
    summary
        Summary of ``total_mm`` against the end-to-end tolerance: the mean,
        the 95th percentile and the tolerance are drawn as vertical lines and
        named, with the fraction above the tolerance, in the key.
    config
        Width of a bin in mm and the width and height of the image.
    """
    reach_mm = max(float(np.max(total_mm)), summary.tolerance_mm)
    bin_count = int(np.ceil(reach_mm / config.bin_width_mm)) + 1
    edges_mm = np.arange(bin_count + 1) * config.bin_width_mm
    with project_style():
        figure = new_figure(config.size_px)
        axes = figure.subplots()
        axes.hist(
            total_mm,
            bins=edges_mm.tolist(),
            color=HISTOGRAM_COLOUR,
            edgecolor=SURFACE,
        )
        markers = _draw_markers(axes, summary)
        axes.set_title(
            "Simulated end-to-end test at the nominal error budget: "
            f"{summary.sample_count} deliveries"
        )
        axes.set_xlabel("total end-to-end offset (mm)")
        axes.set_ylabel("simulated deliveries")
        axes.set_xlim(left=0.0)
        figure.legend(handles=markers, loc="outside lower center", ncols=len(markers))
        settle_layout(figure)
    return figure
