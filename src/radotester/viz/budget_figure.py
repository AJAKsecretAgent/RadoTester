"""Figures of the error budget: who causes the end-to-end error, and how large it is.

Drawing only: the numbers come from ``radotester.montecarlo.sensitivity`` and
``radotester.montecarlo.e2e``. Lengths in mm.

The error budget figure has two panels of horizontal bars, one for the total
end-to-end offset and one for the blur of the films. Each error source has
two bars in its colour of the project registry: its first-order Sobol index,
solid, and its total-order index, pale and hatched, each with its confidence
interval. One line below the panels compares the root sum of squares of the
sources taken one at a time with the root mean square of all together.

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
from radotester.montecarlo.sensitivity import (
    BudgetStudy,
    SobolIndices,
    SourceSensitivity,
)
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

# Height of one bar, where the bars of two neighbouring sources are one unit
# apart, and the width in points of the line that edges a bar and of the
# confidence interval drawn over it.
BAR_HEIGHT = 0.36
THIN_LINE_WIDTH = 0.8
ERROR_BAR_CAP_SIZE = 2.0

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
    axes.set_yticks(rows, [ERROR_SOURCES[source].label for source in sources])
    axes.grid(visible=False, axis="y")
    axes.axvline(0.0, color=SECONDARY_INK, linewidth=THIN_LINE_WIDTH)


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


def comparison_statement(comparison: RssComparison) -> str:
    """Return the root-sum-square comparison in two lines, its values in mm."""
    return (
        f"Root-mean-square end-to-end offset of {comparison.sample_count} "
        f"simulated deliveries: {comparison.full_rms_mm:.3f} mm with all sources "
        f"together,\n{comparison.rss_mm:.3f} mm as the root sum of squares of the "
        "sources taken one at a time"
    )


def _label_budget_panels(
    panels: tuple[Axes, Axes], sensitivity: SourceSensitivity
) -> None:
    """Give the two panels their titles and their axis label."""
    offset_axes, penumbra_axes = panels
    offset_axes.set_title("End-to-end offset (mm)")
    penumbra_axes.set_title("Blur of the films (mm)")
    level = sensitivity.confidence_level * PERCENT
    for axes in panels:
        axes.set_xlabel(f"Sobol index: share of the variance ({level:.0f} % interval)")


def draw_budget_figure(study: BudgetStudy, size_px: tuple[int, int]) -> Figure:
    """Return the figure of the Sobol indices of each error source.

    Two panels share the axis of the error sources: the indices of the total
    end-to-end offset in mm, left, and of the blur of the films in mm, right.
    Each source is drawn in its colour of the project registry, its
    first-order index solid and its total-order index pale and hatched, with
    the confidence intervals of ``study`` as error bars. The line below the
    panels states the root-sum-square comparison in mm. ``size_px`` is the
    width and height of the image.
    """
    sensitivity = study.sensitivity
    with project_style():
        figure = new_figure(size_px)
        offset_axes, penumbra_axes = figure.subplots(1, 2, sharey=True)
        _draw_index_bars(offset_axes, sensitivity.sources, sensitivity.offset)
        _draw_index_bars(penumbra_axes, sensitivity.sources, sensitivity.penumbra)
        offset_axes.invert_yaxis()
        _label_budget_panels((offset_axes, penumbra_axes), sensitivity)
        handles = _order_handles()
        figure.legend(handles=handles, loc="outside upper right", ncols=len(handles))
        figure.supxlabel(
            comparison_statement(study.comparison),
            fontsize="medium",
            color=PRIMARY_INK,
        )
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
