"""Figures of the fault classifier: what it confuses, and what it needs to see.

Drawing only: the numbers come from ``radotester.diagnose.study``. Every
number shown was measured on simulated test surveys.

The confusion figure is the confusion matrix of the test set, each row
divided by its sum: the true class down the side, the class the network
named along the bottom, the share in per cent written in every cell that
holds at least the configured share. The classes of a group, which are those
that the network mistakes for each other, are drawn next to each other and
outlined; an outline does not say that a survey could not separate them. A
strip beside the names gives the error source of each class in its colour of
the project registry, keyed above the matrix.

The nodes figure has two panels that share the axis of accuracy. The first
shows the accuracy against the number of nodes measured, one line per way of
choosing the nodes, with the chance level. The second shows the accuracy of
the fault classes against the size of the fault, on the exact class and on
the group. Bands are 95 % Wilson score intervals.
"""

from collections.abc import Sequence
from itertools import pairwise
from types import MappingProxyType

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle

from radotester.diagnose.evaluate import Proportion, row_rates
from radotester.diagnose.study import DiagnosisStudy
from radotester.viz.figures_config import DiagnosisFigureConfig
from radotester.viz.style import (
    AXIS_INK,
    ERROR_SOURCES,
    PRIMARY_INK,
    SECONDARY_INK,
    SURFACE,
    new_figure,
    project_style,
    settle_layout,
)

PERCENT = 100.0

# The matrix is drawn in greys, the colour of no error source, from the
# surface for nothing to the ink for everything; a cell darker than half is
# written on in the colour of the surface.
MATRIX_COLOURMAP = "Greys"
DARK_CELL = 0.5
CELL_FONT_SIZE = 6.5
CAPTION_FONT_SIZE = 8.5

# A cell of the matrix is one unit wide and centred on its class, so its
# edges lie half a unit from the centre; the names of the columns are
# written at this angle in degrees.
HALF_CELL = 0.5
COLUMN_LABEL_ANGLE = 45.0

# The strip of error-source colours left of the matrix, in cells, and the
# room in points that the names of the rows leave for it.
STRIP_WIDTH = 0.45
STRIP_GAP = 0.15
ROW_LABEL_PAD = 21.0
NO_SOURCE_COLOUR = SURFACE

# Outline of a group of classes that the network confuses, in points.
GROUP_LINE_WIDTH = 1.6
GROUP_NAME = "group"

# Names under which the lines of the nodes figure are drawn, with the words
# of the key, the line style and the marker of each. The lines are in inks,
# not in colours: none of them stands for an error source.
EVEN_NAME = "even"
RANKED_NAME = "ranked"
RANDOM_NAME = "random"
CHANCE_NAME = "chance"
CLASS_NAME = "class"
GROUP_LINE_NAME = "group"
LINE_LABELS = MappingProxyType(
    {
        EVEN_NAME: "nodes spread evenly over the node set",
        RANKED_NAME: "nodes the full model ranks highest",
        RANDOM_NAME: "nodes drawn at random (mean of the draws)",
        CLASS_NAME: "the exact fault is named",
        GROUP_LINE_NAME: "the group of the fault is named",
    }
)
LINE_STYLES = MappingProxyType(
    {
        EVEN_NAME: (PRIMARY_INK, "-", "o"),
        RANKED_NAME: (SECONDARY_INK, "--", "s"),
        RANDOM_NAME: (AXIS_INK, ":", "^"),
        CLASS_NAME: (PRIMARY_INK, "-", "o"),
        GROUP_LINE_NAME: (SECONDARY_INK, "--", "s"),
    }
)
BAND_OPACITY = 0.15
CHANCE_LINE_WIDTH = 0.9

# Lower right corner of the keys of the nodes figure, as fractions of the
# panel: above the chance level.
LEGEND_ANCHOR = (1.0, 0.1)


def display_order(groups: Sequence[Sequence[int]]) -> tuple[int, ...]:
    """Return the classes in the order they are drawn: group after group.

    The groups come in the order of their first class, so a class that
    stands alone keeps its place among the others.
    """
    return tuple(k for group in groups for k in group)


def _percent_interval(value: Proportion) -> str:
    """Return a proportion as words: its per cent and its interval."""
    return (
        f"{PERCENT * value.value:.1f} % "
        f"[{PERCENT * value.low:.1f} to {PERCENT * value.high:.1f}]"
    )


def confusion_caption(study: DiagnosisStudy) -> str:
    """Return the line under the matrix: both accuracies with their intervals."""
    return (
        f"{study.scores.network.accuracy.total} simulated test surveys, with "
        "95 % intervals in brackets.\n"
        f"Exact fault named: {_percent_interval(study.scores.network.accuracy)}. "
        f"Fault or one of its outlined group named: "
        f"{_percent_interval(study.group_accuracy)}."
    )


def _write_cells(axes: Axes, rates: np.ndarray, min_percent: float) -> None:
    """Write the share of every cell that holds at least ``min_percent``."""
    for (row, column), rate in np.ndenumerate(rates):
        if PERCENT * rate >= min_percent:
            axes.text(
                column,
                row,
                f"{PERCENT * rate:.0f}",
                ha="center",
                va="center",
                fontsize=CELL_FONT_SIZE,
                color=SURFACE if rate > DARK_CELL else PRIMARY_INK,
            )


def _draw_strip(axes: Axes, study: DiagnosisStudy, order: Sequence[int]) -> None:
    """Draw the error source of the class of every row left of the matrix."""
    left = -HALF_CELL - STRIP_GAP - STRIP_WIDTH
    for row, k in enumerate(order):
        source = study.class_sources[k]
        colour = NO_SOURCE_COLOUR if source is None else ERROR_SOURCES[source].colour
        patch = Rectangle(
            (left, row - HALF_CELL),
            STRIP_WIDTH,
            2.0 * HALF_CELL,
            facecolor=colour,
            edgecolor=SURFACE,
            clip_on=False,
        )
        patch.set_gid(f"source:{study.diagnoser.class_keys[k]}")
        axes.add_patch(patch)


def _outline_groups(axes: Axes, groups: Sequence[Sequence[int]]) -> None:
    """Outline the block of every group of more than one class."""
    start = 0
    for group in groups:
        if len(group) > 1:
            outline = Rectangle(
                (start - HALF_CELL, start - HALF_CELL),
                len(group),
                len(group),
                fill=False,
                edgecolor=PRIMARY_INK,
                linewidth=GROUP_LINE_WIDTH,
                clip_on=False,
            )
            outline.set_gid(GROUP_NAME)
            axes.add_patch(outline)
        start += len(group)


def _source_key(figure: Figure, study: DiagnosisStudy) -> None:
    """Add the key of the strip: the error sources that have a class."""
    present = [source for source in ERROR_SOURCES if source in study.class_sources]
    handles = [
        Patch(facecolor=ERROR_SOURCES[source].colour, label=ERROR_SOURCES[source].label)
        for source in present
    ]
    figure.legend(
        handles=handles,
        loc="outside upper center",
        ncols=len(handles),
        handlelength=1.2,
    )


def draw_confusion_figure(
    study: DiagnosisStudy, config: DiagnosisFigureConfig
) -> Figure:
    """Return the figure of the row-normalised confusion matrix of the test set.

    Rows are the true class and columns the class the network named, in the
    order of ``display_order``; the cells hold shares in per cent.
    ``config`` gives the width and height of the image in px and the smallest
    share that is written in a cell.
    """
    groups = study.diagnoser.groups
    order = list(display_order(groups))
    rates = row_rates(study.confusion.astype(np.int64))[np.ix_(order, order)]
    labels = [study.diagnoser.class_labels[k] for k in order]
    ticks = np.arange(len(order))
    with project_style():
        figure = new_figure(config.confusion_size_px)
        axes = figure.subplots()
        axes.imshow(rates, cmap=MATRIX_COLOURMAP, vmin=0.0, vmax=1.0, aspect="equal")
        axes.grid(visible=False)
        axes.set_xticks(
            ticks,
            labels,
            rotation=COLUMN_LABEL_ANGLE,
            ha="right",
            rotation_mode="anchor",
        )
        axes.set_yticks(ticks, labels)
        axes.tick_params(axis="y", pad=ROW_LABEL_PAD, length=0.0)
        axes.tick_params(axis="x", length=0.0)
        axes.set_xlabel("fault named by the network (share of the row, %)")
        axes.set_ylabel("true fault")
        _write_cells(axes, rates, config.min_cell_percent)
        _draw_strip(axes, study, order)
        _outline_groups(axes, groups)
        _source_key(figure, study)
        figure.supxlabel(
            confusion_caption(study), fontsize=CAPTION_FONT_SIZE, color=SECONDARY_INK
        )
        settle_layout(figure)
    return figure


def _draw_line(
    axes: Axes, name: str, positions: Sequence[float], values: Sequence[Proportion]
) -> None:
    """Draw one line of accuracies in per cent with the band of its intervals."""
    colour, linestyle, marker = LINE_STYLES[name]
    low = [PERCENT * value.low for value in values]
    high = [PERCENT * value.high for value in values]
    band = axes.fill_between(
        positions, low, high, color=colour, alpha=BAND_OPACITY, linewidth=0.0
    )
    band.set_gid(f"band:{name}")
    (line,) = axes.plot(
        positions,
        [PERCENT * value.value for value in values],
        color=colour,
        linestyle=linestyle,
        marker=marker,
        label=LINE_LABELS[name],
    )
    line.set_gid(name)


def _draw_node_panel(axes: Axes, study: DiagnosisStudy) -> None:
    """Draw the accuracy against the number of nodes measured."""
    curve = study.node_curve
    counts = [float(count) for count in curve.node_counts]
    _draw_line(axes, RANDOM_NAME, counts, curve.random)
    _draw_line(axes, RANKED_NAME, counts, curve.ranked)
    _draw_line(axes, EVEN_NAME, counts, curve.even)
    chance = axes.axhline(
        PERCENT * curve.chance,
        color=SECONDARY_INK,
        linewidth=CHANCE_LINE_WIDTH,
        linestyle="-.",
        label=f"chance: {PERCENT * curve.chance:.1f} %",
    )
    chance.set_gid(CHANCE_NAME)
    axes.set_xscale("log", base=2)
    axes.set_xticks(counts, [f"{count:.0f}" for count in counts])
    axes.minorticks_off()
    axes.set_xlabel(f"nodes measured (of {curve.node_counts[-1]})")
    axes.set_ylabel("exact fault named on the test set (%)")
    axes.set_ylim(0.0, PERCENT)
    axes.legend(loc="lower right", bbox_to_anchor=LEGEND_ANCHOR)


def _draw_size_panel(axes: Axes, study: DiagnosisStudy, edges: Sequence[float]) -> None:
    """Draw the accuracy of the fault classes against the size of the fault."""
    centres = [PERCENT * (low + high) / 2.0 for low, high in pairwise(edges)]
    _draw_line(axes, GROUP_LINE_NAME, centres, study.by_fraction_group)
    _draw_line(axes, CLASS_NAME, centres, study.by_fraction)
    axes.set_xticks([PERCENT * edge for edge in edges])
    axes.set_xlabel("fault size (% of its largest magnitude of interest)")
    axes.set_ylabel("faults named, every node measured (%)")
    axes.legend(loc="lower right", bbox_to_anchor=LEGEND_ANCHOR)


def draw_nodes_figure(
    study: DiagnosisStudy, edges: Sequence[float], size_px: tuple[int, int]
) -> Figure:
    """Return the figure of accuracy against nodes measured and against fault size.

    ``edges`` are the bin edges of fault size, as fractions of the largest
    magnitude, that ``study.by_fraction`` was computed with; each point sits
    at the middle of its bin. ``size_px`` is the width and height of the
    image.
    """
    with project_style():
        figure = new_figure(size_px)
        node_axes, size_axes = figure.subplots(1, 2, sharey=True)
        _draw_node_panel(node_axes, study)
        _draw_size_panel(size_axes, study, edges)
        size_axes.tick_params(labelleft=True)
        settle_layout(figure)
    return figure
