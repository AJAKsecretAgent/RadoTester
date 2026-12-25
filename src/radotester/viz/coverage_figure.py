"""Figures of the coverage analysis: what each QA test finds and what passes them all.

Drawing only: the numbers come from ``radotester.coverage``. Magnitudes are
in the unit each fault names, times in days, lengths in mm.

The coverage matrix has one row per fault, grouped by error source with a
strip in the colour of the source, and one column per QA test. A cell holds
the smallest magnitude of the fault that the test detects, as a number with
its unit and, by its colour, as a fraction of the largest magnitude of
interest of the fault: the darker, the smaller the fault found. A cell of a
test that does not detect the fault within its range is hatched and holds a
dash. The last column is the time to detection in days of the fault at its
largest magnitude of interest.

The ranking has one bar per fault, in the colour of its error source: the
loss of target coverage at the largest magnitude at which no test reaches
the detection level, largest loss on top, with that magnitude, the dose
shift, the rise of the blur and the share of the trials that the best single
test fails written at its end.
"""

from collections.abc import Sequence
from types import MappingProxyType

import numpy as np
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Colormap, ListedColormap, Normalize, to_hex, to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
from matplotlib.typing import ColorType

from radotester.coverage.dosimetry import SilentFault, SlipThrough, ranked
from radotester.coverage.matrix import CoverageMatrix, FaultCoverage
from radotester.errors.faults import FRACTION, Fault
from radotester.errors.sources import ErrorSource
from radotester.qa.result import QATest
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

# Plain-language name of each test, as the head of its column.
TEST_LABELS: MappingProxyType[QATest, str] = MappingProxyType(
    {
        QATest.BALL_TARGET: "ball-target\ncheck",
        QATest.END_TO_END: "end-to-end\ntest",
        QATest.LASER_COINCIDENCE: "laser\ncoincidence",
        QATest.PATH_VERIFICATION: "path\nverification",
        QATest.DELIVERY_QA: "delivery\nQA",
    }
)

# The word for an interval in days; any other interval is written in days.
INTERVAL_WORDS: MappingProxyType[float, str] = MappingProxyType(
    {1.0: "daily", 30.0: "monthly", 91.0: "quarterly", 365.0: "annual"}
)

# Names under which the marks of the matrix are drawn: a cell by its fault and
# the place of its column, the time to detection and the source strip by
# their fault.
TIME_NAME = "time_to_detection"
SOURCE_NAME = "source"

# The colour scale of the cells: one hue, the darkest for the smallest
# fraction. Only this part of Matplotlib's map is used, so that the darkest
# cell is not black and the palest still stands out from the surface.
CELL_COLOURMAP = "Greens_r"
CELL_COLOURMAP_RANGE = (0.15, 0.8)
COLOUR_STEPS = 256

# A cell without a detection: a pale neutral fill, hatched, holding a dash.
NOT_DETECTED_COLOUR = "#f1f1f1"
NOT_DETECTED_HATCH = "////"
NOT_DETECTED_TEXT = "\N{EN DASH}"

# Geometry of the matrix in units of one cell: the gap left between the rows
# of two error sources, the gap before the column of the time to detection,
# and the width of the strip in the colour of the source and its distance
# from the first column.
GROUP_GAP = 0.3
TIME_COLUMN_GAP = 0.25
STRIP_WIDTH = 0.12
STRIP_GAP = 0.08

# Width in points of the surface-coloured line between neighbouring cells, and
# the relative luminance of a fill above which the text on it is dark.
CELL_EDGE_WIDTH = 2.0
DARK_TEXT_LUMINANCE = 0.45
LUMINANCE_WEIGHTS = (0.2126, 0.7152, 0.0722)

# The bars of the ranking: their height where neighbouring bars are one unit
# apart, the distance in points of the words at their end, and the room kept
# for those words right of the longest bar, as a fraction of its length. A
# fault that no test detects anywhere in its range is hatched.
BAR_HEIGHT = 0.62
BAR_LABEL_GAP = 4.0
BAR_LABEL_ROOM = 1.3
NEVER_DETECTED_HATCH = "////"
FAULT_FREE_NAME = "fault_free"

PERCENT = 100.0


def cell_name(key: str, column: str) -> str:
    """Return the name under which one mark of the row of fault ``key`` is drawn."""
    return f"{key}:{column}"


def magnitude_text(fault: Fault, magnitude: float) -> str:
    """Return a magnitude of ``fault`` as written in a figure, with its unit.

    A fault measured as a fraction is written as the bare number.
    """
    if fault.unit == FRACTION:
        return f"{magnitude:g}"
    return f"{magnitude:g} {fault.unit}"


def interval_text(days: float) -> str:
    """Return an interval in days as words: ``"monthly, 30 d"``."""
    word = INTERVAL_WORDS.get(days)
    return f"every {days:g} d" if word is None else f"{word}, {days:g} d"


def by_source(faults: Sequence[Fault]) -> list[int]:
    """Return the places of ``faults`` grouped by error source, in source order.

    Faults of one source keep the order they came in.
    """
    order = list(ErrorSource)
    return sorted(
        range(len(faults)), key=lambda place: order.index(faults[place].source)
    )


def _row_positions(faults: Sequence[Fault], places: Sequence[int]) -> list[float]:
    """Return the height of each row, a gap left wherever the source changes."""
    sources = [faults[place].source for place in places]
    positions = []
    gaps = 0
    for row, source in enumerate(sources):
        gaps += row > 0 and source != sources[row - 1]
        positions.append(row + GROUP_GAP * gaps)
    return positions


def cell_colourmap() -> Colormap:
    """Return the colour scale of the cells, for a fraction between 0 and 1."""
    low, high = CELL_COLOURMAP_RANGE
    steps = np.linspace(low, high, COLOUR_STEPS)
    return ListedColormap(colormaps[CELL_COLOURMAP](steps))


def _text_colour(fill: ColorType) -> str:
    """Return the ink that reads on a cell filled with the colour ``fill``."""
    luminance = float(np.dot(LUMINANCE_WEIGHTS, to_rgb(fill)))
    return PRIMARY_INK if luminance > DARK_TEXT_LUMINANCE else SURFACE


def _draw_cell(
    axes: Axes, centre: tuple[float, float], text: str | None, fill: ColorType
) -> Rectangle:
    """Draw one cell around ``centre``, filled with ``fill``, and return it.

    The cell holds ``text``, or is hatched and holds a dash when ``text`` is
    ``None``: a cell without a detection.
    """
    column, row = centre
    cell = Rectangle(
        (column - 0.5, row - 0.5),
        1.0,
        1.0,
        facecolor=fill,
        edgecolor=SURFACE,
        linewidth=CELL_EDGE_WIDTH,
        hatch=None if text is not None else NOT_DETECTED_HATCH,
    )
    axes.add_patch(cell)
    axes.text(
        column,
        row,
        NOT_DETECTED_TEXT if text is None else text,
        ha="center",
        va="center",
        fontsize="small",
        color=SECONDARY_INK if text is None else _text_colour(fill),
    )
    return cell


def _draw_row(axes: Axes, fault: Fault, coverage: FaultCoverage, row: float) -> None:
    """Draw the row of one fault at height ``row``: strip, cells, time to detection.

    The cells are named by the fault and the place of their column.
    """
    colours = cell_colourmap()
    strip = Rectangle(
        (-0.5 - STRIP_GAP - STRIP_WIDTH, row - 0.5),
        STRIP_WIDTH,
        1.0,
        facecolor=ERROR_SOURCES[fault.source].colour,
        edgecolor=SURFACE,
        linewidth=CELL_EDGE_WIDTH,
        gid=cell_name(fault.key, SOURCE_NAME),
    )
    axes.add_patch(strip)
    for column, magnitude in enumerate(coverage.smallest_detectable):
        if magnitude is None:
            cell = _draw_cell(axes, (column, row), None, NOT_DETECTED_COLOUR)
        else:
            fill = to_hex(colours(magnitude / fault.max_magnitude))
            text = magnitude_text(fault, magnitude)
            cell = _draw_cell(axes, (column, row), text, fill)
        cell.set_gid(cell_name(fault.key, str(column)))
    days = coverage.days_at_largest
    time_column = len(coverage.smallest_detectable) + TIME_COLUMN_GAP
    if days is None:
        cell = _draw_cell(axes, (time_column, row), None, NOT_DETECTED_COLOUR)
    else:
        cell = _draw_cell(axes, (time_column, row), f"{days:g}", SURFACE)
    cell.set_gid(cell_name(fault.key, TIME_NAME))


def _head_columns(axes: Axes, matrix: CoverageMatrix) -> None:
    """Write the head of every column above the matrix and bound the axes."""
    count = len(matrix.tests)
    heads = [
        f"{TEST_LABELS[test]}\n{interval_text(days)}"
        for test, days in zip(matrix.tests, matrix.interval_days, strict=True)
    ]
    heads.append("days to detection\nat the largest\nmagnitude")
    axes.set_xticks([*range(count), count + TIME_COLUMN_GAP], heads)
    axes.xaxis.tick_top()
    axes.tick_params(length=0.0)
    axes.set_xlim(-0.5 - STRIP_GAP - STRIP_WIDTH, count + TIME_COLUMN_GAP + 0.5)
    axes.grid(visible=False)
    for spine in axes.spines.values():
        spine.set_visible(False)


def _matrix_key(faults: Sequence[Fault]) -> list[Patch]:
    """Return the key of the matrix: the sources shown and the hatched cell."""
    shown = [
        source for source in ErrorSource if any(f.source == source for f in faults)
    ]
    handles = [
        Patch(
            facecolor=ERROR_SOURCES[source].colour,
            edgecolor=SURFACE,
            label=ERROR_SOURCES[source].label,
        )
        for source in shown
    ]
    handles.append(
        Patch(
            facecolor=NOT_DETECTED_COLOUR,
            edgecolor=AXIS_INK,
            hatch=NOT_DETECTED_HATCH,
            label="not detected within the fault's range",
        )
    )
    return handles


def draw_coverage_matrix_figure(
    matrix: CoverageMatrix, faults: Sequence[Fault], size_px: tuple[int, int]
) -> Figure:
    """Return the figure of the coverage matrix.

    Parameters
    ----------
    matrix
        Smallest detectable magnitude of each fault by each test and the
        time to detection in days at the largest magnitude of interest.
    faults
        The faults of ``matrix``, in its order; they give each row its
        words, its unit, its largest magnitude of interest and its source.
    size_px
        Width and height of the image.

    Returns
    -------
    One row per fault, grouped by error source, and one column per test
    with its interval, as the module states. The colour scale is named
    beside the matrix with the detection level and the number of trials.

    Raises
    ------
    ValueError
        If ``faults`` are not the faults of ``matrix``.
    """
    if [fault.key for fault in faults] != [row.key for row in matrix.faults]:
        raise ValueError("the faults are not those of the rows of the matrix")
    places = by_source(faults)
    positions = _row_positions(faults, places)
    with project_style():
        figure = new_figure(size_px)
        axes = figure.subplots()
        for place, position in zip(places, positions, strict=True):
            _draw_row(axes, faults[place], matrix.faults[place], position)
        labels = [
            f"{faults[place].label}\nup to "
            f"{magnitude_text(faults[place], faults[place].max_magnitude)}"
            for place in places
        ]
        axes.set_yticks(positions, labels)
        axes.set_ylim(positions[-1] + 0.5, -0.5)
        _head_columns(axes, matrix)
        scale = ScalarMappable(Normalize(0.0, 1.0), cell_colourmap())
        bar = figure.colorbar(scale, ax=axes, location="right", shrink=0.6, aspect=30)
        bar.outline.set_visible(False)
        bar.set_label(
            "smallest magnitude that the test fails\nin at least "
            f"{matrix.detection_level * PERCENT:.0f} % of {matrix.trial_count} "
            "simulated trials,\nas a fraction of the fault's largest magnitude"
        )
        handles = _matrix_key(faults)
        figure.legend(handles=handles, loc="outside lower center", ncols=3)
        settle_layout(figure)
    return figure


def _bar_text(fault: Fault, silent: SilentFault) -> str:
    """Return the words at the end of the bar of one fault."""
    effect = silent.effect
    if not silent.magnitude:
        return "no silent step: the smallest step tried is detected"
    return (
        f"{magnitude_text(fault, silent.magnitude)}:  shift "
        f"{effect.shift_mm:.2f} mm,  blur {effect.blur_rise_mm:+.2f} mm,  "
        f"best test fails in {silent.best_detection * PERCENT:.0f} %"
    )


def _undetected_key(slip: SlipThrough) -> list[Patch]:
    """Return the key of the ranking: the hatched bar and the fault-free machine."""
    free = slip.fault_free
    return [
        Patch(
            facecolor=SECONDARY_INK,
            edgecolor=SURFACE,
            hatch=NEVER_DETECTED_HATCH,
            label="no test detects the fault anywhere in its range: "
            "shown at its largest magnitude",
        ),
        Patch(
            facecolor="none",
            edgecolor="none",
            label=(
                "without any fault, at the nominal error budget: loss "
                f"{free.coverage_loss_points:.2f} points, "
                f"shift {free.shift_mm:.2f} mm, blur {free.blur_rise_mm:+.2f} mm"
            ),
        ),
    ]


def draw_undetected_figure(
    slip: SlipThrough, faults: Sequence[Fault], size_px: tuple[int, int]
) -> Figure:
    """Return the ranking of the faults by what they do to the dose unnoticed.

    Parameters
    ----------
    slip
        Each fault at its largest silent magnitude and its mean effect on
        the dose: loss of target coverage in percentage points, dose shift
        and rise of the blur in mm.
    faults
        The faults of ``slip``, in its order; they give each bar its words,
        its unit and its source.
    size_px
        Width and height of the image.

    Returns
    -------
    One horizontal bar per fault, the largest loss of coverage on top, in
    the colour of the fault's error source, hatched for a fault that no test
    detects anywhere in its range; the silent magnitude, the dose shift, the
    rise of the blur and the largest detection probability of a single test
    at that magnitude are written at its end.

    Raises
    ------
    ValueError
        If ``faults`` are not the faults of ``slip``.
    """
    by_key = {fault.key: fault for fault in faults}
    if list(by_key) != [silent.key for silent in slip.faults]:
        raise ValueError("the faults are not those of the ranking")
    order = ranked(slip.faults)
    losses = [silent.effect.coverage_loss_points for silent in order]
    with project_style():
        figure = new_figure(size_px)
        axes = figure.subplots()
        bars = axes.barh(
            np.arange(len(order), dtype=np.float64),
            losses,
            height=BAR_HEIGHT,
            color=[ERROR_SOURCES[by_key[silent.key].source].colour for silent in order],
            edgecolor=SURFACE,
        )
        for silent, bar in zip(order, bars.patches, strict=True):
            bar.set_gid(silent.key)
            if silent.never_detected:
                bar.set_hatch(NEVER_DETECTED_HATCH)
        axes.bar_label(
            bars,
            labels=[_bar_text(by_key[silent.key], silent) for silent in order],
            padding=BAR_LABEL_GAP,
            fontsize="small",
            color=PRIMARY_INK,
        )
        axes.set_yticks(
            np.arange(len(order), dtype=np.float64),
            [by_key[silent.key].label for silent in order],
        )
        axes.invert_yaxis()
        axes.grid(visible=False, axis="y")
        axes.set_xlim(0.0, (1.0 + BAR_LABEL_ROOM) * max(*losses, 1.0 / PERCENT))
        axes.set_xlabel(
            "loss of target coverage at the largest magnitude that no single test "
            "detects reliably\n(percentage points of the target volume, mean of "
            f"{slip.trial_count} simulated deliveries)"
        )
        sources = _matrix_key(faults)[:-1]
        figure.legend(handles=sources, loc="outside lower center", ncols=3)
        figure.legend(handles=_undetected_key(slip), loc="outside upper left")
        settle_layout(figure)
    return figure
