"""Figures of the coverage analysis: what each QA test finds and what passes them all.

Drawing only: the numbers come from ``radotester.coverage``. Magnitudes are
in the unit each fault names, times in days, lengths in mm.

The coverage matrix has one row per fault, grouped by error source with a
strip in the colour of the source, and one column per QA test. A cell holds
the smallest magnitude of the fault that the test detects, as a number with
its unit and, by its colour, as a fraction of the largest magnitude of
interest of the fault: the darker, the smaller the fault found. A cell of a
test that does not reach the detection level within the range of the fault
is hatched and holds the largest share of its trials that the test fails at
one magnitude, or a dash where it fails in none: a test that fails often,
but not often enough, is thereby told from a test that never fails. An
entry that is undecided at its number of trials carries an asterisk. The
last column is the time to detection in days of the fault at its largest
magnitude of interest. Notes under the matrix say how to read it, how many
trials each test has and how often it fails without any fault.

Two properties of the model show in the matrix and are stated in its notes.
A camera shifted along its own line of sight, or turned about it, changes
next to nothing in the estimated target position and in the dose; since the
direction of a fault of one imager is drawn at random, the occurrences near
that direction pass every test, and their share caps the detection
probability below the level in the row of the shift of one imager. And the
path verification of the model passes only if every node is within the
per-node limit, which is stricter than the acceptable level of the report
its tolerances come from (``configs/qa_tolerances.yaml``).

The second figure shows what goes unnoticed. Each fault is taken at the
largest magnitude at which no single test reaches the detection level, and
only the occurrences that pass all five tests are drawn: how many of the
paired trials they are, and the dose shift and the loss of target coverage
in them, mean and largest. The mean loss over all trials, those that fail a
test included, is written beside as secondary text.
"""

import math
import textwrap
from collections.abc import Sequence
from types import MappingProxyType
from typing import Literal

import numpy as np
from matplotlib import colormaps
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Colormap, ListedColormap, Normalize, to_hex, to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.typing import ColorType

from radotester.coverage.dosimetry import FaultSlip, SlipThrough, ranked
from radotester.coverage.matrix import CoverageMatrix, FaultCoverage
from radotester.errors.faults import FRACTION, Fault
from radotester.errors.sources import ErrorSource
from radotester.qa.result import QATest
from radotester.viz.style import (
    AXIS_INK,
    DPI,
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

# A cell below the detection level: a pale neutral fill, hatched. It holds
# the largest share of the trials that the test fails, or a dash for none.
# An entry that is undecided at its number of trials ends with the mark.
BELOW_LEVEL_COLOUR = "#f1f1f1"
BELOW_LEVEL_HATCH = "////"
NEVER_FAILS_TEXT = "\N{EN DASH}"
UNDECIDED_MARK = "*"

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

# Entries of the key of a figure in one line.
KEY_COLUMNS = 4

# The notes of a figure are set in the small text size and broken into lines
# by a count of characters: the width of the image divided by this mean
# advance of one character, in px of the image. A little above the true mean
# of the typeface at that size, so that a line of wide letters still fits.
NOTE_CHARACTER_PX = 12.0
TIED_PER_CENT = "\N{NO-BREAK SPACE}%"

# The second figure. Relative widths of its three panels: the count of the
# occurrences that pass every test, their dose shift and their loss of
# coverage, the last with room for the words at the end of each row. The
# height of a bar where neighbouring rows are one unit apart, the width in
# points of the line from a mean to a largest value and of the line of the
# tolerance, the room right of the longest mark (and of the tolerance) as a
# fraction of its length, and the distance in points of the words from the
# mark they follow. A fault shown at the end of its range is hatched.
PANEL_WIDTHS = (1.0, 1.25, 2.0)
BAR_HEIGHT = 0.62
RANGE_LINE_WIDTH = 1.4
TOLERANCE_LINE_WIDTH = 1.0
COUNT_LABEL_ROOM = 0.25
TOLERANCE_ROOM = 0.1
LOSS_LABEL_ROOM = 0.6
LABEL_GAP = 4.0
RANGE_END_HATCH = "////"
MEAN_MARKER = "o"
LARGEST_MARKER = "|"
LARGEST_MARKER_SIZE = 9.0

PERCENT = 100.0

# Where the notes of a figure can be written: above or below its axes.
NoteLocation = Literal["outside upper left", "outside lower left"]

# Guards the rounding down of a share against the last digits of a division:
# 89 of 100 trials must read 89 %, not 88 %.
ROUND_OFF = 1e-9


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
    """Return an interval in days on two lines: its word, then ``"30 d"``."""
    word = INTERVAL_WORDS.get(days)
    return f"every\n{days:g} d" if word is None else f"{word}\n{days:g} d"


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


def share_text(share: float) -> str:
    """Return a share of trials as a whole per cent, rounded down: ``"89 %"``.

    Rounded down so that a share below a level never reads as that level. A
    share above zero and below one per cent is written ``"<1 %"``.
    """
    percent = math.floor(PERCENT * share + ROUND_OFF)
    return "<1 %" if share > 0.0 and percent == 0 else f"{percent} %"


def marked(text: str, undecided: bool) -> str:
    """Return ``text``, with the mark of an undecided entry where it is one."""
    return text + UNDECIDED_MARK if undecided else text


def _draw_cell(
    axes: Axes, centre: tuple[float, float], text: str, fill: ColorType | None
) -> Rectangle:
    """Draw one cell around ``centre`` holding ``text``, and return it.

    The cell is filled with ``fill``; with ``None`` it is a cell below the
    detection level, hatched on its neutral fill.
    """
    column, row = centre
    below = fill is None
    colour = BELOW_LEVEL_COLOUR if fill is None else fill
    cell = Rectangle(
        (column - 0.5, row - 0.5),
        1.0,
        1.0,
        facecolor=colour,
        edgecolor=SURFACE,
        linewidth=CELL_EDGE_WIDTH,
        hatch=BELOW_LEVEL_HATCH if below else None,
    )
    axes.add_patch(cell)
    axes.text(
        column,
        row,
        text,
        ha="center",
        va="center",
        fontsize="small",
        color=SECONDARY_INK if below else _text_colour(colour),
    )
    return cell


def _draw_row(
    axes: Axes, fault: Fault, coverage: FaultCoverage, row: float, level: float
) -> None:
    """Draw the row of one fault at height ``row``: strip, cells, time to detection.

    The cells are named by the fault and the place of their column; ``level``
    is the detection level that a hatched cell stays below.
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
    entries = zip(
        coverage.smallest_detectable,
        coverage.highest_probability,
        coverage.undecided,
        strict=True,
    )
    for column, (magnitude, highest, undecided) in enumerate(entries):
        if magnitude is None:
            text = share_text(highest) if highest else NEVER_FAILS_TEXT
            cell = _draw_cell(axes, (column, row), marked(text, undecided), None)
        else:
            fill = to_hex(colours(magnitude / fault.max_magnitude))
            text = marked(magnitude_text(fault, magnitude), undecided)
            cell = _draw_cell(axes, (column, row), text, fill)
        cell.set_gid(cell_name(fault.key, str(column)))
    days = coverage.days_at_largest
    time_column = len(coverage.smallest_detectable) + TIME_COLUMN_GAP
    if days is None:
        text = marked(f"below {level * PERCENT:.0f} %", coverage.days_undecided)
        cell = _draw_cell(axes, (time_column, row), text, None)
    else:
        text = marked(f"{days:g}", coverage.days_undecided)
        cell = _draw_cell(axes, (time_column, row), text, SURFACE)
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


def _source_key(faults: Sequence[Fault]) -> list[Patch]:
    """Return the key of the error sources that ``faults`` belong to."""
    shown = [
        source for source in ErrorSource if any(f.source == source for f in faults)
    ]
    return [
        Patch(
            facecolor=ERROR_SOURCES[source].colour,
            edgecolor=SURFACE,
            label=ERROR_SOURCES[source].label,
        )
        for source in shown
    ]


def _listed(names: Sequence[str]) -> str:
    """Return ``names`` as words: ``"a, b and c"``."""
    if len(names) == 1:
        return names[0]
    return f"{', '.join(names[:-1])} and {names[-1]}"


def false_alarm_text(matrix: CoverageMatrix) -> str:
    """Return the false alarms of the tests as a sentence with counts and bounds.

    Tests with the same count among the same number of trials are named
    together. The bound is the upper end of the Wilson interval of the rate,
    which a count of zero does not show to be zero.
    """
    groups: dict[tuple[int, int, float], list[str]] = {}
    for test, count, trials, bound in zip(
        matrix.tests,
        matrix.false_alarm_count,
        matrix.trial_counts,
        matrix.false_alarm_bound,
        strict=True,
    ):
        name = TEST_LABELS[test].replace("\n", " ")
        groups.setdefault((count, trials, bound), []).append(name)
    parts = [
        f"{count} of {trials} runs fail for {_listed(names)} "
        f"(rate below {bound * PERCENT:.1f} %)"
        for (count, trials, bound), names in groups.items()
    ]
    return (
        f"Trials per test and false alarms. Without any fault, {'; '.join(parts)}. "
        f"Each bound is the upper end of the {matrix.confidence_level * PERCENT:.0f} % "
        "Wilson interval."
    )


def matrix_notes(matrix: CoverageMatrix) -> list[str]:
    """Return the notes written under the coverage matrix, one string per note."""
    level = f"{matrix.detection_level * PERCENT:.0f} %"
    confidence = f"{matrix.confidence_level * PERCENT:.0f} %"
    return [
        "Coloured cell: the smallest magnitude of the grid at which the test fails "
        f"in at least {level} of its trials. Hatched cell: the test stays below "
        f"{level} over the fault's whole range; the number is the largest share of "
        "its trials that it fails at one magnitude, rounded down, and a dash means "
        "that it fails in none.",
        f"{UNDECIDED_MARK} Undecided at this number of trials: the {confidence} "
        f"Wilson interval of the share contains {level} at the magnitude shown or "
        "at the step below it (hatched cell: at the share shown), so another run "
        "could give another entry.",
        false_alarm_text(matrix),
        "Days to detection: the delay until the next run of the most frequent test "
        f"that catches at least {level} of the occurrences of the fault at its "
        "largest magnitude. The occurrences that this test misses can stay "
        "unnoticed longer.",
        "One imager: a camera shifted along its own line of sight, or turned about "
        "it, changes next to nothing in the estimated target position and in the "
        "dose. The direction is drawn at random, so the occurrences near that "
        "direction pass every test and move the dose little; they keep a row "
        f"below {level}.",
        "Path verification passes here only if every node is within the per-node "
        "limit and the RMS within its acceptable limit. The per-node limit belongs "
        "to the preferred tier of the 2025 task group report (and is the limit of "
        "the 2011 report and of the practice guidelines); the acceptable tier of "
        "the 2025 report is the RMS alone, by which this column would detect less.",
    ]


def _write_notes(figure: Figure, notes: Sequence[str], loc: NoteLocation) -> None:
    """Write ``notes`` on ``figure`` as a block of small text at ``loc``.

    Each note starts a new line and is broken to the width of the image, a
    number never parted from its per cent sign. The block is a legend
    without handles, so that the layout makes room for it; ``loc`` is a
    legend location outside the axes.
    """
    width_px = figure.get_size_inches()[0] * DPI
    width = int(width_px / NOTE_CHARACTER_PX)
    handles = [
        Patch(
            facecolor="none",
            edgecolor="none",
            label=textwrap.fill(
                note.replace(" %", TIED_PER_CENT), width, subsequent_indent="    "
            ),
        )
        for note in notes
    ]
    figure.legend(
        handles=handles,
        loc=loc,
        fontsize="small",
        handlelength=0.0,
        handletextpad=0.0,
    )


def draw_coverage_matrix_figure(
    matrix: CoverageMatrix, faults: Sequence[Fault], size_px: tuple[int, int]
) -> Figure:
    """Return the figure of the coverage matrix.

    Parameters
    ----------
    matrix
        Smallest detectable magnitude of each fault by each test, or the
        highest detection probability where the level is not reached, and
        the time to detection in days at the largest magnitude of interest.
    faults
        The faults of ``matrix``, in its order; they give each row its
        words, its unit, its largest magnitude of interest and its source.
    size_px
        Width and height of the image.

    Returns
    -------
    One row per fault, grouped by error source, and one column per test
    with its interval, as the module states. The colour scale is named
    beside the matrix with the detection level; the notes under it are
    those of ``matrix_notes``.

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
            _draw_row(
                axes,
                faults[place],
                matrix.faults[place],
                position,
                matrix.detection_level,
            )
        labels = [
            f"{faults[place].label}, up to "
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
            f"{matrix.detection_level * PERCENT:.0f} % of its simulated trials,\n"
            "as a fraction of the fault's largest magnitude"
        )
        handles = _source_key(faults)
        handles.append(
            Patch(
                facecolor=BELOW_LEVEL_COLOUR,
                edgecolor=AXIS_INK,
                hatch=BELOW_LEVEL_HATCH,
                label=f"below {matrix.detection_level * PERCENT:.0f} % in the "
                "whole range",
            )
        )
        figure.legend(handles=handles, loc="outside upper center", ncols=KEY_COLUMNS)
        _write_notes(figure, matrix_notes(matrix), "outside lower left")
        settle_layout(figure)
    return figure


def slip_label(fault: Fault, slip: FaultSlip) -> str:
    """Return the words of the row of one fault: its name and the magnitude taken.

    A magnitude of zero says that the first step of the grid already reaches
    the detection level: the row then shows the machine without the fault.
    """
    return f"{fault.label}, {magnitude_text(fault, slip.magnitude)}"


def undetected_notes(slip: SlipThrough) -> list[str]:
    """Return the notes written above the second figure, one string per note."""
    level = f"{slip.detection_level * PERCENT:.0f} %"
    free = slip.fault_free
    return [
        "Each fault is taken at the largest magnitude of its grid at which no "
        f"single test fails in at least {level} of its trials (beside its name; "
        "it can move by a step in another run where the coverage matrix marks an "
        "entry as undecided). A test can still fail there in most occurrences. "
        "Drawn are only the occurrences that pass all five tests, the ones that "
        f"go unnoticed: how many of the {slip.trial_count} paired trials (all "
        "five tests on the same machine and noise) they are, and the dose in "
        "them.",
        f"A dose shift below {slip.end_to_end_tolerance_mm:g} mm in those "
        "occurrences is by construction: the end-to-end test measures this shift "
        "on the same delivery and fails from its tolerance on; another delivery "
        "on the same machine differs by the noise of the localisations.",
        "The tests are run at different intervals (daily, monthly, quarterly, "
        "annual). An occurrence that a test catches still goes unnoticed until "
        "that test is next run: that delay is the time to detection of the "
        "coverage matrix.",
        f"Without any fault, at the nominal error budget, over all "
        f"{free.delivery_count} trials: shift {free.shift_mm:.2f} mm on average "
        f"and {free.largest_shift_mm:.2f} mm at most, loss "
        f"{free.coverage_loss_points:.2f} points on average and "
        f"{free.largest_coverage_loss_points:.2f} at most.",
    ]


def _draw_range(
    axes: Axes, row: float, mean: float, largest: float, colour: ColorType
) -> None:
    """Draw a mean and a largest value of one row: a dot, a line and a tick."""
    axes.hlines(row, mean, largest, color=colour, linewidth=RANGE_LINE_WIDTH)
    axes.plot([mean], [row], MEAN_MARKER, color=colour)
    axes.plot(
        [largest],
        [row],
        LARGEST_MARKER,
        color=colour,
        markersize=LARGEST_MARKER_SIZE,
        markeredgewidth=RANGE_LINE_WIDTH,
    )


def _range_key() -> list[Line2D]:
    """Return the key of the marks of ``_draw_range``: the mean and the largest."""
    return [
        Line2D(
            [],
            [],
            linestyle="none",
            marker=MEAN_MARKER,
            color=SECONDARY_INK,
            label="mean of the occurrences that pass",
        ),
        Line2D(
            [],
            [],
            linestyle="none",
            marker=LARGEST_MARKER,
            markersize=LARGEST_MARKER_SIZE,
            markeredgewidth=RANGE_LINE_WIDTH,
            color=SECONDARY_INK,
            label="largest among them",
        ),
    ]


def _draw_counts(
    axes: Axes, order: Sequence[FaultSlip], colours: Sequence[str], trial_count: int
) -> None:
    """Draw how many paired trials pass every test, one bar per fault."""
    counts = [slip.passed_count for slip in order]
    bars = axes.barh(
        np.arange(len(order), dtype=np.float64),
        counts,
        height=BAR_HEIGHT,
        color=colours,
        edgecolor=SURFACE,
    )
    for slip, bar in zip(order, bars.patches, strict=True):
        bar.set_gid(slip.key)
        if slip.range_end:
            bar.set_hatch(RANGE_END_HATCH)
    axes.bar_label(
        bars,
        labels=[str(count) for count in counts],
        padding=LABEL_GAP,
        fontsize="small",
        color=PRIMARY_INK,
    )
    axes.set_xlim(0.0, (1.0 + COUNT_LABEL_ROOM) * trial_count)
    axes.set_xlabel(f"pass all five tests\n(of {trial_count} trials)")


def _draw_shifts(
    axes: Axes, order: Sequence[FaultSlip], colours: Sequence[str], slip: SlipThrough
) -> None:
    """Draw the dose shift where every test passes, against the tolerance."""
    tolerance_mm = slip.end_to_end_tolerance_mm
    axes.axvline(
        tolerance_mm,
        color=SECONDARY_INK,
        linestyle="--",
        linewidth=TOLERANCE_LINE_WIDTH,
    )
    for row, (fault, colour) in enumerate(zip(order, colours, strict=True)):
        if fault.passed is not None:
            effect = fault.passed
            _draw_range(axes, row, effect.shift_mm, effect.largest_shift_mm, colour)
    axes.set_xlim(0.0, (1.0 + TOLERANCE_ROOM) * tolerance_mm)
    axes.set_xlabel(f"their dose shift (mm)\ndashed: tolerance, {tolerance_mm:g} mm")


def _draw_losses(
    axes: Axes, order: Sequence[FaultSlip], colours: Sequence[str], slip: SlipThrough
) -> None:
    """Draw the loss of coverage where every test passes, and that of all trials."""
    largest = [
        fault.passed.largest_coverage_loss_points
        for fault in order
        if fault.passed is not None
    ]
    reach = max([*largest, 1.0 / PERCENT])
    for row, (fault, colour) in enumerate(zip(order, colours, strict=True)):
        end = 0.0
        if fault.passed is not None:
            effect = fault.passed
            end = effect.largest_coverage_loss_points
            _draw_range(axes, row, effect.coverage_loss_points, end, colour)
        axes.annotate(
            f"all trials: {fault.all_trials.coverage_loss_points:.2f}",
            (end, row),
            xytext=(2.0 * LABEL_GAP, 0.0),
            textcoords="offset points",
            va="center",
            fontsize="small",
            color=SECONDARY_INK,
        )
    axes.set_xlim(0.0, (1.0 + LOSS_LABEL_ROOM) * reach)
    axes.set_xlabel(
        "their loss of target coverage\n(percentage points; grey: mean of all "
        f"{slip.trial_count} trials)"
    )


def draw_undetected_figure(
    slip: SlipThrough, faults: Sequence[Fault], size_px: tuple[int, int]
) -> Figure:
    """Return the figure of what each fault does to the dose where it goes unnoticed.

    Parameters
    ----------
    slip
        Each fault at the largest magnitude at which no single test reaches
        the detection level: how many paired trials pass all five tests
        there, and the effect on the dose in those trials and in all trials
        (dose shift in mm, loss of target coverage in percentage points).
    faults
        The faults of ``slip``, in its order; they give each row its words,
        its unit and its source.
    size_px
        Width and height of the image.

    Returns
    -------
    One row per fault, in the colour of its error source and in the order
    of ``radotester.coverage.dosimetry.ranked``, over three panels: the
    number of paired trials that pass all five tests, hatched for a fault
    shown at the end of its range; the dose shift in those trials, mean and
    largest, against the end-to-end tolerance; and their loss of target
    coverage, mean and largest, with the mean over all trials written
    beside it. The notes above are those of ``undetected_notes``.

    Raises
    ------
    ValueError
        If ``faults`` are not the faults of ``slip``.
    """
    by_key = {fault.key: fault for fault in faults}
    if list(by_key) != [fault.key for fault in slip.faults]:
        raise ValueError("the faults are not those of the ranking")
    order = ranked(slip.faults)
    colours = [ERROR_SOURCES[by_key[fault.key].source].colour for fault in order]
    with project_style():
        figure = new_figure(size_px)
        counts, shifts, losses = figure.subplots(
            1, 3, sharey=True, width_ratios=PANEL_WIDTHS
        )
        _draw_counts(counts, order, colours, slip.trial_count)
        _draw_shifts(shifts, order, colours, slip)
        _draw_losses(losses, order, colours, slip)
        counts.set_yticks(
            np.arange(len(order), dtype=np.float64),
            [slip_label(by_key[fault.key], fault) for fault in order],
        )
        counts.invert_yaxis()
        for axes in (counts, shifts, losses):
            axes.grid(visible=False, axis="y")
        handles: list[Artist] = [*_source_key(faults), *_range_key()]
        handles.append(
            Patch(
                facecolor=SECONDARY_INK,
                edgecolor=SURFACE,
                hatch=RANGE_END_HATCH,
                label="end of the fault's range: no test reaches "
                f"{slip.detection_level * PERCENT:.0f} % in it",
            )
        )
        figure.legend(handles=handles, loc="outside lower center", ncols=3)
        _write_notes(figure, undetected_notes(slip), "outside upper left")
        settle_layout(figure)
    return figure
