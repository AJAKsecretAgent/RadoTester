"""The two figures of the coverage analysis, and their section of the figure file.

Magnitudes in the unit each fault names, times in days, lengths in mm, image
sizes in px. The figures are drawn from data written by hand, so that no
simulation runs here.
"""

import itertools
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from pydantic import ValidationError

from radotester.coverage.dosimetry import DoseEffect, FaultSlip, SlipThrough, ranked
from radotester.coverage.matrix import CoverageMatrix, FaultCoverage
from radotester.errors.faults import Fault
from radotester.errors.state import MachineState
from radotester.qa.result import QATest
from radotester.viz.coverage_figure import (
    by_source,
    cell_colourmap,
    cell_name,
    draw_coverage_matrix_figure,
    draw_undetected_figure,
    false_alarm_text,
    interval_text,
    magnitude_text,
    matrix_notes,
    share_text,
    slip_label,
    undetected_notes,
)
from radotester.viz.figures_config import FiguresConfig, load_figures_config
from radotester.viz.style import (
    DPI,
    ERROR_SOURCES,
    ErrorSource,
    project_style,
    save_png,
)

MATRIX_SIZE_PX = (1800, 1100)
RANKING_SIZE_PX = (1800, 800)

# Slack, in pixels of the saved image, for a text that touches the edge.
EDGE_SLACK_PX = 1.0


def unused(
    state: MachineState, _magnitude: float, _rng: np.random.Generator
) -> MachineState:
    return state


def fault(key: str, label: str, unit: str, largest: float, source: str) -> Fault:
    return Fault(key, label, unit, largest, ErrorSource(source), unused)


# Four faults written by hand, not in the order of their sources: the matrix
# must bring the two faults of the tool together.
FAULTS = (
    fault("tilt", "tool tilt", "mrad", 2.0, "tool_pose"),
    fault("stale", "stale path calibration", "fraction", 1.0, "encoder_offset"),
    fault("offset", "tool offset", "mm", 4.0, "tool_pose"),
    fault("shift", "shift of one imager", "mm", 3.0, "camera_shift"),
)
TESTS = tuple(QATest)
INTERVALS_DAYS = (1.0, 30.0, 91.0, 365.0, 30.0)


def hand_matrix() -> CoverageMatrix:
    """Return a matrix written by hand.

    One fault is detected at every step, one never reaches the level though
    two tests fail in most trials, and some entries are undecided.
    """
    rows = (
        FaultCoverage(
            "tilt",
            (1.5, None, 0.5, None, None),
            (1.0, 0.04, 1.0, 0.0, 0.0),
            (True, False, False, False, False),
            1.0,
            True,
        ),
        FaultCoverage(
            "stale",
            (None, 1.0, None, 0.25, None),
            (0.0, 0.97, 0.002, 1.0, 0.0),
            (False, True, False, False, False),
            30.0,
            False,
        ),
        FaultCoverage(
            "offset",
            (None, None, 4.0, None, None),
            (0.5, 0.0, 0.96, 0.0, 0.0),
            (False,) * 5,
            91.0,
            False,
        ),
        FaultCoverage(
            "shift",
            (None,) * 5,
            (0.89, 0.93, 0.0, 0.0, 0.18),
            (False, True, False, False, False),
            None,
            True,
        ),
    )
    return CoverageMatrix(
        TESTS,
        INTERVALS_DAYS,
        0.95,
        0.95,
        (400, 80, 400, 400, 80),
        (0, 0, 0, 2, 0),
        rows,
    )


def effect(
    count: int, shift: tuple[float, float], loss: tuple[float, float]
) -> DoseEffect:
    """Return a dose effect of mean and largest shift in mm and loss in points."""
    return DoseEffect(count, shift[0], shift[1], 0.01, loss[0], loss[1], 0)


def hand_slip() -> SlipThrough:
    """Return what slips through, written by hand, every loss different.

    One fault has no trial that passes every test and one is detected at the
    first step of its grid.
    """
    return SlipThrough(
        trial_count=80,
        detection_level=0.95,
        end_to_end_tolerance_mm=0.95,
        fault_free=effect(80, (0.19, 0.42), (0.0, 0.0)),
        faults=(
            FaultSlip(
                "tilt",
                1.0,
                False,
                0.59,
                30,
                effect(30, (0.47, 0.81), (0.05, 0.25)),
                effect(80, (0.9, 2.4), (1.5, 9.0)),
            ),
            FaultSlip(
                "stale",
                0.0,
                False,
                0.0,
                80,
                effect(80, (0.19, 0.42), (0.0, 0.0)),
                effect(80, (0.19, 0.42), (0.0, 0.0)),
            ),
            FaultSlip(
                "offset", 3.0, False, 0.5, 0, None, effect(80, (2.9, 3.4), (7.5, 12.0))
            ),
            FaultSlip(
                "shift",
                3.0,
                True,
                0.88,
                9,
                effect(9, (0.61, 0.94), (0.19, 1.0)),
                effect(80, (1.61, 3.1), (3.5, 14.0)),
            ),
        ),
    )


def shown_tick_labels(axis: Axis) -> list[Text]:
    """Return the shown labels of the ticks of one drawn axis within its view."""
    low, high = sorted(axis.get_view_interval())
    ticks = axis.get_major_ticks()
    labels = [tick.label1 for tick in ticks] + [tick.label2 for tick in ticks]
    places = [tick.get_loc() for tick in ticks] * 2
    return [
        label
        for label, place in zip(labels, places, strict=True)
        if low <= place <= high and label.get_visible()
    ]


def all_texts(figure: Figure) -> list[Text]:
    """Return every shown text: labels, ticks, cells, keys."""
    texts: list[Text] = list(figure.texts)
    for axes in figure.axes:
        texts += [axes.title, axes.xaxis.label, axes.yaxis.label, *axes.texts]
        texts += shown_tick_labels(axes.xaxis) + shown_tick_labels(axes.yaxis)
    for legend in figure.legends:
        texts += legend.get_texts()
    return [text for text in texts if text.get_visible() and text.get_text().strip()]


def text_boxes(figure: Figure) -> list[tuple[str, Bbox]]:
    """Return each shown text of a figure with its box in pixels of the saved image."""
    canvas = figure.canvas
    assert isinstance(canvas, FigureCanvasAgg)
    with project_style():
        canvas.draw()
        renderer = canvas.get_renderer()
        return [
            (text.get_text(), text.get_window_extent(renderer))
            for text in all_texts(figure)
        ]


def colliding_texts(figure: Figure) -> list[tuple[str, str]]:
    """Return the pairs of shown texts whose drawn boxes overlap, by content."""
    return [
        (first, second)
        for (first, first_box), (second, second_box) in itertools.combinations(
            text_boxes(figure), 2
        )
        if first_box.overlaps(second_box)
    ]


def clipped_texts(figure: Figure) -> list[str]:
    """Return the shown texts that reach outside the image."""
    width_px, height_px = figure.get_size_inches() * DPI
    return [
        content
        for content, box in text_boxes(figure)
        if box.x0 < -EDGE_SLACK_PX
        or box.y0 < -EDGE_SLACK_PX
        or box.x1 > width_px + EDGE_SLACK_PX
        or box.y1 > height_px + EDGE_SLACK_PX
    ]


def marks(figure: Figure) -> dict[str, Rectangle]:
    """Return the named rectangles of the first axes by their names."""
    return {
        str(patch.get_gid()): patch
        for patch in figure.axes[0].patches
        if isinstance(patch, Rectangle) and patch.get_gid()
    }


def text_at(figure: Figure, mark: Rectangle) -> str:
    """Return the text written at the centre of one cell of the matrix."""
    centre = (
        mark.get_x() + 0.5 * mark.get_width(),
        mark.get_y() + 0.5 * mark.get_height(),
    )
    found = [
        text.get_text()
        for text in figure.axes[0].texts
        if np.allclose(text.get_position(), centre, rtol=0, atol=1e-9)
    ]
    assert len(found) == 1
    return found[0]


@pytest.fixture(scope="module")
def figures(config_dir: Path) -> FiguresConfig:
    return load_figures_config(config_dir / "figures.yaml")


@pytest.fixture
def figures_yaml(config_dir: Path) -> dict[str, Any]:
    with (config_dir / "figures.yaml").open(encoding="utf-8") as stream:
        loaded: dict[str, Any] = yaml.safe_load(stream)
    return loaded


@pytest.fixture(scope="module")
def matrix_figure() -> Figure:
    return draw_coverage_matrix_figure(hand_matrix(), FAULTS, MATRIX_SIZE_PX)


@pytest.fixture(scope="module")
def ranking_figure() -> Figure:
    return draw_undetected_figure(hand_slip(), FAULTS, RANKING_SIZE_PX)


# --- configuration ---------------------------------------------------------


def test_shipped_section_holds_both_sizes(figures: FiguresConfig) -> None:
    assert figures.coverage.matrix_size_px[0] == 1800
    assert figures.coverage.undetected_size_px[0] == 1800


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("matrix_size_px", [1800]),
        ("matrix_size_px", [0, 900]),
        ("undetected_size_px", [1800, 2.5]),
    ],
)
def test_invalid_size_is_rejected(
    figures_yaml: dict[str, Any], field: str, value: object
) -> None:
    figures_yaml["coverage"][field] = value

    with pytest.raises(ValidationError, match=field):
        FiguresConfig.model_validate(figures_yaml)


def test_missing_section_is_rejected(figures_yaml: dict[str, Any]) -> None:
    del figures_yaml["coverage"]

    with pytest.raises(ValidationError, match="coverage"):
        FiguresConfig.model_validate(figures_yaml)


# --- words -----------------------------------------------------------------


def test_magnitude_is_written_with_its_unit_and_a_fraction_bare() -> None:
    tilt, stale, _, shift = FAULTS

    assert magnitude_text(tilt, 0.5) == "0.5 mrad"
    assert magnitude_text(shift, 3.0) == "3 mm"
    assert magnitude_text(shift, 0.8999999999999999) == "0.9 mm"
    assert magnitude_text(stale, 0.25) == "0.25"


def test_interval_is_named_and_given_in_days() -> None:
    assert interval_text(1.0) == "daily\n1 d"
    assert interval_text(30.0) == "monthly\n30 d"
    assert interval_text(91.0) == "quarterly\n91 d"
    assert interval_text(365.0) == "annual\n365 d"
    assert interval_text(7.0) == "every\n7 d"


def test_rows_are_grouped_by_source_in_the_order_of_the_sources() -> None:
    assert by_source(FAULTS) == [1, 0, 2, 3]


# --- the coverage matrix ---------------------------------------------------


def test_matrix_has_one_row_per_fault_grouped_by_source(matrix_figure: Figure) -> None:
    axes = matrix_figure.axes[0]

    labels = [label.get_text() for label in axes.get_yticklabels()]
    heights = axes.get_yticks()

    assert labels == [
        "stale path calibration, up to 1",
        "tool tilt, up to 2 mrad",
        "tool offset, up to 4 mm",
        "shift of one imager, up to 3 mm",
    ]
    # The first row is on top, and a wider step separates two sources.
    low, high = axes.get_ylim()
    assert low > high
    steps = np.diff(heights)
    assert steps[1] == pytest.approx(1.0, abs=1e-12)
    assert steps[0] == pytest.approx(steps[2], abs=1e-12)
    assert steps[0] > 1.0


def test_matrix_heads_each_column_with_its_test_and_interval(
    matrix_figure: Figure,
) -> None:
    heads = [
        label.get_text() for label in shown_tick_labels(matrix_figure.axes[0].xaxis)
    ]

    assert heads == [
        "ball-target\ncheck\ndaily\n1 d",
        "end-to-end\ntest\nmonthly\n30 d",
        "laser\ncoincidence\nquarterly\n91 d",
        "path\nverification\nannual\n365 d",
        "delivery\nQA\nmonthly\n30 d",
        "days to detection\nat the largest\nmagnitude",
    ]


def test_detected_cell_holds_the_magnitude_and_is_coloured_by_its_fraction(
    matrix_figure: Figure,
) -> None:
    cells = marks(matrix_figure)
    colours = cell_colourmap()

    # 0.5 of 2 mrad, 1.5 of 2 mrad, 4 of 4 mm and 0.25 of 1.
    expected = {
        cell_name("tilt", "2"): ("0.5 mrad", 0.25),
        cell_name("tilt", "0"): ("1.5 mrad*", 0.75),
        cell_name("offset", "2"): ("4 mm", 1.0),
        cell_name("stale", "3"): ("0.25", 0.25),
    }
    for name, (text, fraction) in expected.items():
        assert text_at(matrix_figure, cells[name]) == text
        assert to_hex(cells[name].get_facecolor()) == to_hex(colours(fraction))
        assert not cells[name].get_hatch()
    # A smaller fraction is a darker cell.
    assert sum(colours(0.25)[:3]) < sum(colours(0.75)[:3]) < sum(colours(1.0)[:3])


def test_cell_of_a_test_that_never_fails_is_hatched_neutral_and_holds_a_dash(
    matrix_figure: Figure,
) -> None:
    cells = marks(matrix_figure)
    missed = [cells[cell_name("shift", str(column))] for column in (2, 3)]
    missed.append(cells[cell_name("tilt", "3")])

    for cell in missed:
        red, green, blue, _ = cell.get_facecolor()
        assert red == green == blue
        assert cell.get_hatch()
        assert text_at(matrix_figure, cell) == "\N{EN DASH}"


def test_cell_below_the_level_holds_the_largest_share_of_trials_failed(
    matrix_figure: Figure,
) -> None:
    cells = marks(matrix_figure)

    # A test that fails often, but below the level, is not a test that never
    # fails: the row of the shifted imager reads 89 %, 93 %, never, never, 18 %.
    expected = {
        cell_name("shift", "0"): "89 %",
        cell_name("shift", "1"): "93 %*",
        cell_name("shift", "4"): "18 %",
        cell_name("tilt", "1"): "4 %",
        cell_name("offset", "0"): "50 %",
        cell_name("stale", "2"): "<1 %",
    }
    for name, text in expected.items():
        assert text_at(matrix_figure, cells[name]) == text
        assert cells[name].get_hatch()


def test_share_is_rounded_down_so_that_it_never_reads_as_the_level() -> None:
    assert share_text(0.89) == "89 %"
    assert share_text(89 / 100) == "89 %"
    assert share_text(0.9499) == "94 %"
    assert share_text(1899 / 2000) == "94 %"
    assert share_text(0.0005) == "<1 %"
    assert share_text(0.0) == "0 %"
    assert share_text(0.07) == "7 %"
    assert share_text(1.0) == "100 %"


def test_undecided_entry_carries_an_asterisk(matrix_figure: Figure) -> None:
    cells = marks(matrix_figure)

    assert text_at(matrix_figure, cells[cell_name("tilt", "0")]) == "1.5 mrad*"
    assert text_at(matrix_figure, cells[cell_name("stale", "1")]) == "1*"
    assert text_at(matrix_figure, cells[cell_name("tilt", "2")]) == "0.5 mrad"
    assert text_at(matrix_figure, cells[cell_name("stale", "3")]) == "0.25"


def test_last_column_gives_the_days_to_detection_at_the_largest_magnitude(
    matrix_figure: Figure,
) -> None:
    cells = marks(matrix_figure)
    times = {
        key: cells[cell_name(key, "time_to_detection")]
        for key in ("tilt", "stale", "offset", "shift")
    }

    assert text_at(matrix_figure, times["tilt"]) == "1*"
    assert text_at(matrix_figure, times["stale"]) == "30"
    assert text_at(matrix_figure, times["offset"]) == "91"
    # No test reaches the level: that is said, and not shown as a bare dash.
    assert text_at(matrix_figure, times["shift"]) == "below 95 %*"
    assert times["shift"].get_hatch()
    assert not times["tilt"].get_hatch()
    # The column stands apart from the columns of the tests.
    assert times["tilt"].get_x() > cells[cell_name("tilt", "4")].get_x() + 1.0


def test_each_row_carries_a_strip_in_the_colour_of_its_source(
    matrix_figure: Figure,
) -> None:
    cells = marks(matrix_figure)

    for item in FAULTS:
        strip = cells[cell_name(item.key, "source")]
        assert to_hex(strip.get_facecolor()) == ERROR_SOURCES[item.source].colour
        assert (
            strip.get_x() + strip.get_width() < cells[cell_name(item.key, "0")].get_x()
        )


def legend_texts(figure: Figure) -> list[str]:
    """Return the words of every legend of a figure, notes included."""
    return [text.get_text() for legend in figure.legends for text in legend.get_texts()]


def unbroken(text: str) -> str:
    """Return a note as one line, as it was before it was broken to the image."""
    return " ".join(text.split())


def test_matrix_key_names_the_sources_shown_and_the_hatched_cell(
    matrix_figure: Figure,
) -> None:
    key = legend_texts(matrix_figure)

    assert key[:4] == [
        "joint encoder offset",
        "tool offset and tilt",
        "camera shift",
        "below 95 % in the whole range",
    ]


def test_matrix_notes_say_how_to_read_a_cell_and_what_the_model_assumes(
    matrix_figure: Figure,
) -> None:
    notes = matrix_notes(hand_matrix())
    written = [unbroken(text) for text in legend_texts(matrix_figure)[4:]]

    assert written == notes
    hatched, undecided, alarms, days, imager, path = notes
    assert "largest share of its trials that it fails at one magnitude" in hatched
    assert "a dash means that it fails in none" in hatched
    assert undecided.startswith("* Undecided at this number of trials")
    assert "95 % Wilson interval of the share contains 95 %" in undecided
    assert alarms == false_alarm_text(hand_matrix())
    assert "the next run of the most frequent test that catches at least 95 %" in days
    assert "can stay unnoticed longer" in days
    assert "along its own line of sight" in imager
    assert "changes next to nothing in the estimated target position" in imager
    assert "pass every test and move the dose little" in imager
    assert "only if every node is within the per-node limit" in path
    assert "the acceptable tier of the 2025 report is the RMS alone" in path
    # Nothing calls a fault that a test fails in most trials undetected.
    for note in notes:
        assert "not detected" not in note
        assert "silent" not in note


def test_false_alarms_are_a_count_among_the_trials_with_a_bound() -> None:
    text = false_alarm_text(hand_matrix())

    # 0 of 400 and 0 of 80 bound the rate by the upper end of the 95 % Wilson
    # interval, 3.84 / (n + 3.84): 0.95 % and 4.58 %; 2 of 400 gives 1.80 %.
    assert (
        "0 of 400 runs fail for ball-target check and laser coincidence "
        "(rate below 1.0 %)" in text
    )
    assert (
        "0 of 80 runs fail for end-to-end test and delivery QA (rate below 4.6 %)"
        in text
    )
    assert "2 of 400 runs fail for path verification (rate below 1.8 %)" in text
    assert "upper end of the 95 % Wilson interval" in text


def test_colour_scale_states_the_detection_level(
    matrix_figure: Figure,
) -> None:
    scale = matrix_figure.axes[1]

    label = scale.get_ylabel()
    assert "at least 95 % of its simulated trials" in label
    assert "fraction of the fault's largest magnitude" in label
    assert scale.get_ylim() == (0.0, 1.0)


def test_matrix_rejects_faults_that_are_not_its_rows() -> None:
    with pytest.raises(ValueError, match="not those of the rows"):
        draw_coverage_matrix_figure(hand_matrix(), FAULTS[::-1], MATRIX_SIZE_PX)


# --- the ranking -----------------------------------------------------------


def test_ranking_has_one_row_per_fault_by_the_loss_where_every_test_passes(
    ranking_figure: Figure,
) -> None:
    counts, shifts, losses = ranking_figure.axes
    bars = marks(ranking_figure)

    labels = [label.get_text() for label in counts.get_yticklabels()]

    # Ordered as the library ranks them: the fault without any passing trial
    # last, though its loss over all trials is the largest.
    assert [slip.key for slip in ranked(hand_slip().faults)] == [
        "shift",
        "tilt",
        "stale",
        "offset",
    ]
    assert labels == [
        "shift of one imager, 3 mm",
        "tool tilt, 1 mrad",
        "stale path calibration, 0",
        "tool offset, 3 mm",
    ]
    low, high = counts.get_ylim()
    assert low > high
    assert shifts.get_ylim() == losses.get_ylim() == (low, high)
    assert [
        bars[key].get_y() for key in ("shift", "tilt", "stale", "offset")
    ] == sorted(bar.get_y() for bar in bars.values())


def test_first_panel_counts_the_trials_that_pass_all_five_tests(
    ranking_figure: Figure,
) -> None:
    counts = ranking_figure.axes[0]
    bars = marks(ranking_figure)

    assert [bars[key].get_width() for key in ("shift", "tilt", "stale", "offset")] == [
        9,
        30,
        80,
        0,
    ]
    assert [text.get_text() for text in counts.texts] == ["9", "30", "80", "0"]
    assert counts.get_xlabel() == "pass all five tests\n(of 80 trials)"
    assert counts.get_xlim()[1] > 80.0


def test_bars_take_the_colour_of_their_source_and_a_hatch_at_the_end_of_a_range(
    ranking_figure: Figure,
) -> None:
    bars = marks(ranking_figure)

    for item in FAULTS:
        assert (
            to_hex(bars[item.key].get_facecolor()) == ERROR_SOURCES[item.source].colour
        )
    assert bars["shift"].get_hatch()
    assert not any(bars[key].get_hatch() for key in ("tilt", "stale", "offset"))


def drawn_points(axes: Axes) -> list[tuple[float, float]]:
    """Return the single points drawn on ``axes`` as (x, row), in drawing order."""
    return [
        (float(line.get_xdata()[0]), float(line.get_ydata()[0]))
        for line in axes.lines
        if len(line.get_xdata()) == 1
    ]


def test_second_panel_gives_the_mean_and_largest_shift_against_the_tolerance(
    ranking_figure: Figure,
) -> None:
    shifts = ranking_figure.axes[1]

    # A mean and a largest value per fault that has a passing trial, by row.
    assert drawn_points(shifts) == [
        (0.61, 0.0),
        (0.94, 0.0),
        (0.47, 1.0),
        (0.81, 1.0),
        (0.19, 2.0),
        (0.42, 2.0),
    ]
    (tolerance,) = [line for line in shifts.lines if len(line.get_xdata()) == 2]
    assert list(tolerance.get_xdata()) == [0.95, 0.95]
    assert shifts.get_xlabel() == "their dose shift (mm)\ndashed: tolerance, 0.95 mm"
    assert shifts.get_xlim()[1] > 0.95


def test_third_panel_gives_the_loss_where_tests_pass_and_that_of_all_trials(
    ranking_figure: Figure,
) -> None:
    losses = ranking_figure.axes[2]

    assert drawn_points(losses) == [
        (0.19, 0.0),
        (1.0, 0.0),
        (0.05, 1.0),
        (0.25, 1.0),
        (0.0, 2.0),
        (0.0, 2.0),
    ]
    # The mean over all trials is words beside the row, not a mark.
    assert [text.get_text() for text in losses.texts] == [
        "all trials: 3.50",
        "all trials: 1.50",
        "all trials: 0.00",
        "all trials: 7.50",
    ]
    label = losses.get_xlabel()
    assert label.startswith("their loss of target coverage\n(percentage points")
    assert "grey: mean of all 80 trials" in label


def test_row_names_the_magnitude_the_fault_is_taken_at() -> None:
    tilt, stale, _, shift = FAULTS
    by_key = {slip.key: slip for slip in hand_slip().faults}

    assert slip_label(tilt, by_key["tilt"]) == "tool tilt, 1 mrad"
    assert slip_label(shift, by_key["shift"]) == "shift of one imager, 3 mm"
    # The first step of the grid already reaches the level.
    assert slip_label(stale, by_key["stale"]) == "stale path calibration, 0"


def test_ranking_notes_say_what_is_drawn_and_what_is_by_construction(
    ranking_figure: Figure,
) -> None:
    notes = undetected_notes(hand_slip())
    key = legend_texts(ranking_figure)

    assert [unbroken(text) for text in key[-len(notes) :]] == notes
    taken, bound, intervals, fault_free = notes
    assert "no single test fails in at least 95 % of its trials" in taken
    assert "A test can still fail there in most occurrences" in taken
    assert "only the occurrences that pass all five tests" in taken
    assert "of the 80 paired trials" in taken
    assert "can move by a step in another run" in taken
    assert "below 0.95 mm in those occurrences is by construction" in bound
    assert "the end-to-end test measures this shift" in bound
    assert "daily, monthly, quarterly, annual" in intervals
    assert "goes unnoticed until that test is next run" in intervals
    assert "time to detection of the coverage matrix" in intervals
    assert (
        "over all 80 trials: shift 0.19 mm on average and 0.42 mm at most, "
        "loss 0.00 points on average and 0.00 at most" in fault_free
    )
    assert {"joint encoder offset", "tool offset and tilt", "camera shift"} <= set(key)
    assert {"mean of the occurrences that pass", "largest among them"} <= set(key)
    assert any(
        text == "end of the fault's range: no test reaches 95 % in it" for text in key
    )
    # The words of the old figure, which a reader took for unnoticed harm.
    for text in key:
        assert "no test detects the fault" not in text
        assert "silent" not in text


def test_ranking_rejects_faults_that_are_not_its_bars() -> None:
    with pytest.raises(ValueError, match="not those of the ranking"):
        draw_undetected_figure(hand_slip(), FAULTS[:3], RANKING_SIZE_PX)


def test_ranking_of_faults_that_never_pass_every_test_can_be_drawn() -> None:
    caught = SlipThrough(
        trial_count=2,
        detection_level=0.95,
        end_to_end_tolerance_mm=0.95,
        fault_free=effect(2, (0.1, 0.1), (0.0, 0.0)),
        faults=tuple(
            FaultSlip(
                item.key, 1.0, False, 0.5, 0, None, effect(2, (2.0, 2.0), (5.0, 6.0))
            )
            for item in FAULTS
        ),
    )

    figure = draw_undetected_figure(caught, FAULTS, RANKING_SIZE_PX)

    for axes in figure.axes:
        low, high = axes.get_xlim()
        assert (low, high > 0.0) == (0.0, True)
    assert drawn_points(figure.axes[1]) == []


# --- both figures ----------------------------------------------------------


@pytest.mark.parametrize("name", ["matrix_figure", "ranking_figure"])
def test_no_text_collides_or_leaves_the_image(
    name: str, request: pytest.FixtureRequest
) -> None:
    figure: Figure = request.getfixturevalue(name)

    assert colliding_texts(figure) == []
    assert clipped_texts(figure) == []
    assert not any(axes.get_title() for axes in figure.axes)


def test_figures_have_the_size_asked_for(
    matrix_figure: Figure, ranking_figure: Figure
) -> None:
    assert tuple(matrix_figure.get_size_inches() * DPI) == MATRIX_SIZE_PX
    assert tuple(ranking_figure.get_size_inches() * DPI) == RANKING_SIZE_PX


def test_saved_figures_are_the_same_bytes_every_time(tmp_path: Path) -> None:
    first = [
        save_png(
            draw_coverage_matrix_figure(hand_matrix(), FAULTS, MATRIX_SIZE_PX),
            tmp_path / "a.png",
        ),
        save_png(
            draw_undetected_figure(hand_slip(), FAULTS, RANKING_SIZE_PX),
            tmp_path / "b.png",
        ),
    ]
    again = [
        save_png(
            draw_coverage_matrix_figure(hand_matrix(), FAULTS, MATRIX_SIZE_PX),
            tmp_path / "c.png",
        ),
        save_png(
            draw_undetected_figure(hand_slip(), FAULTS, RANKING_SIZE_PX),
            tmp_path / "d.png",
        ),
    ]

    for one, other in zip(first, again, strict=True):
        assert one.read_bytes() == other.read_bytes()
    assert first[0].read_bytes() != first[1].read_bytes()
