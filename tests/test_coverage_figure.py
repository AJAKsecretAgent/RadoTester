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
from matplotlib.axis import Axis
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from pydantic import ValidationError

from radotester.coverage.dosimetry import DoseEffect, SilentFault, SlipThrough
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
    interval_text,
    magnitude_text,
)
from radotester.viz.figures_config import FiguresConfig, load_figures_config
from radotester.viz.style import (
    DPI,
    ERROR_SOURCES,
    ErrorSource,
    project_style,
    save_png,
)

MATRIX_SIZE_PX = (1800, 900)
RANKING_SIZE_PX = (1800, 700)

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
    """Return a matrix written by hand: one fault never detected, one at every step."""
    rows = (
        FaultCoverage("tilt", (1.5, None, 0.5, None, None), 1.0, 0.0, 0.0, False),
        FaultCoverage("stale", (None, 1.0, None, 0.25, None), 30.0, 0.0, 0.0, False),
        FaultCoverage("offset", (None, None, 4.0, None, None), 91.0, 3.0, 0.5, False),
        FaultCoverage("shift", (None,) * 5, None, 3.0, 0.88, True),
    )
    return CoverageMatrix(TESTS, INTERVALS_DAYS, 0.95, 80, (0.0,) * 5, rows)


def hand_slip() -> SlipThrough:
    """Return what slips through, written by hand, every loss different."""
    return SlipThrough(
        trial_count=80,
        fault_free=DoseEffect(0.19, 0.01, 0.0, 0),
        faults=(
            SilentFault("tilt", 1.0, False, 0.59, DoseEffect(0.47, 0.07, 0.25, 0)),
            SilentFault("stale", 0.0, False, 0.0, DoseEffect(0.19, 0.01, 0.0, 0)),
            SilentFault("offset", 3.0, False, 0.5, DoseEffect(0.9, 0.12, 1.5, 0)),
            SilentFault("shift", 3.0, True, 0.88, DoseEffect(1.61, 0.01, 3.5, 0)),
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
    assert interval_text(1.0) == "daily, 1 d"
    assert interval_text(30.0) == "monthly, 30 d"
    assert interval_text(91.0) == "quarterly, 91 d"
    assert interval_text(365.0) == "annual, 365 d"
    assert interval_text(7.0) == "every 7 d"


def test_rows_are_grouped_by_source_in_the_order_of_the_sources() -> None:
    assert by_source(FAULTS) == [1, 0, 2, 3]


# --- the coverage matrix ---------------------------------------------------


def test_matrix_has_one_row_per_fault_grouped_by_source(matrix_figure: Figure) -> None:
    axes = matrix_figure.axes[0]

    labels = [label.get_text() for label in axes.get_yticklabels()]
    heights = axes.get_yticks()

    assert labels == [
        "stale path calibration\nup to 1",
        "tool tilt\nup to 2 mrad",
        "tool offset\nup to 4 mm",
        "shift of one imager\nup to 3 mm",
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
        "ball-target\ncheck\ndaily, 1 d",
        "end-to-end\ntest\nmonthly, 30 d",
        "laser\ncoincidence\nquarterly, 91 d",
        "path\nverification\nannual, 365 d",
        "delivery\nQA\nmonthly, 30 d",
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
        cell_name("tilt", "0"): ("1.5 mrad", 0.75),
        cell_name("offset", "2"): ("4 mm", 1.0),
        cell_name("stale", "3"): ("0.25", 0.25),
    }
    for name, (text, fraction) in expected.items():
        assert text_at(matrix_figure, cells[name]) == text
        assert to_hex(cells[name].get_facecolor()) == to_hex(colours(fraction))
        assert not cells[name].get_hatch()
    # A smaller fraction is a darker cell.
    assert sum(colours(0.25)[:3]) < sum(colours(0.75)[:3]) < sum(colours(1.0)[:3])


def test_cell_without_detection_is_hatched_neutral_and_holds_a_dash(
    matrix_figure: Figure,
) -> None:
    cells = marks(matrix_figure)
    missed = [cells[cell_name("shift", str(column))] for column in range(5)]
    missed.append(cells[cell_name("tilt", "1")])

    for cell in missed:
        red, green, blue, _ = cell.get_facecolor()
        assert red == green == blue
        assert cell.get_hatch()
        assert text_at(matrix_figure, cell) == "\N{EN DASH}"


def test_last_column_gives_the_days_to_detection_at_the_largest_magnitude(
    matrix_figure: Figure,
) -> None:
    cells = marks(matrix_figure)
    times = {
        key: cells[cell_name(key, "time_to_detection")]
        for key in ("tilt", "stale", "offset", "shift")
    }

    assert text_at(matrix_figure, times["tilt"]) == "1"
    assert text_at(matrix_figure, times["stale"]) == "30"
    assert text_at(matrix_figure, times["offset"]) == "91"
    assert text_at(matrix_figure, times["shift"]) == "\N{EN DASH}"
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


def test_matrix_key_names_the_sources_shown_and_the_hatched_cell(
    matrix_figure: Figure,
) -> None:
    (legend,) = matrix_figure.legends

    assert [text.get_text() for text in legend.get_texts()] == [
        "joint encoder offset",
        "tool offset and tilt",
        "camera shift",
        "not detected within the fault's range",
    ]


def test_colour_scale_states_the_detection_level_and_the_trials(
    matrix_figure: Figure,
) -> None:
    scale = matrix_figure.axes[1]

    label = scale.get_ylabel()
    assert "at least 95 % of 80 simulated trials" in label
    assert "fraction of the fault's largest magnitude" in label
    assert scale.get_ylim() == (0.0, 1.0)


def test_matrix_rejects_faults_that_are_not_its_rows() -> None:
    with pytest.raises(ValueError, match="not those of the rows"):
        draw_coverage_matrix_figure(hand_matrix(), FAULTS[::-1], MATRIX_SIZE_PX)


# --- the ranking -----------------------------------------------------------


def test_ranking_has_one_bar_per_fault_from_the_largest_loss_down(
    ranking_figure: Figure,
) -> None:
    axes = ranking_figure.axes[0]
    bars = marks(ranking_figure)

    labels = [label.get_text() for label in axes.get_yticklabels()]

    assert labels == [
        "shift of one imager",
        "tool offset",
        "tool tilt",
        "stale path calibration",
    ]
    low, high = axes.get_ylim()
    assert low > high
    assert [bars[key].get_width() for key in ("shift", "offset", "tilt", "stale")] == [
        3.5,
        1.5,
        0.25,
        0.0,
    ]
    assert [
        bars[key].get_y() for key in ("shift", "offset", "tilt", "stale")
    ] == sorted(bar.get_y() for bar in bars.values())


def test_bars_take_the_colour_of_their_source_and_a_hatch_if_never_detected(
    ranking_figure: Figure,
) -> None:
    bars = marks(ranking_figure)

    for item in FAULTS:
        assert (
            to_hex(bars[item.key].get_facecolor()) == ERROR_SOURCES[item.source].colour
        )
    assert bars["shift"].get_hatch()
    assert not any(bars[key].get_hatch() for key in ("tilt", "stale", "offset"))


def test_each_bar_states_its_magnitude_its_dose_effect_and_its_best_test(
    ranking_figure: Figure,
) -> None:
    written = [text.get_text() for text in ranking_figure.axes[0].texts]

    assert written == [
        "3 mm:  shift 1.61 mm,  blur +0.01 mm,  best test fails in 88 %",
        "3 mm:  shift 0.90 mm,  blur +0.12 mm,  best test fails in 50 %",
        "1 mrad:  shift 0.47 mm,  blur +0.07 mm,  best test fails in 59 %",
        "no silent step: the smallest step tried is detected",
    ]


def test_ranking_names_its_axis_its_unit_and_the_fault_free_machine(
    ranking_figure: Figure,
) -> None:
    label = ranking_figure.axes[0].get_xlabel()
    keys = [
        text.get_text()
        for legend in ranking_figure.legends
        for text in legend.get_texts()
    ]

    assert label.startswith("loss of target coverage")
    assert "percentage points" in label
    assert "mean of 80 simulated deliveries" in label
    assert any("loss 0.00 points, shift 0.19 mm, blur +0.01 mm" in key for key in keys)
    assert any(key.startswith("no test detects the fault") for key in keys)
    assert {"joint encoder offset", "tool offset and tilt", "camera shift"} <= set(keys)


def test_ranking_rejects_faults_that_are_not_its_bars() -> None:
    with pytest.raises(ValueError, match="not those of the ranking"):
        draw_undetected_figure(hand_slip(), FAULTS[:3], RANKING_SIZE_PX)


def test_ranking_of_faults_without_any_loss_can_be_drawn() -> None:
    harmless = SlipThrough(
        trial_count=2,
        fault_free=DoseEffect(0.1, 0.0, 0.0, 0),
        faults=tuple(
            SilentFault(item.key, 0.0, False, 0.0, DoseEffect(0.1, 0.0, 0.0, 0))
            for item in FAULTS
        ),
    )

    figure = draw_undetected_figure(harmless, FAULTS, RANKING_SIZE_PX)

    low, high = figure.axes[0].get_xlim()
    assert (low, high > 0.0) == (0.0, True)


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
