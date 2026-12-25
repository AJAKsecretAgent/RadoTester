"""The two figures of the error budget, and their sections of the figure file.

Lengths in mm, image sizes in px. The figures are drawn from data written by
hand, so that no simulation runs here. Every comparison states its absolute
tolerance and switches the relative one off.
"""

import itertools
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pytest
import yaml
from matplotlib.axis import Axis
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex
from matplotlib.container import BarContainer
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from pydantic import ValidationError

from radotester.montecarlo.e2e import RssComparison, RunSettings, summarize_totals
from radotester.montecarlo.sensitivity import (
    BudgetStudy,
    SobolIndices,
    SourceSensitivity,
)
from radotester.viz.budget_figure import (
    bar_name,
    comparison_statement,
    draw_budget_figure,
    draw_histogram_figure,
)
from radotester.viz.figures_config import (
    E2EHistogramFigureConfig,
    FiguresConfig,
    histogram_run_settings,
    load_figures_config,
    study_settings,
)
from radotester.viz.style import ERROR_SOURCES, ErrorSource, project_style, save_png

# Round-off of sums and products of a few numbers of order one.
ROUND_OFF = 1e-12

SOURCES = tuple(ErrorSource)

# The registry restated by hand: the colour of each error source.
EXPECTED_COLOURS = {
    "encoder_offset": "#e69f00",
    "link_geometry": "#cc79a7",
    "tool_pose": "#56b4e9",
    "camera_tilt": "#d55e00",
    "camera_shift": "#0072b2",
    "detector_noise": "#009e73",
    "registration_noise": "#000000",
}

# Hand-written indices, every value different from the others.
OFFSET_FIRST = np.array([0.10, 0.02, 0.16, 0.01, 0.07, 0.00, 0.03])
OFFSET_TOTAL = np.array([0.35, 0.08, 0.51, 0.31, 0.38, 0.04, 0.05])
PENUMBRA_FIRST = np.array([0.06, 0.03, 0.28, -0.02, 0.04, 0.01, 0.05])
PENUMBRA_TOTAL = np.array([0.27, 0.09, 0.76, 0.24, 0.26, 0.02, 0.11])
FIRST_CONF = np.array([0.08, 0.04, 0.09, 0.07, 0.06, 0.01, 0.02])
TOTAL_CONF = np.array([0.05, 0.015, 0.085, 0.045, 0.055, 0.005, 0.025])

# Hand-written offsets of five deliveries: one of them above the tolerance.
TOTALS_MM = np.array([0.1, 0.2, 0.3, 0.4, 1.0])
TOLERANCE_MM = 0.95


def hand_study() -> BudgetStudy:
    """Return a study written by hand, of 123 deliveries and 45 samples."""
    sensitivity = SourceSensitivity(
        sources=SOURCES,
        evaluation_count=123,
        confidence_level=0.9,
        offset=SobolIndices(OFFSET_FIRST, FIRST_CONF, OFFSET_TOTAL, TOTAL_CONF),
        penumbra=SobolIndices(PENUMBRA_FIRST, FIRST_CONF, PENUMBRA_TOTAL, TOTAL_CONF),
    )
    comparison = RssComparison(
        sample_count=45,
        sources=SOURCES,
        source_rms_mm=np.array([0.3, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0]),
        full_rms_mm=0.5125,
    )
    return BudgetStudy(sensitivity, comparison)


def histogram_config(
    size_px: tuple[int, int] = (1800, 800),
) -> E2EHistogramFigureConfig:
    return E2EHistogramFigureConfig(
        sample_count=5, bin_width_mm=0.1, worker_count=1, chunk_size=1, size_px=size_px
    )


def hand_histogram(size_px: tuple[int, int] = (1800, 800)) -> Figure:
    summary = summarize_totals(TOTALS_MM, TOLERANCE_MM)
    return draw_histogram_figure(TOTALS_MM, summary, histogram_config(size_px))


def bars_by_name(figure: Figure, panel: int) -> dict[str, Rectangle]:
    """Return the bars of one panel by the name each was drawn under."""
    return {
        str(patch.get_gid()): patch
        for patch in figure.axes[panel].patches
        if isinstance(patch, Rectangle) and patch.get_gid()
    }


def shown_tick_labels(axis: Axis) -> list[Text]:
    """Return the labels of the ticks of one drawn axis that lie within its view."""
    low, high = sorted(axis.get_view_interval())
    return [
        tick.label1 for tick in axis.get_major_ticks() if low <= tick.get_loc() <= high
    ]


def all_texts(figure: Figure) -> list[Text]:
    """Return every shown text: titles, labels, ticks, keys and figure texts."""
    texts: list[Text] = list(figure.texts)
    for axes in figure.axes:
        texts += [axes.title, axes.xaxis.label, axes.yaxis.label]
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


@pytest.fixture(scope="module")
def figures(config_dir: Path) -> FiguresConfig:
    return load_figures_config(config_dir / "figures.yaml")


@pytest.fixture
def figures_yaml(config_dir: Path) -> dict[str, Any]:
    with (config_dir / "figures.yaml").open(encoding="utf-8") as stream:
        loaded: dict[str, Any] = yaml.safe_load(stream)
    return loaded


@pytest.fixture(scope="module")
def budget_figure() -> Figure:
    return draw_budget_figure(hand_study(), (1800, 900))


@pytest.fixture(scope="module")
def histogram() -> Figure:
    return hand_histogram()


# --- configuration ---------------------------------------------------------


def test_shipped_sections_load_with_the_intended_counts(figures: FiguresConfig) -> None:
    assert figures.error_budget.base_sample_count == 512
    assert figures.error_budget.comparison_sample_count >= 100
    assert figures.e2e_histogram.sample_count == 4000
    assert figures.error_budget.size_px[0] == 1800
    assert figures.e2e_histogram.size_px[0] == 1800


def test_study_settings_carry_the_configuration_over(
    figures_yaml: dict[str, Any],
) -> None:
    figures_yaml["error_budget"] |= {
        "base_sample_count": 64,
        "resample_count": 31,
        "confidence_level": 0.8,
        "comparison_sample_count": 17,
        "worker_count": 3,
        "chunk_size": 9,
    }

    settings = study_settings(FiguresConfig.model_validate(figures_yaml).error_budget)

    assert settings.sobol.base_sample_count == 64
    assert settings.sobol.resample_count == 31
    assert settings.sobol.confidence_level == 0.8
    assert settings.comparison_sample_count == 17
    assert settings.run == RunSettings(worker_count=3, chunk_size=9)


def test_histogram_run_settings_carry_the_configuration_over(
    figures_yaml: dict[str, Any],
) -> None:
    figures_yaml["e2e_histogram"] |= {"worker_count": 2, "chunk_size": 7}

    config = FiguresConfig.model_validate(figures_yaml).e2e_histogram

    assert histogram_run_settings(config) == RunSettings(worker_count=2, chunk_size=7)


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("error_budget", "base_sample_count", 0),
        ("error_budget", "base_sample_count", 500),
        ("error_budget", "base_sample_count", 2.5),
        ("error_budget", "resample_count", 0),
        ("error_budget", "confidence_level", 0.0),
        ("error_budget", "confidence_level", 1.0),
        ("error_budget", "confidence_level", float("nan")),
        ("error_budget", "comparison_sample_count", 0),
        ("error_budget", "worker_count", 0),
        ("error_budget", "chunk_size", -1),
        ("error_budget", "size_px", [1800]),
        ("e2e_histogram", "sample_count", 1),
        ("e2e_histogram", "sample_count", 10.5),
        ("e2e_histogram", "bin_width_mm", 0.0),
        ("e2e_histogram", "bin_width_mm", float("inf")),
        ("e2e_histogram", "worker_count", 0),
        ("e2e_histogram", "chunk_size", 0),
        ("e2e_histogram", "size_px", [0, 800]),
    ],
)
def test_invalid_setting_is_rejected(
    figures_yaml: dict[str, Any], section: str, field: str, value: object
) -> None:
    figures_yaml[section][field] = value

    with pytest.raises(ValidationError, match=field):
        FiguresConfig.model_validate(figures_yaml)


@pytest.mark.parametrize("section", ["error_budget", "e2e_histogram"])
def test_missing_section_and_unknown_setting_are_rejected(
    figures_yaml: dict[str, Any], section: str
) -> None:
    with pytest.raises(ValidationError, match="sample_count_typo"):
        FiguresConfig.model_validate(
            figures_yaml | {section: figures_yaml[section] | {"sample_count_typo": 1}}
        )
    del figures_yaml[section]
    with pytest.raises(ValidationError, match=section):
        FiguresConfig.model_validate(figures_yaml)


# --- the error budget figure -----------------------------------------------


def test_budget_figure_has_two_panels_sharing_the_axis_of_sources(
    budget_figure: Figure,
) -> None:
    offset_axes, penumbra_axes = budget_figure.axes

    assert offset_axes.get_shared_y_axes().joined(offset_axes, penumbra_axes)
    assert "offset (mm)" in offset_axes.get_title(loc="left")
    assert "Blur" in penumbra_axes.get_title(loc="left")
    assert penumbra_axes.get_title(loc="left").endswith("(mm)")
    for axes in budget_figure.axes:
        assert axes.get_xlabel().startswith("Sobol index")
        assert "90 % interval" in axes.get_xlabel()


def test_budget_figure_names_every_source_once_from_the_top(
    budget_figure: Figure,
) -> None:
    axes = budget_figure.axes[0]
    labels = [tick.get_text() for tick in axes.get_yticklabels()]
    low, high = axes.get_ylim()

    assert labels == [ERROR_SOURCES[source].label for source in SOURCES]
    assert labels[0] == "joint encoder offset"
    # The axis runs downward, so the first source is on top.
    assert low > high


@pytest.mark.parametrize(
    ("panel", "first", "total"),
    [(0, OFFSET_FIRST, OFFSET_TOTAL), (1, PENUMBRA_FIRST, PENUMBRA_TOTAL)],
)
def test_bars_show_the_indices_of_their_panel(
    budget_figure: Figure, panel: int, first: np.ndarray, total: np.ndarray
) -> None:
    bars = bars_by_name(budget_figure, panel)

    assert len(bars) == 2 * len(SOURCES)
    for index, source in enumerate(SOURCES):
        solid = bars[bar_name(source, "first")]
        pale = bars[bar_name(source, "total")]
        assert solid.get_width() == pytest.approx(first[index], rel=0.0, abs=ROUND_OFF)
        assert pale.get_width() == pytest.approx(total[index], rel=0.0, abs=ROUND_OFF)
        # Both bars of a source lie on its row, the first-order one above.
        centre = solid.get_y() + solid.get_height()
        assert centre == pytest.approx(index, rel=0.0, abs=ROUND_OFF)
        assert pale.get_y() == pytest.approx(centre, rel=0.0, abs=ROUND_OFF)


@pytest.mark.parametrize("panel", [0, 1])
def test_bars_have_the_colour_of_their_source_and_differ_by_hatch_and_lightness(
    budget_figure: Figure, panel: int
) -> None:
    bars = bars_by_name(budget_figure, panel)

    for source in SOURCES:
        solid = bars[bar_name(source, "first")]
        pale = bars[bar_name(source, "total")]
        for bar in (solid, pale):
            assert to_hex(bar.get_facecolor()) == EXPECTED_COLOURS[source.value]
            assert to_hex(bar.get_facecolor()) == ERROR_SOURCES[source].colour
        assert solid.get_hatch() is None
        assert pale.get_hatch()
        assert solid.get_facecolor()[3] == 1.0
        assert pale.get_facecolor()[3] < 0.6


def test_confidence_intervals_are_drawn_as_error_bars(budget_figure: Figure) -> None:
    for axes, first, total in (
        (budget_figure.axes[0], OFFSET_FIRST, OFFSET_TOTAL),
        (budget_figure.axes[1], PENUMBRA_FIRST, PENUMBRA_TOTAL),
    ):
        first_bars, total_bars = (
            container
            for container in axes.containers
            if isinstance(container, BarContainer)
        )
        for container, values, half_widths in (
            (first_bars, first, FIRST_CONF),
            (total_bars, total, TOTAL_CONF),
        ):
            (segments,) = container.errorbar.lines[2]
            ends = np.array([segment[:, 0] for segment in segments.get_segments()])
            np.testing.assert_allclose(
                ends[:, 0], values - half_widths, rtol=0.0, atol=ROUND_OFF
            )
            np.testing.assert_allclose(
                ends[:, 1], values + half_widths, rtol=0.0, atol=ROUND_OFF
            )


def test_key_tells_the_two_indices_apart_in_a_neutral_ink(
    budget_figure: Figure,
) -> None:
    (key,) = budget_figure.legends
    solid, pale = key.get_patches()

    assert [text.get_text() for text in key.get_texts()] == [
        "first order: the source on its own",
        "total order: with its interactions",
    ]
    assert to_hex(solid.get_facecolor()) == to_hex(pale.get_facecolor())
    assert to_hex(solid.get_facecolor()) not in EXPECTED_COLOURS.values()
    assert solid.get_hatch() is None
    assert pale.get_hatch()


def test_statement_compares_the_root_sum_of_squares_with_all_together(
    budget_figure: Figure,
) -> None:
    statement = comparison_statement(hand_study().comparison)

    # Sources alone at 0.3 and 0.4 mm: a root sum of squares of 0.5 mm.
    assert "45 simulated deliveries" in statement
    assert "0.512 mm with all sources together" in statement
    assert "0.500 mm as the root sum of squares" in statement
    assert statement in [text.get_text() for text in all_texts(budget_figure)]


def test_budget_figure_has_the_requested_size() -> None:
    figure = draw_budget_figure(hand_study(), (1500, 700))

    assert figure.canvas.get_width_height() == (1500, 700)
    assert isinstance(figure.canvas, FigureCanvasAgg)
    assert not hasattr(figure, "number")
    assert figure.dpi == 200


# --- the histogram ---------------------------------------------------------


def test_histogram_counts_every_delivery_in_bins_of_the_configured_width(
    histogram: Figure,
) -> None:
    (axes,) = histogram.axes
    bars = [patch for patch in axes.patches if isinstance(patch, Rectangle)]

    assert sum(bar.get_height() for bar in bars) == len(TOTALS_MM)
    for bar in bars:
        assert bar.get_width() == pytest.approx(0.1, rel=0.0, abs=ROUND_OFF)
    assert bars[0].get_x() == pytest.approx(0.0, rel=0.0, abs=ROUND_OFF)
    # The bins reach past the largest offset and past the tolerance.
    assert bars[-1].get_x() + bars[-1].get_width() > 1.0
    assert to_hex(bars[0].get_facecolor()) not in EXPECTED_COLOURS.values()


def test_histogram_axes_are_labelled_with_units(histogram: Figure) -> None:
    (axes,) = histogram.axes

    assert axes.get_xlabel() == "total end-to-end offset (mm)"
    assert axes.get_ylabel() == "simulated deliveries"
    assert "5 deliveries" in axes.get_title(loc="left")
    assert axes.get_xlim()[0] == 0.0


def test_histogram_marks_the_mean_the_percentile_and_the_tolerance(
    histogram: Figure,
) -> None:
    (axes,) = histogram.axes
    lines = {str(line.get_gid()): line for line in axes.get_lines()}

    assert set(lines) == {"mean", "upper_percentile", "tolerance"}
    positions = {name: line.get_xdata()[0] for name, line in lines.items()}
    # Hand values: mean 0.4; the 95th percentile lies 0.8 of the way from
    # 0.4 to 1.0.
    assert positions["mean"] == pytest.approx(0.4, rel=0.0, abs=ROUND_OFF)
    assert positions["upper_percentile"] == pytest.approx(0.88, rel=0.0, abs=ROUND_OFF)
    assert positions["tolerance"] == TOLERANCE_MM
    assert lines["tolerance"].get_linestyle() == "-"
    assert len({line.get_linestyle() for line in lines.values()}) == 3


def test_histogram_key_states_the_values_and_the_fraction_above(
    histogram: Figure,
) -> None:
    (key,) = histogram.legends

    assert [text.get_text() for text in key.get_texts()] == [
        "mean 0.40 mm",
        "95th percentile 0.88 mm",
        "tolerance 0.95 mm: 20.0 % of deliveries above it",
    ]


def test_histogram_has_the_requested_size() -> None:
    figure = hand_histogram((1200, 600))

    assert figure.canvas.get_width_height() == (1200, 600)
    assert isinstance(figure.canvas, FigureCanvasAgg)
    assert not hasattr(figure, "number")


# --- both ------------------------------------------------------------------


def test_no_text_collides_or_leaves_the_image_at_the_shipped_sizes(
    figures: FiguresConfig,
) -> None:
    drawn = [
        (draw_budget_figure(hand_study(), figures.error_budget.size_px), 20),
        (hand_histogram(figures.e2e_histogram.size_px), 10),
    ]

    for figure, fewest_texts in drawn:
        width_px, height_px = figure.canvas.get_width_height()
        boxes = text_boxes(figure)
        assert len(boxes) > fewest_texts
        assert colliding_texts(figure) == []
        for content, box in boxes:
            assert box.x0 >= 0.0, content
            assert box.y0 >= 0.0, content
            assert box.x1 <= width_px, content
            assert box.y1 <= height_px, content


def test_collision_check_sees_the_text_of_a_cramped_figure() -> None:
    assert colliding_texts(draw_budget_figure(hand_study(), (700, 300))) != []


def test_drawing_leaves_the_global_settings_alone() -> None:
    before = matplotlib.rcParams.copy()

    draw_budget_figure(hand_study(), (1800, 900))
    hand_histogram()

    assert matplotlib.rcParams.copy() == before


def test_figures_drawn_twice_from_the_same_data_save_identically(
    tmp_path: Path,
) -> None:
    study = hand_study()
    budget_bytes = save_png(
        draw_budget_figure(study, (1800, 900)), tmp_path / "budget.png"
    ).read_bytes()
    histogram_bytes = save_png(
        hand_histogram(), tmp_path / "histogram.png"
    ).read_bytes()

    again = save_png(draw_budget_figure(study, (1800, 900)), tmp_path / "again.png")
    assert again.read_bytes() == budget_bytes
    assert (
        save_png(hand_histogram(), tmp_path / "histogram_again.png").read_bytes()
        == histogram_bytes
    )


def test_saved_budget_figure_changes_with_its_data(tmp_path: Path) -> None:
    study = hand_study()
    sensitivity = study.sensitivity
    changed = BudgetStudy(
        SourceSensitivity(
            sources=sensitivity.sources,
            evaluation_count=sensitivity.evaluation_count,
            confidence_level=sensitivity.confidence_level,
            offset=sensitivity.penumbra,
            penumbra=sensitivity.offset,
        ),
        study.comparison,
    )

    first = save_png(draw_budget_figure(study, (1800, 900)), tmp_path / "first.png")
    second = save_png(draw_budget_figure(changed, (1800, 900)), tmp_path / "second.png")

    assert first.read_bytes() != second.read_bytes()


def test_saved_figures_do_not_depend_on_the_users_settings(tmp_path: Path) -> None:
    plain = save_png(hand_histogram(), tmp_path / "plain.png").read_bytes()
    user = {"font.size": 20.0, "savefig.dpi": 50, "lines.linestyle": ":"}

    with matplotlib.rc_context(user):
        configured = save_png(hand_histogram(), tmp_path / "configured.png")

    assert configured.read_bytes() == plain
