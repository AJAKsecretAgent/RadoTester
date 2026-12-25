"""The two figures of the fault classifier, and their section of the figure file.

Image sizes in px. The figures are drawn from a study written by hand, so
that nothing is simulated or fitted here. Every comparison states its
absolute tolerance and switches the relative one off.
"""

import itertools
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from pydantic import ValidationError
from sklearn.pipeline import make_pipeline

from radotester.diagnose.answers import Abstention, ModelAnswers
from radotester.diagnose.evaluate import (
    Calibration,
    GroupRule,
    Proportion,
    proportion,
)
from radotester.diagnose.model import Diagnoser, FittedModel
from radotester.diagnose.study import (
    DiagnosisStudy,
    HeldOutScores,
    ModelScore,
    NodeCurve,
    Selection,
)
from radotester.errors.sources import ErrorSource
from radotester.viz.diagnosis_figure import (
    CHANCE_NAME,
    CLASS_NAME,
    EVEN_NAME,
    GROUP_LINE_NAME,
    GROUP_NAME,
    RANDOM_NAME,
    RANKED_NAME,
    confusion_caption,
    display_order,
    draw_confusion_figure,
    draw_nodes_figure,
)
from radotester.viz.figures_config import (
    DiagnosisFigureConfig,
    FiguresConfig,
    load_figures_config,
)
from radotester.viz.style import DPI, ERROR_SOURCES, project_style, save_png

# Round-off of sums and products of a few numbers of order one.
ROUND_OFF = 1e-12

LEVEL = 0.95
EDGES = (0.2, 0.6, 1.0)

KEYS = ("no_fault", "joint", "shift_both", "tool", "bias")
LABELS = ("no fault", "encoder offset", "shift of both imagers", "tool", "bias")
SOURCES = (
    None,
    ErrorSource.ENCODER_OFFSET,
    ErrorSource.CAMERA_SHIFT,
    ErrorSource.TOOL_POSE,
    ErrorSource.REGISTRATION_NOISE,
)
GROUPS = ((0,), (1,), (2, 4), (3,))

# Hand-written confusion matrix of 20 samples per class, in class order.
CONFUSION = np.array(
    [
        [19.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 20.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 12.0, 0.0, 8.0],
        [2.0, 0.0, 0.0, 18.0, 0.0],
        [0.0, 0.0, 9.0, 0.0, 11.0],
    ]
)


def share(successes: int, total: int) -> Proportion:
    return proportion(successes, total, LEVEL)


def hand_study() -> DiagnosisStudy:
    """Return a study of five classes written by hand: 80 of 100 right."""
    score = ModelScore(share(80, 100), 0.8, share(95, 100))
    model = FittedModel(make_pipeline(), np.arange(4), len(KEYS))
    full = share(80, 100)
    curve = NodeCurve(
        (1, 4, 140),
        (share(40, 100), share(75, 100), full),
        (share(45, 100), share(70, 100), full),
        (share(42, 100), share(72, 100), full),
        (0.40, 0.70, 0.80),
        (0.44, 0.74, 0.80),
        0.2,
    )
    bins = np.linspace(0.05, 0.95, 10)
    abstention = Abstention(0.6, share(90, 100), share(88, 90))
    answers = ModelAnswers(
        accuracy=share(80, 100),
        group_accuracy=share(97, 100),
        abstention=abstention,
        unanswered=tuple(share(2, 20) for _ in KEYS),
        no_fault_calls=share(19, 21),
        no_fault_answers=share(18, 19),
        right_member=(share(23, 40),),
        epochs=12,
    )
    return DiagnosisStudy(
        diagnoser=Diagnoser(model, KEYS, LABELS, GROUPS, 0.6),
        class_sources=SOURCES,
        set_sizes=(300, 100, 100),
        selection=Selection((0.7, 0.8), 0.8, 0.75),
        scores=HeldOutScores(score, score, score, score, score),
        logistic_iterations=(30, 90),
        confusion=CONFUSION,
        recall=tuple(share(int(CONFUSION[k, k]), 20) for k in range(5)),
        precision=tuple(share(int(CONFUSION[k, k]), 20) for k in range(5)),
        group_accuracy=share(97, 100),
        equivalences=(),
        controls=(),
        group_rule=GroupRule((), None, 0.0),
        probes=(),
        abstention=abstention,
        validation_abstention=abstention,
        answers=answers,
        by_fraction=(share(24, 40), share(37, 40)),
        by_fraction_group=(share(36, 40), share(40, 40)),
        node_curve=curve,
        ranked_nodes=tuple(range(140)),
        calibration=Calibration(0.03, bins, bins, np.full(10, 10.0)),
    )


@pytest.fixture(scope="module")
def figures(config_dir: Path) -> FiguresConfig:
    return load_figures_config(config_dir / "figures.yaml")


@pytest.fixture(scope="module")
def confusion(figures: FiguresConfig) -> Figure:
    return draw_confusion_figure(hand_study(), figures.diagnosis)


@pytest.fixture(scope="module")
def nodes(figures: FiguresConfig) -> Figure:
    return draw_nodes_figure(hand_study(), EDGES, figures.diagnosis.nodes_size_px)


def cell_texts(figure: Figure) -> dict[tuple[int, int], str]:
    """Return the words written in the cells of the matrix, by (row, column)."""
    (axes,) = figure.axes
    return {
        (round(text.get_position()[1]), round(text.get_position()[0])): text.get_text()
        for text in axes.texts
    }


def line_values(figure: Figure, panel: int, name: str) -> list[float]:
    """Return the heights of the line drawn under ``name`` in a panel."""
    (line,) = [line for line in figure.axes[panel].lines if line.get_gid() == name]
    return [float(value) for value in line.get_ydata()]


def visible_texts(figure: Figure) -> list[Text]:
    """Return every non-empty visible text of the figure."""
    return [
        text
        for text in figure.findobj(Text)
        if text.get_visible() and text.get_text().strip()
    ]


# --- The section of the figure file -----------------------------------------------


def test_shipped_section_loads_with_the_intended_sizes(figures: FiguresConfig) -> None:
    assert figures.diagnosis.confusion_size_px == (1800, 1640)
    assert figures.diagnosis.nodes_size_px == (1800, 840)
    assert figures.diagnosis.min_cell_percent == 0.5


@pytest.mark.parametrize(
    ("field", "value"),
    [("confusion_size_px", [0, 100]), ("min_cell_percent", 0.0), ("unknown", 1)],
)
def test_invalid_setting_is_rejected(
    figures: FiguresConfig, field: str, value: object
) -> None:
    raw = figures.diagnosis.model_dump()
    raw[field] = value

    with pytest.raises(ValidationError):
        DiagnosisFigureConfig.model_validate(raw)


# --- The confusion matrix ---------------------------------------------------------


def test_classes_of_a_group_are_drawn_next_to_each_other() -> None:
    assert display_order(GROUPS) == (0, 1, 2, 4, 3)
    assert display_order(((0,), (1,), (2,))) == (0, 1, 2)


def test_matrix_names_every_class_on_both_axes_in_display_order(
    confusion: Figure,
) -> None:
    (axes,) = confusion.axes
    expected = [LABELS[k] for k in (0, 1, 2, 4, 3)]

    assert [tick.get_text() for tick in axes.get_yticklabels()] == expected
    assert [tick.get_text() for tick in axes.get_xticklabels()] == expected
    assert axes.get_ylabel() == "true fault"
    assert "named by the network" in axes.get_xlabel()
    assert "%" in axes.get_xlabel()
    assert axes.get_title() == ""


def test_cells_hold_the_share_of_their_row_in_per_cent(confusion: Figure) -> None:
    texts = cell_texts(confusion)
    (axes,) = confusion.axes
    (image,) = axes.images

    # Display rows 2 and 3 are classes 2 and 4, the group; row 4 is class 3.
    assert texts[(0, 0)] == "95"
    assert texts[(0, 4)] == "5"
    assert texts[(2, 2)] == "60"
    assert texts[(2, 3)] == "40"
    assert texts[(3, 2)] == "45"
    assert texts[(4, 0)] == "10"
    assert (1, 0) not in texts
    assert len(texts) == 9
    assert image.get_array()[2, 3] == pytest.approx(0.4, rel=0.0, abs=ROUND_OFF)
    assert image.get_clim() == (0.0, 1.0)


def test_share_below_the_configured_level_is_not_written(
    figures: FiguresConfig,
) -> None:
    config = figures.diagnosis.model_copy(update={"min_cell_percent": 50.0})

    texts = cell_texts(draw_confusion_figure(hand_study(), config))

    assert sorted(texts.values()) == ["100", "55", "60", "90", "95"]


def test_number_on_a_dark_cell_is_written_in_the_colour_of_the_surface(
    confusion: Figure,
) -> None:
    (axes,) = confusion.axes
    colours = {text.get_text(): to_hex(text.get_color()) for text in axes.texts}

    assert colours["95"] == "#ffffff"
    assert colours["40"] == "#191919"


def test_each_group_of_several_classes_is_outlined_once(confusion: Figure) -> None:
    (axes,) = confusion.axes

    outlines = [patch for patch in axes.patches if patch.get_gid() == GROUP_NAME]

    assert len(outlines) == 1
    (outline,) = outlines
    assert isinstance(outline, Rectangle)
    assert outline.get_xy() == (1.5, 1.5)
    assert (outline.get_width(), outline.get_height()) == (2, 2)
    assert not outline.get_fill()


def test_strip_gives_each_class_the_colour_of_its_error_source(
    confusion: Figure,
) -> None:
    (axes,) = confusion.axes
    strip = {
        patch.get_gid(): to_hex(patch.get_facecolor())
        for patch in axes.patches
        if str(patch.get_gid()).startswith("source:")
    }

    assert strip == {
        "source:no_fault": "#ffffff",
        "source:joint": "#e69f00",
        "source:shift_both": "#0072b2",
        "source:tool": "#56b4e9",
        "source:bias": "#000000",
    }


def test_key_names_the_error_sources_that_have_a_class(confusion: Figure) -> None:
    (legend,) = confusion.legends

    assert [text.get_text() for text in legend.get_texts()] == [
        ERROR_SOURCES[source].label for source in ERROR_SOURCES if source in SOURCES
    ]


def test_caption_states_both_accuracies_with_their_intervals(
    confusion: Figure,
) -> None:
    caption = confusion_caption(hand_study())
    low, high = share(80, 100).low, share(80, 100).high

    assert "100 simulated test surveys" in caption
    assert f"80.0 % [{100 * low:.1f} to {100 * high:.1f}]" in caption
    assert "97.0 % [" in caption
    assert "95 % intervals" in caption
    assert caption in [text.get_text() for text in visible_texts(confusion)]


# --- Accuracy against nodes and fault size ----------------------------------------


def test_node_panel_draws_one_line_per_way_of_choosing_nodes(nodes: Figure) -> None:
    assert line_values(nodes, 0, EVEN_NAME) == pytest.approx([40.0, 75.0, 80.0])
    assert line_values(nodes, 0, RANKED_NAME) == pytest.approx([45.0, 70.0, 80.0])
    assert line_values(nodes, 0, RANDOM_NAME) == pytest.approx([42.0, 72.0, 80.0])
    (line,) = [line for line in nodes.axes[0].lines if line.get_gid() == EVEN_NAME]
    assert list(line.get_xdata()) == [1.0, 4.0, 140.0]


def test_node_panel_marks_the_chance_level(nodes: Figure) -> None:
    (chance,) = [line for line in nodes.axes[0].lines if line.get_gid() == CHANCE_NAME]

    assert list(chance.get_ydata()) == pytest.approx([20.0, 20.0])
    assert chance.get_label() == "chance: 20.0 %"


def test_each_line_has_a_band_between_the_ends_of_its_intervals(nodes: Figure) -> None:
    bands = {
        collection.get_gid(): collection
        for axes in nodes.axes
        for collection in axes.collections
    }
    value = share(40, 100)

    assert set(bands) == {
        f"band:{name}"
        for name in (EVEN_NAME, RANKED_NAME, RANDOM_NAME, CLASS_NAME, GROUP_LINE_NAME)
    }
    heights = bands[f"band:{EVEN_NAME}"].get_paths()[0].vertices[:, 1]
    assert heights.min() == pytest.approx(100 * value.low, rel=0.0, abs=1e-9)
    assert np.any(np.isclose(heights, 100 * value.high, rtol=0.0, atol=1e-9))


def test_size_panel_puts_each_bin_at_its_middle(nodes: Figure) -> None:
    (line,) = [line for line in nodes.axes[1].lines if line.get_gid() == CLASS_NAME]

    assert list(line.get_xdata()) == pytest.approx([40.0, 80.0])
    assert line_values(nodes, 1, CLASS_NAME) == pytest.approx([60.0, 92.5])
    assert line_values(nodes, 1, GROUP_LINE_NAME) == pytest.approx([90.0, 100.0])


def test_axes_of_the_nodes_figure_are_labelled_with_units(nodes: Figure) -> None:
    node_axes, size_axes = nodes.axes

    assert node_axes.get_xlabel() == "nodes measured (of 140)"
    assert "(%)" in node_axes.get_ylabel()
    assert "(%" in size_axes.get_xlabel()
    assert "(%)" in size_axes.get_ylabel()
    assert node_axes.get_ylim() == (0.0, 100.0)
    assert [tick.get_text() for tick in node_axes.get_xticklabels()] == [
        "1",
        "4",
        "140",
    ]
    assert node_axes.get_title() == size_axes.get_title() == ""


# --- Both figures -----------------------------------------------------------------


def test_figures_have_the_requested_sizes(
    confusion: Figure, nodes: Figure, figures: FiguresConfig
) -> None:
    for figure, size_px in (
        (confusion, figures.diagnosis.confusion_size_px),
        (nodes, figures.diagnosis.nodes_size_px),
    ):
        width, height = figure.get_size_inches() * DPI
        assert (round(width), round(height)) == size_px


def test_no_text_collides_or_leaves_the_image(confusion: Figure, nodes: Figure) -> None:
    for figure in (confusion, nodes):
        with project_style():
            renderer = figure.canvas.get_renderer()
            boxes = [text.get_window_extent(renderer) for text in visible_texts(figure)]
        width, height = figure.canvas.get_width_height()
        for box in boxes:
            assert box.x0 >= 0.0
            assert box.y0 >= 0.0
            assert box.x1 <= width
            assert box.y1 <= height
        for first, second in itertools.combinations(boxes, 2):
            assert not first.overlaps(second)


def test_drawing_leaves_the_global_settings_alone(figures: FiguresConfig) -> None:
    before = dict(matplotlib.rcParams)

    draw_confusion_figure(hand_study(), figures.diagnosis)
    draw_nodes_figure(hand_study(), EDGES, figures.diagnosis.nodes_size_px)

    assert dict(matplotlib.rcParams) == before


def test_figures_drawn_twice_from_the_same_data_save_identically(
    figures: FiguresConfig, tmp_path: Path
) -> None:
    config = figures.diagnosis
    saved = []
    for name in ("first", "second"):
        matrix = draw_confusion_figure(hand_study(), config)
        curves = draw_nodes_figure(hand_study(), EDGES, config.nodes_size_px)
        saved.append(
            (
                save_png(matrix, tmp_path / name / "confusion.png").read_bytes(),
                save_png(curves, tmp_path / name / "nodes.png").read_bytes(),
            )
        )

    assert saved[0] == saved[1]
    assert saved[0][0] != saved[0][1]
