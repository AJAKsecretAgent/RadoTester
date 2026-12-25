"""The systematic against random figure: its settings, its panels and its bytes.

Lengths in mm. Every comparison states its absolute tolerance and switches
the relative one off, unless it says otherwise.
"""

import itertools
import struct
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pytest
import yaml
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from pydantic import ValidationError

from radotester.dose.e2e import E2EResult
from radotester.dose.model import FilmPlane
from radotester.montecarlo.systematic_random import (
    Delivery,
    DeliveryComparison,
    compare_deliveries,
)
from radotester.simulation import Simulator, planned_target_pose
from radotester.transforms import FloatArray
from radotester.viz.blur_figure import (
    case_titles,
    case_views,
    draw_blur_figure,
    profile_through_centre,
    reading_text,
)
from radotester.viz.figures_config import (
    BlurFigureConfig,
    FiguresConfig,
    load_figures_config,
)
from radotester.viz.style import ERROR_SOURCES, ErrorSource, project_style, save_png

SEED = 20246

# Hand-made doses: cones of base radius 40 mm on a reference maximum of 100.
# The 70 % isodose of a cone is the circle of radius 0.3 * 40 = 12 mm about
# its tip, and by symmetry its centroid is the tip. Tips are film (u, v) in
# mm and lie on pixel centres of the 0.25 mm display films.
REFERENCE_MAX = 100.0
CONE_RADIUS_MM = 40.0
ISODOSE_RADIUS_MM = 12.0
TIPS_MM = {"plan": (0.0, 0.0), "systematic": (3.0, -2.0), "random": (-1.0, 1.0)}
HEIGHTS = {"plan": 50.0, "systematic": 50.0, "random": 40.0}

# Hand-made readings: offsets of length 0, sqrt(13) = 3.61 and 0.5 mm.
OFFSETS_MM = {
    "plan": (0.0, 0.0, 0.0),
    "systematic": (3.0, 0.0, -2.0),
    "random": (0.3, 0.0, 0.4),
}
BLURS_MM = {"plan": 2.5, "systematic": 2.75, "random": 4.0}
HAND_MAGNITUDE_MM = 3.5

HAND_CONFIG = BlurFigureConfig(
    magnitude_mm=HAND_MAGNITUDE_MM,
    direction=(1.0, 0.0, 0.0),
    film="axial",
    view_half_width_mm=30.0,
    tick_step_mm=20.0,
    size_px=(1800, 1200),
)

CASES = ("plan", "systematic", "random")

# The isodose line is interpolated linearly across 0.25 mm pixels of a cone.
LINE_TOL_MM = 0.02

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def cone_dose(film: FilmPlane, case: str) -> FloatArray:
    """Return the hand-made cone of ``case`` on ``film``, rows along v."""
    centres_mm = film.pixel_centres_mm
    u_mm, v_mm = np.meshgrid(centres_mm, centres_mm)
    tip_u_mm, tip_v_mm = TIPS_MM[case]
    distance_mm = np.hypot(u_mm - tip_u_mm, v_mm - tip_v_mm)
    cone: FloatArray = HEIGHTS[case] * np.maximum(1.0 - distance_mm / CONE_RADIUS_MM, 0)
    return cone


def hand_delivery(simulator: Simulator, case: str) -> Delivery:
    films = tuple(cone_dose(film, case) for film in simulator.dose.display_films)
    return Delivery(films, E2EResult(np.array(OFFSETS_MM[case]), BLURS_MM[case]))


def hand_comparison(simulator: Simulator) -> DeliveryComparison:
    """Return a comparison written by hand on the films of the shipped dose model."""
    return DeliveryComparison(
        magnitude_mm=HAND_MAGNITUDE_MM,
        bias_mm=np.array([HAND_MAGNITUDE_MM, 0.0, 0.0]),
        dose=simulator.dose,
        reference_max=REFERENCE_MAX,
        plan=hand_delivery(simulator, "plan"),
        systematic=hand_delivery(simulator, "systematic"),
        random=hand_delivery(simulator, "random"),
    )


@pytest.fixture(scope="module")
def figures(config_dir: Path) -> FiguresConfig:
    return load_figures_config(config_dir / "figures.yaml")


@pytest.fixture
def figures_yaml(config_dir: Path) -> dict[str, Any]:
    with (config_dir / "figures.yaml").open(encoding="utf-8") as stream:
        loaded: dict[str, Any] = yaml.safe_load(stream)
    return loaded


@pytest.fixture(scope="module")
def hand_figure(simulator: Simulator) -> Figure:
    return draw_blur_figure(hand_comparison(simulator), HAND_CONFIG)


@pytest.fixture(scope="module")
def shipped_comparison(
    simulator: Simulator, figures: FiguresConfig
) -> DeliveryComparison:
    config = figures.systematic_vs_random
    return compare_deliveries(
        simulator,
        config.magnitude_mm,
        np.array(config.direction),
        planned_target_pose(),
        np.random.default_rng(SEED),
    )


@pytest.fixture(scope="module")
def shipped_figure(
    shipped_comparison: DeliveryComparison, figures: FiguresConfig
) -> Figure:
    return draw_blur_figure(shipped_comparison, figures.systematic_vs_random)


def artists_named(axes: Axes, name: str) -> list[Any]:
    """Return the artists of a panel that were drawn under ``name``."""
    return [child for child in axes.get_children() if child.get_gid() == name]


def artist_named(axes: Axes, name: str) -> Any:
    """Return the one artist of a panel that was drawn under ``name``."""
    (artist,) = artists_named(axes, name)
    return artist


def shown_texts(figure: Figure) -> list[Text]:
    """Return every visible text of a figure: titles, labels, ticks, keys, readings."""
    texts: list[Text] = []
    for axes in figure.axes:
        if axes.axison:
            texts += [axes.title, axes.xaxis.label, axes.yaxis.label]
            for axis in (axes.xaxis, axes.yaxis):
                low, high = sorted(axis.get_view_interval())
                texts += [
                    tick.label1
                    for tick in axis.get_major_ticks()
                    if low <= tick.get_loc() <= high
                ]
        texts += axes.texts
        legend = axes.get_legend()
        texts += [] if legend is None else legend.get_texts()
    return [text for text in texts if text.get_visible() and text.get_text()]


def text_boxes(figure: Figure) -> list[tuple[str, Bbox]]:
    """Return each shown text of a figure with its box in pixels of the saved image."""
    canvas = figure.canvas
    assert isinstance(canvas, FigureCanvasAgg)
    with project_style():
        canvas.draw()
        renderer = canvas.get_renderer()
        return [
            (text.get_text(), text.get_window_extent(renderer))
            for text in shown_texts(figure)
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


# --- the settings --------------------------------------------------------


def test_shipped_settings_load(figures: FiguresConfig) -> None:
    config = figures.systematic_vs_random

    assert config.magnitude_mm == 2.0
    assert config.direction == (1.0, 0.0, 0.0)
    assert config.film == "axial"
    assert config.view_half_width_mm == 30.0
    assert config.tick_step_mm == 20.0
    assert config.size_px == (1800, 1200)


def test_shipped_film_exists_and_its_view_lies_inside_it(
    simulator: Simulator, figures: FiguresConfig
) -> None:
    config = figures.systematic_vs_random

    (film,) = [
        film for film in simulator.dose.display_films if film.name == config.film
    ]

    assert config.view_half_width_mm < film.half_width_mm
    # The bias lies along the first axis of the film, where the profiles run.
    np.testing.assert_array_equal(film.u_axis, config.direction)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("magnitude_mm", -0.5),
        ("magnitude_mm", float("nan")),
        ("magnitude_mm", "large"),
        ("direction", [0.0, 0.0, 0.0]),
        ("direction", [1.0, 0.0]),
        ("direction", [1.0, 0.0, float("inf")]),
        ("direction", "x"),
        ("film", 3),
        ("view_half_width_mm", 0.0),
        ("view_half_width_mm", -25.0),
        ("tick_step_mm", 0.0),
        ("size_px", [0, 1200]),
        ("size_px", [1800.5, 1200]),
        ("size_px", [1800]),
    ],
)
def test_invalid_setting_is_rejected(
    figures_yaml: dict[str, Any], field: str, value: object
) -> None:
    figures_yaml["systematic_vs_random"][field] = value

    with pytest.raises(ValidationError, match=field):
        FiguresConfig.model_validate(figures_yaml)


@pytest.mark.parametrize(
    "field",
    [
        "magnitude_mm",
        "direction",
        "film",
        "view_half_width_mm",
        "tick_step_mm",
        "size_px",
    ],
)
def test_missing_setting_is_rejected(figures_yaml: dict[str, Any], field: str) -> None:
    del figures_yaml["systematic_vs_random"][field]

    with pytest.raises(ValidationError, match=field):
        FiguresConfig.model_validate(figures_yaml)


def test_unknown_setting_and_missing_section_are_rejected(
    figures_yaml: dict[str, Any],
) -> None:
    without = {
        key: value
        for key, value in figures_yaml.items()
        if key != "systematic_vs_random"
    }
    figures_yaml["systematic_vs_random"]["magnitude_cm"] = 0.2

    with pytest.raises(ValidationError, match="magnitude_cm"):
        FiguresConfig.model_validate(figures_yaml)
    with pytest.raises(ValidationError, match="systematic_vs_random"):
        FiguresConfig.model_validate(without)


# --- the panels ----------------------------------------------------------


def test_figure_has_three_films_a_key_the_profiles_and_a_colour_bar(
    hand_figure: Figure,
) -> None:
    plan, systematic, random, key, profiles, colour_bar = hand_figure.axes

    assert hand_figure.canvas.get_width_height() == HAND_CONFIG.size_px
    # The project style sets titles at the left of their panel.
    assert plan.get_title(loc="left") == "Plan: no error"
    assert systematic.get_title(loc="left") == "Systematic: 3.5 mm, every beam"
    assert random.get_title(loc="left") == "Random: 3.5 mm RMS per beam"
    for panel in (plan, systematic, random):
        assert (panel.get_xlabel(), panel.get_ylabel()) == (
            "target x (mm)",
            "target z (mm)",
        )
    assert not key.axison
    assert profiles.get_title(loc="left") == "Dose along target x, at target z = 0"
    assert profiles.get_xlabel() == "target x (mm)"
    assert profiles.get_ylabel() == "dose (fraction of the\nplanned maximum)"
    assert colour_bar.get_ylabel() == "dose (fraction of the\nplanned maximum)"
    assert colour_bar.get_ylim() == (0.0, 1.0)


def test_titles_name_the_error_length_of_each_case() -> None:
    assert case_titles(2.0) == {
        "plan": "Plan: no error",
        "systematic": "Systematic: 2 mm, every beam",
        "random": "Random: 2 mm RMS per beam",
    }


@pytest.mark.parametrize("panel", [0, 1, 2])
def test_film_panel_shows_its_dose_on_the_shared_scale_cut_to_the_view(
    simulator: Simulator, hand_figure: Figure, panel: int
) -> None:
    axes = hand_figure.axes[panel]
    case = CASES[panel]
    film = simulator.dose.display_films[0]

    image = artist_named(axes, "dose")

    np.testing.assert_allclose(
        image.get_array(), cone_dose(film, case) / REFERENCE_MAX, rtol=0.0, atol=1e-12
    )
    assert image.get_clim() == (0.0, 1.0)
    assert axes.get_xlim() == (-30.0, 30.0)
    assert axes.get_ylim() == (-30.0, 30.0)
    assert axes.get_aspect() == 1.0
    np.testing.assert_array_equal(axes.get_xticks(), [-40.0, -20.0, 0.0, 20.0, 40.0])
    np.testing.assert_array_equal(axes.get_yticks(), [-40.0, -20.0, 0.0, 20.0, 40.0])


@pytest.mark.parametrize("panel", [0, 1, 2])
def test_film_panel_marks_its_own_isodose_line_and_centroid_and_no_ball(
    hand_figure: Figure, panel: int
) -> None:
    axes = hand_figure.axes[panel]
    case = CASES[panel]

    isodose = artist_named(axes, "isodose")
    centroid = artist_named(axes, "centroid")

    # 70 % of the film's own maximum, as a fraction of the reference maximum.
    np.testing.assert_allclose(
        isodose.levels, [0.7 * HEIGHTS[case] / REFERENCE_MAX], rtol=0.0, atol=1e-12
    )
    (path,) = isodose.get_paths()
    radii_mm = np.linalg.norm(path.vertices - TIPS_MM[case], axis=1)
    np.testing.assert_allclose(radii_mm, ISODOSE_RADIUS_MM, rtol=0.0, atol=LINE_TOL_MM)
    # A solid line has no dash pattern.
    assert isodose.get_linestyle()[0][1] is None
    np.testing.assert_allclose(centroid.get_xdata(), TIPS_MM[case][:1], atol=1e-9)
    np.testing.assert_allclose(centroid.get_ydata(), TIPS_MM[case][1:], atol=1e-9)
    assert centroid.get_marker() == "+"
    assert artists_named(axes, "target_ball") == []
    assert list(axes.patches) == []


@pytest.mark.parametrize("panel", [1, 2])
def test_error_panel_shows_the_isodose_line_of_the_plan_dashed(
    hand_figure: Figure, panel: int
) -> None:
    axes = hand_figure.axes[panel]

    reference = artist_named(axes, "plan_isodose")

    # 70 % of the plan's maximum of 0.5, whatever the maximum of this panel.
    np.testing.assert_allclose(reference.levels, [0.35], rtol=0.0, atol=1e-12)
    (path,) = reference.get_paths()
    radii_mm = np.linalg.norm(path.vertices - TIPS_MM["plan"], axis=1)
    np.testing.assert_allclose(radii_mm, ISODOSE_RADIUS_MM, rtol=0.0, atol=LINE_TOL_MM)
    assert reference.get_linestyle()[0][1] is not None
    assert (
        reference.get_linewidth()[0] == artist_named(axes, "isodose").get_linewidth()[0]
    )


def test_plan_panel_shows_no_reference_line(hand_figure: Figure) -> None:
    assert artists_named(hand_figure.axes[0], "plan_isodose") == []


@pytest.mark.parametrize(
    ("panel", "expected"),
    [
        (0, "centroid shift 0.00 mm\n80% to 50% width 2.50 mm"),
        (1, "centroid shift 3.61 mm\n80% to 50% width 2.75 mm"),
        (2, "centroid shift 0.50 mm\n80% to 50% width 4.00 mm"),
    ],
)
def test_film_panel_states_its_centroid_shift_and_blur_in_mm(
    hand_figure: Figure, panel: int, expected: str
) -> None:
    reading = artist_named(hand_figure.axes[panel], "reading")

    assert reading.get_text() == expected


def test_reading_names_the_levels_the_blur_was_measured_between() -> None:
    delivery = Delivery((), E2EResult(np.array([0.0, 1.2, -0.5]), 3.456))

    assert reading_text(delivery, (0.9, 0.25)) == (
        "centroid shift 1.30 mm\n90% to 25% width 3.46 mm"
    )


def test_key_of_the_films_names_both_lines_and_the_centroid(
    hand_figure: Figure,
) -> None:
    legend = hand_figure.axes[3].get_legend()

    assert [text.get_text() for text in legend.get_texts()] == [
        "70% of the film's maximum dose",
        "the same line of the plan",
        "centroid of the dose in excess of 70%",
    ]
    solid, dashed, marker = legend.legend_handles
    assert (solid.get_linestyle(), dashed.get_linestyle()) == ("-", "--")
    assert marker.get_marker() == "+"


def test_colour_bar_is_as_tall_as_the_film_panels_and_stands_beside_them(
    hand_figure: Figure,
) -> None:
    plan, _, random, _, profiles, colour_bar = hand_figure.axes
    hand_figure.draw_without_rendering()

    bar, panel = colour_bar.get_position(), plan.get_position()

    # Positions are fractions of the figure; 1e-9 of it is far below a pixel.
    assert bar.y0 == pytest.approx(panel.y0, rel=0.0, abs=1e-9)
    assert bar.height == pytest.approx(panel.height, rel=0.0, abs=1e-9)
    assert bar.x0 > random.get_position().x1
    assert profiles.get_position().y1 < panel.y0


# --- the profiles --------------------------------------------------------


def test_profile_is_the_row_of_the_film_through_the_target_centre(
    simulator: Simulator,
) -> None:
    views = case_views(hand_comparison(simulator), "axial")

    along_mm, fraction = profile_through_centre(views["systematic"])

    # The cone with its tip at (3, -2) mm, read by hand along v = 0.
    distance_mm = np.hypot(along_mm - 3.0, 2.0)
    expected = 0.5 * np.maximum(1.0 - distance_mm / CONE_RADIUS_MM, 0.0)
    assert along_mm[0] == -40.0
    assert along_mm[-1] == 40.0
    assert along_mm.size == 321
    np.testing.assert_allclose(fraction, expected, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("case", CASES)
def test_profile_panel_draws_the_profile_of_each_case(
    simulator: Simulator, hand_figure: Figure, case: str
) -> None:
    profiles = hand_figure.axes[4]
    film = simulator.dose.display_films[0]
    centre_row = cone_dose(film, case)[film.pixel_centres_mm.size // 2]

    line = artist_named(profiles, case)

    np.testing.assert_array_equal(line.get_xdata(), film.pixel_centres_mm)
    np.testing.assert_allclose(
        line.get_ydata(), centre_row / REFERENCE_MAX, rtol=0.0, atol=1e-12
    )
    assert profiles.get_xlim() == (-30.0, 30.0)
    assert profiles.get_ylim()[0] == 0.0


def test_error_profiles_have_the_registration_colour_and_their_own_line_style(
    hand_figure: Figure,
) -> None:
    profiles = hand_figure.axes[4]
    plan, systematic, random = (artist_named(profiles, case) for case in CASES)

    registration = ERROR_SOURCES[ErrorSource.REGISTRATION_NOISE].colour
    assert registration == "#000000"
    assert to_hex(systematic.get_color()) == registration
    assert to_hex(random.get_color()) == registration
    assert (plan.get_linestyle(), systematic.get_linestyle()) == ("--", "-")
    assert random.get_linestyle() == ":"
    # The plan is the thin dashed line that it is on the films.
    assert plan.get_linewidth() == 0.9
    assert systematic.get_linewidth() == random.get_linewidth() == 1.8
    assert len(artists_named(profiles, "plan_area")) == 1


def test_key_of_the_profiles_names_each_case_by_its_title(hand_figure: Figure) -> None:
    legend = hand_figure.axes[4].get_legend()

    assert [text.get_text() for text in legend.get_texts()] == [
        "Plan: no error",
        "Systematic: 3.5 mm, every beam",
        "Random: 3.5 mm RMS per beam",
    ]


def test_another_film_is_shown_along_its_own_axes(simulator: Simulator) -> None:
    config = HAND_CONFIG.model_copy(update={"film": "sagittal"})

    figure = draw_blur_figure(hand_comparison(simulator), config)

    assert figure.axes[0].get_xlabel() == "target y (mm)"
    assert figure.axes[4].get_xlabel() == "target y (mm)"
    assert (
        figure.axes[4].get_title(loc="left") == "Dose along target y, at target z = 0"
    )


def test_film_that_the_dose_model_does_not_have_is_refused(
    simulator: Simulator,
) -> None:
    config = HAND_CONFIG.model_copy(update={"film": "coronal"})

    with pytest.raises(ValueError, match="no film is called 'coronal'"):
        draw_blur_figure(hand_comparison(simulator), config)


# --- the shipped figure --------------------------------------------------


def test_shipped_figure_shows_the_shift_and_the_softened_edge(
    simulator: Simulator, shipped_comparison: DeliveryComparison, shipped_figure: Figure
) -> None:
    plan_panel, systematic_panel, random_panel, _, profiles, _ = shipped_figure.axes
    plan, systematic, random = (
        artist_named(profiles, case).get_ydata() for case in CASES
    )
    along_mm = artist_named(profiles, "plan").get_xdata()
    marks_mm = [
        np.array(artist_named(panel, "centroid").get_data()).ravel()
        for panel in (plan_panel, systematic_panel, random_panel)
    ]

    # Systematic: the centroid and the whole profile lie 2 mm, eight display
    # pixels, toward +x. The phantom stays, so the dose changes by 0.1 % of
    # the planned maximum, and its centroid lands 1 % beyond the bias.
    np.testing.assert_allclose(marks_mm[1] - marks_mm[0], [2.0, 0.0], atol=0.03)
    np.testing.assert_allclose(systematic[8:], plan[:-8], rtol=0.0, atol=0.003)
    # Random: the centroid stays within three times 2 mm / sqrt(140), and the
    # edge is softer: lower than planned on the shoulder, 13 mm from the
    # centre, and higher at the foot, 20 mm from it, taking both sides together.
    bound_mm = 3.0 * 2.0 / np.sqrt(len(simulator.room.nodes))
    shoulder = np.isin(along_mm, [-13.0, 13.0])
    foot = np.isin(along_mm, [-20.0, 20.0])
    assert np.linalg.norm(marks_mm[2] - marks_mm[0]) < bound_mm
    assert shoulder.sum() == foot.sum() == 2
    assert random[shoulder].mean() < plan[shoulder].mean() - 0.01
    assert random[foot].mean() > plan[foot].mean() + 0.003
    assert artist_named(random_panel, "reading").get_text() == reading_text(
        shipped_comparison.random, (0.8, 0.5)
    )


def test_no_text_of_the_shipped_figure_collides_or_leaves_the_image(
    shipped_figure: Figure, figures: FiguresConfig
) -> None:
    width_px, height_px = figures.systematic_vs_random.size_px

    boxes = text_boxes(shipped_figure)

    assert len(boxes) > 40
    assert colliding_texts(shipped_figure) == []
    for content, box in boxes:
        assert box.x0 >= 0.0, content
        assert box.y0 >= 0.0, content
        assert box.x1 <= width_px, content
        assert box.y1 <= height_px, content


@pytest.mark.parametrize("panel", [0, 1, 2])
def test_reading_of_the_shipped_figure_lies_inside_its_panel(
    shipped_figure: Figure, panel: int
) -> None:
    axes = shipped_figure.axes[panel]
    canvas = shipped_figure.canvas
    assert isinstance(canvas, FigureCanvasAgg)
    with project_style():
        canvas.draw()
        box = artist_named(axes, "reading").get_window_extent(canvas.get_renderer())
        frame = axes.get_window_extent()

    assert frame.x0 < box.x0
    assert box.x1 < frame.x1
    assert frame.y0 < box.y0
    assert box.y1 < frame.y1


def test_collision_check_sees_words_written_over_a_reading(
    simulator: Simulator,
) -> None:
    figure = draw_blur_figure(hand_comparison(simulator), HAND_CONFIG)
    panel = figure.axes[0]
    assert colliding_texts(figure) == []

    panel.text(0.03, 0.03, "written over the reading", transform=panel.transAxes)

    assert colliding_texts(figure) == [
        ("centroid shift 0.00 mm\n80% to 50% width 2.50 mm", "written over the reading")
    ]


# --- style and saving ----------------------------------------------------


def test_figure_is_drawn_in_the_project_style_and_leaves_the_settings_alone(
    simulator: Simulator,
) -> None:
    before = matplotlib.rcParams.copy()

    figure = draw_blur_figure(hand_comparison(simulator), HAND_CONFIG)

    assert matplotlib.rcParams.copy() == before
    assert figure.axes[0].title.get_fontfamily() == ["DejaVu Sans"]
    assert figure.axes[0].title.get_fontweight() == "bold"
    assert figure.dpi == 200


def test_colour_bar_points_upward_when_a_delivery_exceeds_the_planned_maximum(
    simulator: Simulator, hand_figure: Figure
) -> None:
    # The hand-made cones are 50 and 40 high on a reference of 100: all on
    # the scale. On a reference of 45 the plan and the systematic delivery
    # exceed it and the random one does not.
    hot = replace(hand_comparison(simulator), reference_max=45.0)

    figure = draw_blur_figure(hot, HAND_CONFIG)

    assert artist_named(hand_figure.axes[0], "dose").colorbar.extend == "neither"
    image = artist_named(figure.axes[0], "dose")
    assert image.colorbar.extend == "max"
    assert image.get_clim() == (0.0, 1.0)


def test_saved_png_has_the_configured_size(hand_figure: Figure, tmp_path: Path) -> None:
    data = save_png(hand_figure, tmp_path / "figure.png").read_bytes()

    assert data[:8] == PNG_SIGNATURE
    # The header chunk follows the signature: length, type, width, height.
    assert data[12:16] == b"IHDR"
    assert struct.unpack(">II", data[16:24]) == HAND_CONFIG.size_px


def test_figures_drawn_twice_from_the_same_data_save_identically(
    simulator: Simulator, tmp_path: Path
) -> None:
    comparison = hand_comparison(simulator)
    blurred = replace(
        comparison,
        random=Delivery(comparison.random.films, E2EResult(np.zeros(3), 4.01)),
    )
    first = draw_blur_figure(comparison, HAND_CONFIG)
    second = draw_blur_figure(hand_comparison(simulator), HAND_CONFIG)
    changed = draw_blur_figure(blurred, HAND_CONFIG)

    first_bytes = save_png(first, tmp_path / "first.png").read_bytes()

    assert save_png(first, tmp_path / "again.png").read_bytes() == first_bytes
    assert save_png(second, tmp_path / "second.png").read_bytes() == first_bytes
    assert save_png(changed, tmp_path / "changed.png").read_bytes() != first_bytes


def test_saved_png_does_not_depend_on_the_users_settings(
    simulator: Simulator, tmp_path: Path
) -> None:
    plain = draw_blur_figure(hand_comparison(simulator), HAND_CONFIG)
    user = {"font.size": 20.0, "lines.linewidth": 5.0, "savefig.dpi": 50}

    with matplotlib.rc_context(user):
        configured = draw_blur_figure(hand_comparison(simulator), HAND_CONFIG)
        configured_bytes = save_png(configured, tmp_path / "user.png").read_bytes()

    assert configured_bytes == save_png(plain, tmp_path / "plain.png").read_bytes()
