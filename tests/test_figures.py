"""2D figures: the shared style, the figure configuration and the localisation figure.

Lengths in mm, angles in rad, detector coordinates in px. Every comparison
states its absolute tolerance and switches the relative one off.
"""

import dataclasses
import itertools
import struct
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pytest
import yaml
from matplotlib.axes import Axes
from matplotlib.axis import Axis
from matplotlib.backend_bases import RendererBase
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from pydantic import ValidationError

from radotester.errors.imaging import ImagingError
from radotester.errors.kinematic import KinematicError
from radotester.imaging.model import ImagingModel
from radotester.montecarlo.localization import LocalizationSweep, localization_sweep
from radotester.viz.figures_config import (
    FiguresConfig,
    load_figures_config,
    sweep_settings,
)
from radotester.viz.localization_figure import draw_localization_figure
from radotester.viz.style import (
    DPI,
    ERROR_SOURCES,
    STYLE_RC,
    ErrorSource,
    new_figure,
    project_style,
    save_png,
    settle_layout,
)

# Round-off of sums and products of a few numbers of order one.
ROUND_OFF = 1e-12

# The registry restated by hand: the Okabe-Ito colours by error source.
EXPECTED_COLOURS = {
    "encoder_offset": "#e69f00",
    "link_geometry": "#cc79a7",
    "tool_pose": "#56b4e9",
    "camera_tilt": "#d55e00",
    "camera_shift": "#0072b2",
    "detector_noise": "#009e73",
    "registration_noise": "#000000",
}

# The error source that each quantity of the two error models belongs to,
# decided by hand. The quantities themselves are read from the code, so one
# added to a model without a source here, or a source left without any
# quantity, fails a test. The link lengths, twists and offsets are one source;
# so are the tool offset and tilt, which together are the pose of the real
# radiation source in the tool frame; so are the two registration noises and
# the registration bias.
SOURCE_OF_QUANTITY = {
    KinematicError: {
        "encoder_offset_rad": "encoder_offset",
        "link_length_delta_mm": "link_geometry",
        "link_twist_delta_rad": "link_geometry",
        "link_offset_delta_mm": "link_geometry",
        "tool_offset_mm": "tool_pose",
        "tool_tilt_rad": "tool_pose",
    },
    ImagingError: {
        "camera_rotation_rad": "camera_tilt",
        "camera_translation_mm": "camera_shift",
        "pixel_noise_px": "detector_noise",
        "registration_noise_mm": "registration_noise",
        "registration_noise_rad": "registration_noise",
        "registration_bias_mm": "registration_noise",
    },
}

# A user's type size at which Matplotlib, were it to draw under the user's
# settings, would leave out tick labels that the saved figure shows.
LARGE_FONT_SIZE = 21.0

SEED = 20241

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
# Chunks a bare image needs: header, pixel density, pixel data, end marker.
BARE_PNG_CHUNKS = {b"IHDR", b"pHYs", b"IDAT", b"IEND"}
# 200 dots per inch in dots per metre, as a PNG states pixel density.
DOTS_PER_METRE = round(200 / 0.0254)

IMPORT_PROBE = (
    "import sys, matplotlib\n"
    "before = matplotlib.rcParams.copy()\n"
    "import radotester.viz.style, radotester.viz.figures_config\n"
    "import radotester.viz.localization_figure\n"
    "assert matplotlib.rcParams.copy() == before, 'settings changed on import'\n"
    "assert 'matplotlib.pyplot' not in sys.modules, 'pyplot was imported'\n"
)
IMPORT_PROBE_TIMEOUT_S = 120


@pytest.fixture(scope="module")
def figures(config_dir: Path) -> FiguresConfig:
    return load_figures_config(config_dir / "figures.yaml")


@pytest.fixture
def figures_yaml(config_dir: Path) -> dict[str, Any]:
    with (config_dir / "figures.yaml").open(encoding="utf-8") as stream:
        loaded: dict[str, Any] = yaml.safe_load(stream)
    return loaded


@pytest.fixture(scope="module")
def shipped_sweep(imaging: ImagingModel, figures: FiguresConfig) -> LocalizationSweep:
    settings = sweep_settings(figures.localization)
    return localization_sweep(imaging, settings, np.random.default_rng(SEED))


def hand_sweep() -> LocalizationSweep:
    """Return sweep data written by hand, every curve different from the others.

    The tilt errors have lengths 0, 5, 10 (one camera) and 0, 13, 26 (both);
    the shift errors 0, 1.5 (one camera) and 0, 2.5 (both).
    """
    return LocalizationSweep(
        trial_count=7,
        pixel_noise_px=np.array([0.0, 2.0, 4.0]),
        noise_rms_error_mm=np.array([0.0, 0.25, 0.75]),
        tilt_axis="y",
        camera_tilt_rad=np.array([0.0, 1e-3, 2e-3]),
        one_camera_tilt_error_mm=np.array(
            [[0.0, 0.0, 0.0], [3.0, 4.0, 0.0], [0.0, -6.0, 8.0]]
        ),
        both_cameras_tilt_error_mm=np.array(
            [[0.0, 0.0, 0.0], [5.0, 0.0, -12.0], [10.0, 24.0, 0.0]]
        ),
        shift_axis="x",
        camera_shift_mm=np.array([0.0, 3.0]),
        one_camera_shift_error_mm=np.array([[0.0, 0.0, 0.0], [0.9, 0.0, -1.2]]),
        both_cameras_shift_error_mm=np.array([[0.0, 0.0, 0.0], [-1.5, 2.0, 0.0]]),
    )


def png_chunks(data: bytes) -> list[tuple[bytes, bytes]]:
    """Return the type and the body of every chunk of a PNG file, in order."""
    assert data[:8] == PNG_SIGNATURE
    chunks = []
    offset = 8
    while offset < len(data):
        (length,) = struct.unpack(">I", data[offset : offset + 4])
        chunks.append(
            (data[offset + 4 : offset + 8], data[offset + 8 : offset + 8 + length])
        )
        offset += 12 + length
    return chunks


def lines_by_name(axes: Axes) -> dict[str, Line2D]:
    """Return the lines drawn on ``axes`` by the name each was drawn under."""
    return {str(line.get_gid()): line for line in axes.get_lines()}


def shown_tick_labels(axis: Axis) -> list[Text]:
    """Return the labels of the ticks of one drawn axis that lie within its view."""
    low, high = sorted(axis.get_view_interval())
    return [
        tick.label1 for tick in axis.get_major_ticks() if low <= tick.get_loc() <= high
    ]


def shown_texts(figure: Figure) -> list[Text]:
    """Return every visible text of a figure: titles, labels, ticks and legend."""
    texts: list[Text] = []
    for axes in figure.axes:
        texts += [axes.title, axes.xaxis.label, axes.yaxis.label]
        texts += shown_tick_labels(axes.xaxis) + shown_tick_labels(axes.yaxis)
    for legend in figure.legends:
        texts += legend.get_texts()
    return [text for text in texts if text.get_visible() and text.get_text()]


@contextmanager
def drawn(figure: Figure) -> Iterator[RendererBase]:
    """Draw ``figure`` in the project style and yield its renderer, still in it.

    A figure is saved in the project style whatever the user's settings, so
    what is measured inside this context is what the saved image shows.
    """
    canvas = figure.canvas
    assert isinstance(canvas, FigureCanvasAgg)
    with project_style():
        canvas.draw()
        yield canvas.get_renderer()


def text_boxes(figure: Figure) -> list[tuple[str, Bbox]]:
    """Return each shown text of a figure with its box in pixels of the saved image."""
    with drawn(figure) as renderer:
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


# --- style ---------------------------------------------------------------


@pytest.mark.parametrize("model", [KinematicError, ImagingError])
def test_every_quantity_of_an_error_model_belongs_to_an_error_source(
    model: type,
) -> None:
    quantities = {field.name for field in dataclasses.fields(model)}

    assert quantities == set(SOURCE_OF_QUANTITY[model])


def test_every_error_source_holds_a_quantity_of_an_error_model() -> None:
    used = {
        source for sources in SOURCE_OF_QUANTITY.values() for source in sources.values()
    }

    assert used == {source.value for source in ErrorSource}


def test_registry_styles_every_error_source() -> None:
    assert set(ERROR_SOURCES) == set(ErrorSource)


def test_every_error_source_has_its_palette_colour() -> None:
    colours = {source.value: style.colour for source, style in ERROR_SOURCES.items()}

    assert colours == EXPECTED_COLOURS
    assert len(set(colours.values())) == len(colours)


def test_every_error_source_has_its_own_plain_label() -> None:
    labels = [style.label for style in ERROR_SOURCES.values()]

    assert all(labels)
    assert len(set(labels)) == len(labels)
    assert ERROR_SOURCES[ErrorSource.DETECTOR_NOISE].label == "detector noise"


def test_tool_source_is_labelled_as_both_its_offset_and_its_tilt() -> None:
    # The source of the tool offset and of the tool tilt alike (see the table
    # of quantities), so its label must not name the offset alone.
    assert ERROR_SOURCES[ErrorSource("tool_pose")].label == "tool offset and tilt"


def test_registry_cannot_be_changed() -> None:
    registry: Any = ERROR_SOURCES

    with pytest.raises(TypeError):
        registry[ErrorSource.CAMERA_TILT] = registry[ErrorSource.CAMERA_SHIFT]


def test_style_settings_cannot_be_changed() -> None:
    settings: Any = STYLE_RC

    with pytest.raises(TypeError):
        settings["font.size"] = 20.0


def test_style_applies_inside_its_context_and_is_gone_outside() -> None:
    before = matplotlib.rcParams.copy()

    with project_style():
        assert matplotlib.rcParams["font.family"] == ["DejaVu Sans"]
        assert matplotlib.rcParams["axes.grid"] is True
        assert matplotlib.rcParams["figure.dpi"] == 200

    assert matplotlib.rcParams.copy() == before


def test_style_does_not_depend_on_the_users_settings() -> None:
    user = {"savefig.bbox": "tight", "lines.linestyle": ":", "font.family": "serif"}

    with matplotlib.rc_context(user), project_style():
        assert matplotlib.rcParams["savefig.bbox"] is None
        assert matplotlib.rcParams["lines.linestyle"] == "-"
        assert matplotlib.rcParams["font.family"] == ["DejaVu Sans"]


def test_importing_the_figure_modules_changes_no_global_state() -> None:
    probe = subprocess.run(
        [sys.executable, "-c", IMPORT_PROBE],
        capture_output=True,
        text=True,
        timeout=IMPORT_PROBE_TIMEOUT_S,
        check=False,
    )

    assert probe.returncode == 0, probe.stderr


def test_new_figure_has_the_requested_pixel_size_on_an_agg_canvas() -> None:
    figure = new_figure((640, 360))

    assert DPI == 200
    assert figure.dpi == 200
    assert figure.canvas.get_width_height() == (640, 360)
    assert isinstance(figure.canvas, FigureCanvasAgg)
    assert not hasattr(figure, "number")


def test_settled_layout_is_the_first_one_solved_and_stays() -> None:
    def two_panels() -> Figure:
        figure = new_figure((640, 360))
        for axes in figure.subplots(1, 2):
            axes.set_ylabel("length (mm)")
        return figure

    with project_style():
        settled, solved = two_panels(), two_panels()
        settle_layout(settled)
        solved.canvas.draw()
        first = [axes.get_position().bounds for axes in settled.axes]
        # Without its label the first panel would be given more room, were
        # the layout solved again.
        settled.axes[0].set_ylabel("")
        settled.canvas.draw()

    assert first == [axes.get_position().bounds for axes in solved.axes]
    assert [axes.get_position().bounds for axes in settled.axes] == first


# --- configuration -------------------------------------------------------


def test_shipped_figure_configuration_loads(figures: FiguresConfig) -> None:
    config = figures.localization

    assert config.trial_count >= 100
    assert config.tilt_axis == "y"
    assert config.shift_axis == "x"
    assert config.size_px[0] == 1800
    for name in ("pixel_noise_px", "camera_tilt_mrad", "camera_shift_mm"):
        magnitudes = getattr(config, name)
        assert isinstance(magnitudes, tuple)
        assert magnitudes[0] == 0.0
        assert all(np.diff(magnitudes) > 0.0)


def test_settings_keep_px_and_mm_and_turn_mrad_into_rad(
    figures_yaml: dict[str, Any],
) -> None:
    figures_yaml["localization"] |= {
        "trial_count": 11,
        "pixel_noise_px": [0.5, 1.5],
        "tilt_axis": "z",
        "camera_tilt_mrad": [0.0, 2.5, 4.0],
        "shift_axis": "y",
        "camera_shift_mm": [0.25, 3.0],
    }

    settings = sweep_settings(FiguresConfig.model_validate(figures_yaml).localization)

    assert settings.trial_count == 11
    assert settings.tilt_axis == "z"
    assert settings.shift_axis == "y"
    np.testing.assert_array_equal(settings.pixel_noise_px, [0.5, 1.5])
    np.testing.assert_allclose(
        settings.camera_tilt_rad, [0.0, 0.0025, 0.004], rtol=0.0, atol=ROUND_OFF
    )
    np.testing.assert_array_equal(settings.camera_shift_mm, [0.25, 3.0])


def test_settings_arrays_are_read_only(figures: FiguresConfig) -> None:
    settings = sweep_settings(figures.localization)

    for name in ("pixel_noise_px", "camera_tilt_rad", "camera_shift_mm"):
        with pytest.raises(ValueError, match="read-only"):
            getattr(settings, name)[0] = 1.0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("trial_count", 0),
        ("trial_count", -5),
        ("trial_count", 2.5),
        ("pixel_noise_px", []),
        ("pixel_noise_px", [1.0]),
        ("pixel_noise_px", [-1.0, 0.0]),
        ("pixel_noise_px", [0.0, 2.0, 1.0]),
        ("pixel_noise_px", [0.0, 1.0, 1.0]),
        ("pixel_noise_px", [0.0, float("nan")]),
        ("pixel_noise_px", [0.0, float("inf")]),
        ("camera_tilt_mrad", [0.5]),
        ("camera_tilt_mrad", [-0.5, 0.5]),
        ("camera_tilt_mrad", [1.0, 0.5]),
        ("camera_tilt_mrad", [0.5, 0.5]),
        ("camera_shift_mm", [2.0]),
        ("camera_shift_mm", [-1.0, 1.0]),
        ("camera_shift_mm", [1.0, 0.0]),
        ("camera_shift_mm", [0.0, 0.0]),
        ("tilt_axis", "w"),
        ("tilt_axis", "Y"),
        ("tilt_axis", 1),
        ("shift_axis", "xy"),
        ("shift_axis", [1, 0, 0]),
        ("size_px", [0, 760]),
        ("size_px", [1800, -760]),
        ("size_px", [1800.5, 760]),
        ("size_px", [1800]),
        ("size_px", [1800, 760, 3]),
    ],
)
def test_invalid_figure_configuration_is_rejected(
    figures_yaml: dict[str, Any], field: str, value: object
) -> None:
    figures_yaml["localization"][field] = value

    with pytest.raises(ValidationError, match=field):
        FiguresConfig.model_validate(figures_yaml)


@pytest.mark.parametrize(
    "field",
    [
        "trial_count",
        "pixel_noise_px",
        "tilt_axis",
        "camera_tilt_mrad",
        "shift_axis",
        "camera_shift_mm",
        "size_px",
    ],
)
def test_missing_figure_setting_is_rejected(
    figures_yaml: dict[str, Any], field: str
) -> None:
    del figures_yaml["localization"][field]

    with pytest.raises(ValidationError, match=field):
        FiguresConfig.model_validate(figures_yaml)


def test_unknown_figure_setting_is_rejected(figures_yaml: dict[str, Any]) -> None:
    figures_yaml["localization"]["camera_tilt_deg"] = [0.0, 1.0]

    with pytest.raises(ValidationError, match="camera_tilt_deg"):
        FiguresConfig.model_validate(figures_yaml)


def test_loading_reports_an_invalid_figure_file(
    figures_yaml: dict[str, Any], tmp_path: Path
) -> None:
    figures_yaml["localization"]["trial_count"] = 0
    path = tmp_path / "figures.yaml"
    path.write_text(yaml.safe_dump(figures_yaml), encoding="utf-8")

    with pytest.raises(ValidationError, match="trial_count"):
        load_figures_config(path)


# --- the figure ----------------------------------------------------------


@pytest.fixture(scope="module")
def hand_figure() -> Figure:
    return draw_localization_figure(hand_sweep(), (1800, 760))


def test_figure_has_three_panels_sharing_the_error_axis(hand_figure: Figure) -> None:
    panels = hand_figure.axes

    assert len(panels) == 3
    shared = panels[0].get_shared_y_axes()
    assert shared.joined(panels[0], panels[1])
    assert shared.joined(panels[0], panels[2])
    assert panels[0].get_ylabel() == "target position error (mm)"
    assert panels[0].get_ylim()[0] == 0.0


def test_figure_size_is_the_requested_one() -> None:
    figure = draw_localization_figure(hand_sweep(), (1200, 500))

    assert figure.canvas.get_width_height() == (1200, 500)
    assert isinstance(figure.canvas, FigureCanvasAgg)
    assert not hasattr(figure, "number")


@pytest.mark.parametrize(("panel", "unit"), [(0, "(px)"), (1, "(mrad)"), (2, "(mm)")])
def test_every_swept_axis_is_labelled_with_its_unit(
    hand_figure: Figure, panel: int, unit: str
) -> None:
    assert hand_figure.axes[panel].get_xlabel().endswith(unit)


def test_swept_axis_labels_name_the_room_axes(hand_figure: Figure) -> None:
    other = draw_localization_figure(
        replace(hand_sweep(), tilt_axis="z", shift_axis="y"), (1800, 760)
    )

    assert "about room y" in hand_figure.axes[1].get_xlabel()
    assert "along room x" in hand_figure.axes[2].get_xlabel()
    assert "about room z" in other.axes[1].get_xlabel()
    assert "along room y" in other.axes[2].get_xlabel()


def test_every_panel_has_its_own_title(hand_figure: Figure) -> None:
    titles = [axes.get_title(loc="left") for axes in hand_figure.axes]

    assert "random" in titles[0]
    assert "systematic" in titles[1]
    assert "systematic" in titles[2]
    assert len(set(titles)) == 3


@pytest.mark.parametrize(
    ("panel", "names"),
    [
        (0, {"detector_noise"}),
        (1, {"camera_tilt:one", "camera_tilt:both"}),
        (2, {"camera_shift:one", "camera_shift:both"}),
    ],
)
def test_every_line_has_the_colour_of_its_error_source(
    hand_figure: Figure, panel: int, names: set[str]
) -> None:
    lines = lines_by_name(hand_figure.axes[panel])

    assert set(lines) == names
    for name, line in lines.items():
        source = name.split(":")[0]
        assert to_hex(line.get_color()) == EXPECTED_COLOURS[source]
        assert to_hex(line.get_color()) == ERROR_SOURCES[ErrorSource(source)].colour


@pytest.mark.parametrize("panel", [1, 2])
def test_one_camera_is_dashed_and_both_cameras_are_solid(
    hand_figure: Figure, panel: int
) -> None:
    lines = lines_by_name(hand_figure.axes[panel])
    styles = {name.split(":")[1]: line.get_linestyle() for name, line in lines.items()}

    assert styles == {"one": "--", "both": "-"}


def test_noise_line_is_solid_and_is_no_case_of_camera_motion(
    hand_figure: Figure,
) -> None:
    # The noise is independent in each camera: its line is named by its error
    # source alone, so nothing can find it as one camera or both cameras moved.
    (name,) = lines_by_name(hand_figure.axes[0])

    assert name == "detector_noise"
    assert lines_by_name(hand_figure.axes[0])[name].get_linestyle() == "-"


def test_lines_have_one_weight(hand_figure: Figure) -> None:
    widths = {
        line.get_linewidth() for axes in hand_figure.axes for line in axes.get_lines()
    }

    assert len(widths) == 1


def test_noise_line_shows_the_rms_error_against_the_noise(hand_figure: Figure) -> None:
    line = lines_by_name(hand_figure.axes[0])["detector_noise"]

    np.testing.assert_array_equal(line.get_xdata(), [0.0, 2.0, 4.0])
    np.testing.assert_array_equal(line.get_ydata(), [0.0, 0.25, 0.75])


def test_tilt_lines_show_error_lengths_against_the_tilt_in_mrad(
    hand_figure: Figure,
) -> None:
    lines = lines_by_name(hand_figure.axes[1])

    for line in lines.values():
        np.testing.assert_allclose(
            line.get_xdata(), [0.0, 1.0, 2.0], rtol=0.0, atol=ROUND_OFF
        )
    np.testing.assert_allclose(
        lines["camera_tilt:one"].get_ydata(), [0.0, 5.0, 10.0], rtol=0.0, atol=ROUND_OFF
    )
    np.testing.assert_allclose(
        lines["camera_tilt:both"].get_ydata(),
        [0.0, 13.0, 26.0],
        rtol=0.0,
        atol=ROUND_OFF,
    )


def test_shift_lines_show_error_lengths_against_the_shift_in_mm(
    hand_figure: Figure,
) -> None:
    lines = lines_by_name(hand_figure.axes[2])

    for line in lines.values():
        np.testing.assert_array_equal(line.get_xdata(), [0.0, 3.0])
    np.testing.assert_allclose(
        lines["camera_shift:one"].get_ydata(), [0.0, 1.5], rtol=0.0, atol=ROUND_OFF
    )
    np.testing.assert_allclose(
        lines["camera_shift:both"].get_ydata(), [0.0, 2.5], rtol=0.0, atol=ROUND_OFF
    )


def test_colour_key_names_every_error_source_drawn(hand_figure: Figure) -> None:
    colour_key, _ = hand_figure.legends
    handles = colour_key.get_lines()

    assert [text.get_text() for text in colour_key.get_texts()] == [
        "detector noise (RMS of 7 trials)",
        "camera tilt",
        "camera shift",
    ]
    assert [to_hex(handle.get_color()) for handle in handles] == [
        EXPECTED_COLOURS["detector_noise"],
        EXPECTED_COLOURS["camera_tilt"],
        EXPECTED_COLOURS["camera_shift"],
    ]
    assert {handle.get_linestyle() for handle in handles} == {"-"}


def test_line_style_key_says_what_was_done_to_the_cameras(hand_figure: Figure) -> None:
    _, case_key = hand_figure.legends
    dashed, solid = case_key.get_lines()

    assert [text.get_text() for text in case_key.get_texts()] == [
        "one camera moved",
        "both cameras moved the same way",
    ]
    assert [dashed.get_linestyle(), solid.get_linestyle()] == ["--", "-"]
    assert to_hex(dashed.get_color()) == to_hex(solid.get_color())
    assert to_hex(dashed.get_color()) not in EXPECTED_COLOURS.values()


def test_words_of_the_line_style_key_are_defined_in_the_configuration_file(
    hand_figure: Figure, config_dir: Path
) -> None:
    _, case_key = hand_figure.legends
    lines = (config_dir / "figures.yaml").read_text(encoding="utf-8").splitlines()
    comments = " ".join(
        line.strip().lstrip("#").strip()
        for line in lines
        if line.strip().startswith("#")
    )

    for words in (text.get_text() for text in case_key.get_texts()):
        assert words in comments
    assert '"Both cameras moved the same way" means' in comments


def test_each_key_is_one_row_outside_the_panels(hand_figure: Figure) -> None:
    colour_key, case_key = hand_figure.legends
    axis_labels = [axes.xaxis.label for axes in hand_figure.axes]
    titles = [axes.title for axes in hand_figure.axes]

    with drawn(hand_figure) as renderer:
        rows = [
            {round(text.get_window_extent(renderer).y0) for text in key.get_texts()}
            for key in (colour_key, case_key)
        ]
        colour_key_top = colour_key.get_window_extent(renderer).y1
        case_key_bottom = case_key.get_window_extent(renderer).y0
        lowest_label = min(
            label.get_window_extent(renderer).y0 for label in axis_labels
        )
        highest_title = max(title.get_window_extent(renderer).y1 for title in titles)

    assert [len(row) for row in rows] == [1, 1]
    assert colour_key_top < lowest_label
    assert case_key_bottom > highest_title


def test_line_style_key_stands_over_the_tilt_and_shift_panels_only(
    hand_figure: Figure,
) -> None:
    # The key of the two cases of camera motion must not be read onto the
    # noise panel, so no part of it stands above that panel.
    noise_axes, tilt_axes, shift_axes = hand_figure.axes
    _, case_key = hand_figure.legends

    with drawn(hand_figure) as renderer:
        key_box = case_key.get_window_extent(renderer)
        noise_box = noise_axes.get_window_extent(renderer)
        tilt_box = tilt_axes.get_window_extent(renderer)
        shift_box = shift_axes.get_window_extent(renderer)

    assert key_box.x0 > noise_box.x1
    assert tilt_box.x0 < key_box.x0 < tilt_box.x1
    assert shift_box.x0 < key_box.x1 <= hand_figure.canvas.get_width_height()[0]


def test_figure_is_drawn_in_the_project_style(hand_figure: Figure) -> None:
    title = hand_figure.axes[0].title

    assert title.get_fontfamily() == ["DejaVu Sans"]
    assert title.get_fontweight() == "bold"
    assert hand_figure.dpi == 200


def test_drawing_leaves_the_global_settings_alone() -> None:
    before = matplotlib.rcParams.copy()

    draw_localization_figure(hand_sweep(), (1800, 760))

    assert matplotlib.rcParams.copy() == before


def test_no_text_of_the_shipped_figure_collides_or_leaves_the_image(
    shipped_sweep: LocalizationSweep, figures: FiguresConfig
) -> None:
    width_px, height_px = figures.localization.size_px
    figure = draw_localization_figure(shipped_sweep, figures.localization.size_px)

    boxes = text_boxes(figure)

    assert len(boxes) > 30
    assert colliding_texts(figure) == []
    for content, box in boxes:
        assert box.x0 >= 0.0, content
        assert box.y0 >= 0.0, content
        assert box.x1 <= width_px, content
        assert box.y1 <= height_px, content


def test_collision_check_sees_the_text_of_a_cramped_figure() -> None:
    cramped = draw_localization_figure(hand_sweep(), (900, 400))

    assert colliding_texts(cramped) != []


def test_text_is_measured_as_saved_whatever_the_users_settings(
    shipped_sweep: LocalizationSweep, figures: FiguresConfig
) -> None:
    size_px = figures.localization.size_px
    plain = text_boxes(draw_localization_figure(shipped_sweep, size_px))

    with matplotlib.rc_context({"font.size": LARGE_FONT_SIZE}):
        configured = text_boxes(draw_localization_figure(shipped_sweep, size_px))

    assert [(content, box.bounds) for content, box in configured] == [
        (content, box.bounds) for content, box in plain
    ]


# --- saving --------------------------------------------------------------


def test_saved_png_has_the_figure_size_and_resolution_and_nothing_else(
    hand_figure: Figure, tmp_path: Path
) -> None:
    path = save_png(hand_figure, tmp_path / "nested" / "figure.png")

    chunks = png_chunks(path.read_bytes())
    kinds = [kind for kind, _ in chunks]
    bodies = dict(chunks)
    assert path == tmp_path / "nested" / "figure.png"
    assert set(kinds) == BARE_PNG_CHUNKS
    assert struct.unpack(">II", bodies[b"IHDR"][:8]) == (1800, 760)
    assert struct.unpack(">IIB", bodies[b"pHYs"]) == (DOTS_PER_METRE, DOTS_PER_METRE, 1)


def test_saving_the_same_figure_twice_gives_identical_bytes(tmp_path: Path) -> None:
    # A figure never drawn before, so that its first saving is compared.
    figure = draw_localization_figure(hand_sweep(), (1800, 760))

    first = save_png(figure, tmp_path / "first.png").read_bytes()
    second = save_png(figure, tmp_path / "second.png").read_bytes()

    assert first == second


def test_saved_png_does_not_depend_on_drawings_made_before(tmp_path: Path) -> None:
    untouched = draw_localization_figure(hand_sweep(), (1800, 760))
    drawn = draw_localization_figure(hand_sweep(), (1800, 760))
    user = {"font.size": 20.0, "xtick.labelsize": 20.0, "ytick.color": "red"}

    with matplotlib.rc_context(user):
        drawn.canvas.draw()

    expected = save_png(untouched, tmp_path / "untouched.png").read_bytes()
    assert save_png(drawn, tmp_path / "drawn.png").read_bytes() == expected


def test_figures_drawn_twice_from_the_same_data_save_identically(
    tmp_path: Path,
) -> None:
    first = draw_localization_figure(hand_sweep(), (1800, 760))
    second = draw_localization_figure(hand_sweep(), (1800, 760))
    changed = draw_localization_figure(
        replace(hand_sweep(), noise_rms_error_mm=np.array([0.0, 0.25, 0.8])),
        (1800, 760),
    )

    first_bytes = save_png(first, tmp_path / "first.png").read_bytes()

    assert save_png(second, tmp_path / "second.png").read_bytes() == first_bytes
    assert save_png(changed, tmp_path / "changed.png").read_bytes() != first_bytes


def test_saved_png_does_not_depend_on_the_users_settings(
    hand_figure: Figure, tmp_path: Path
) -> None:
    plain = save_png(hand_figure, tmp_path / "plain.png").read_bytes()
    user = {"savefig.dpi": 50, "savefig.bbox": "tight", "savefig.transparent": True}

    with matplotlib.rc_context(user):
        configured = save_png(hand_figure, tmp_path / "configured.png").read_bytes()

    assert configured == plain
