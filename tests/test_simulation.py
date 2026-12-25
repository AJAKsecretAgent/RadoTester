"""The simulator and the planned dose figure: the regression tests of the E2E chain.

Lengths in mm, angles in rad. References are hand calculations, the settings
read straight from the YAML files, or plain code written here; every
comparison states its absolute tolerance.
"""

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Circle

from radotester.dose.film import film_points
from radotester.dose.kernel import dose_at_points
from radotester.dose.model import FilmPlane
from radotester.dose.volume import ball_points
from radotester.errors.imaging import draw_localization_noise
from radotester.errors.state import MachineState
from radotester.kinematics.forward import forward_kinematics
from radotester.nodes.planning import NodePlan
from radotester.simulation import (
    Simulator,
    assemble_simulator,
    delivered_display_films,
    delivered_films,
    planned_target_pose,
    simulate_e2e,
)
from radotester.transforms import FloatArray, make_transform, rotation_from_vector
from radotester.viz.dose_figure import (
    FilmView,
    colour_bar_extend,
    draw_dose_figure,
    draw_dose_panel,
    film_view,
)
from radotester.viz.figures_config import DoseFigureConfig
from radotester.viz.style import new_figure, project_style

SEED = 20244

# A phantom set up 3 to 5 mm and some 2 to 3 degrees per axis off its plan.
TARGET_SHIFT_MM = np.array([3.0, -4.0, 5.0])
TARGET_TURN_RAD = np.deg2rad([2.0, -3.0, 2.5])

# An error-free delivery follows the phantom to the round-off of the
# localisation and of the centroid, which is of the order of 1e-12 mm.
FOLLOW_TOL_MM = 1e-6

# A rigid shift of the beams is read back from the films with 1 mm pixels to
# this tolerance. Two measured effects make it up: the phantom does not move
# with the beams, so the changed attenuation carries the dose up to 1.0 %
# farther than the beams (0.020 mm for the largest shift here, 2 mm), and the
# centroid on 1 mm pixels is good to 0.003 mm.
SHIFT_TOL_MM = 0.025

# Registration biases, room frame: fractions of a pixel, whole pixels and
# oblique ones, none longer than 2 mm.
BIASES_MM = [
    (0.3, -0.4, 0.5),
    (0.1, 0.05, -0.07),
    (0.02, -0.03, 0.01),
    (1.0, 0.0, 0.0),
    (0.0, -2.0, 0.0),
    (0.0, 0.0, 2.0),
    (-1.2, 0.9, 1.1),
    (1.15, -1.15, -1.15),
]

# Registration biases smaller than a 1 mm pixel of the analysis films along
# every axis, half pixels among them: the dose moves rigidly inside a pixel.
SUB_PIXEL_BIASES_MM = [
    (0.5, 0.5, 0.5),
    (0.5, -0.3, 0.8),
    (0.3, 0.3, 0.3),
    (0.3, -0.4, 0.5),
    (0.0, 0.0, 0.5),
    (0.1, 0.05, -0.07),
]

# A rigid shift inside a pixel leaves the blur alone to this tolerance.
# Measured for the biases above: -0.0004 to +0.0026 mm; for 21 random biases
# shorter than 1 mm, at most 0.0021 mm, and the dose evaluated directly along
# the same lines changes by at most 0.0022 mm. The former reading, once per
# pixel on straight lines, changed by 0.017 to 0.063 mm for the biases above,
# at least three times this tolerance.
SUB_PIXEL_BLUR_TOL_MM = 0.005

# Standard deviation per axis of a large registration noise.
NOISE_MM = 1.5

# Agreement of two computations of the same dose, of the order of 90, by
# beams that agree to the round-off of the localisation.
DOSE_TOL = 1e-9

# The planned films are computed once at 1 mm and shown at 0.25 mm pixels.
DISPLAY_PIXELS_PER_ANALYSIS_PIXEL = 4


def displaced_target() -> FloatArray:
    """Return the pose in the room of the displaced and rotated phantom."""
    return make_transform(rotation_from_vector(TARGET_TURN_RAD), TARGET_SHIFT_MM)


def nominal_state(simulator: Simulator) -> MachineState:
    return MachineState.nominal(len(simulator.room.imaging.cameras))


def imaging_state(simulator: Simulator, **quantities: Any) -> MachineState:
    """Return a perfect machine but for the named quantities of its imaging error."""
    nominal = nominal_state(simulator)
    return replace(nominal, imaging=replace(nominal.imaging, **quantities))


def seeded_noise(simulator: Simulator, seed: int) -> Any:
    return simulator.draw_noise(np.random.default_rng(seed))


# --- the simulator -------------------------------------------------------


def test_planned_target_pose_is_the_room_frame() -> None:
    np.testing.assert_array_equal(planned_target_pose(), np.eye(4))


def test_simulator_takes_its_two_lengths_from_the_node_set_and_the_phantom(
    simulator: Simulator, config_dir: Path
) -> None:
    with (config_dir / "nodes.yaml").open(encoding="utf-8") as stream:
        nodes_yaml = yaml.safe_load(stream)
    with (config_dir / "scene.yaml").open(encoding="utf-8") as stream:
        scene_yaml = yaml.safe_load(stream)

    beam = simulator.dose.beam

    assert beam.reference_distance_mm == nodes_yaml["source_to_target_mm"]
    assert beam.phantom_radius_mm == scene_yaml["phantom"]["radius_mm"]


def test_every_node_is_delivered_with_the_same_weight(simulator: Simulator) -> None:
    node_count = len(simulator.room.nodes)

    assert np.all(simulator.room.plan.reachable)
    np.testing.assert_array_equal(simulator.weights, np.ones(node_count))
    assert not simulator.weights.flags.writeable
    assert not any(film.flags.writeable for film in simulator.planned_films)


def test_simulator_refuses_a_plan_with_an_unreachable_node(
    simulator: Simulator,
) -> None:
    room = simulator.room
    reachable = room.plan.reachable.copy()
    reachable[[3, 17]] = False
    crippled = replace(room, plan=NodePlan(room.plan.joints_rad, reachable))

    with pytest.raises(ValueError, match=r"node\(s\) \[3, 17\].*not reachable"):
        assemble_simulator(crippled, simulator.dose)


def test_noise_of_a_delivery_holds_one_acquisition_per_node(
    simulator: Simulator,
) -> None:
    room = simulator.room
    expected = draw_localization_noise(
        np.random.default_rng(SEED), room.imaging, len(room.nodes)
    )

    noise = seeded_noise(simulator, SEED)

    assert len(noise) == len(room.nodes)
    np.testing.assert_array_equal(noise.detector, expected.detector)
    np.testing.assert_array_equal(noise.position, expected.position)
    np.testing.assert_array_equal(noise.rotation, expected.rotation)


def test_delivery_refuses_noise_that_is_not_one_acquisition_per_node(
    simulator: Simulator,
) -> None:
    room = simulator.room
    short = draw_localization_noise(
        np.random.default_rng(SEED), room.imaging, len(room.nodes) - 1
    )

    with pytest.raises(ValueError, match="acquisitions"):
        simulate_e2e(simulator, nominal_state(simulator), short, planned_target_pose())


def test_planned_films_are_the_dose_of_the_planned_beams(simulator: Simulator) -> None:
    room, dose = simulator.room, simulator.dose
    T_target_source = forward_kinematics(room.arm, room.plan.joints_rad)
    weights = np.ones(len(T_target_source))

    assert len(simulator.planned_films) == len(dose.films)
    for film, planned in zip(dose.films, simulator.planned_films, strict=True):
        points_mm = film_points(film)
        expected = dose_at_points(
            dose.beam, T_target_source, weights, points_mm.reshape(-1, 3)
        )
        np.testing.assert_allclose(
            planned, expected.reshape(points_mm.shape[:2]), rtol=0.0, atol=DOSE_TOL
        )
    in_ball = dose_at_points(
        dose.beam, T_target_source, weights, ball_points(dose.ball)
    )
    assert simulator.planned_max == pytest.approx(in_ball.max(), rel=0.0, abs=DOSE_TOL)
    # Pinned: the dose of 140 unit beams, each attenuated over 100 mm.
    assert simulator.planned_max == pytest.approx(91.092, rel=0.0, abs=1e-3)


def test_planned_films_equal_an_error_free_delivery(simulator: Simulator) -> None:
    delivered = delivered_films(
        simulator,
        nominal_state(simulator),
        seeded_noise(simulator, SEED),
        planned_target_pose(),
    )

    assert len(delivered) == len(simulator.planned_films)
    for planned, film in zip(simulator.planned_films, delivered, strict=True):
        np.testing.assert_allclose(film, planned, rtol=0.0, atol=DOSE_TOL)


def test_zero_error_gives_zero_offset_wherever_the_phantom_is(
    simulator: Simulator,
) -> None:
    # The phantom is 7 mm and several degrees off its plan; the planned beams,
    # left where they were, would miss by all of that.
    noise = seeded_noise(simulator, SEED)
    planned = simulate_e2e(
        simulator, nominal_state(simulator), noise, planned_target_pose()
    )

    result = simulate_e2e(
        simulator, nominal_state(simulator), noise, displaced_target()
    )

    assert np.linalg.norm(TARGET_SHIFT_MM) > 7.0
    assert result.total_mm < FOLLOW_TOL_MM
    assert planned.total_mm < FOLLOW_TOL_MM
    assert result.penumbra_mm == pytest.approx(
        planned.penumbra_mm, rel=0.0, abs=FOLLOW_TOL_MM
    )


@pytest.mark.parametrize("bias_mm", BIASES_MM)
def test_registration_bias_shifts_the_dose_by_the_bias(
    simulator: Simulator, bias_mm: tuple[float, float, float]
) -> None:
    state = imaging_state(simulator, registration_bias_mm=np.array(bias_mm))

    result = simulate_e2e(
        simulator, state, seeded_noise(simulator, SEED), planned_target_pose()
    )

    np.testing.assert_allclose(result.offset_mm, bias_mm, rtol=0.0, atol=SHIFT_TOL_MM)


@pytest.mark.parametrize("bias_mm", BIASES_MM)
def test_registration_bias_is_seen_in_the_frame_of_a_rotated_phantom(
    simulator: Simulator, bias_mm: tuple[float, float, float]
) -> None:
    # The bias is a room vector d; the films turn with the phantom, so they
    # read R^T d, with R the orientation of the phantom in the room.
    T_room_target = displaced_target()
    expected_mm = T_room_target[:3, :3].T @ np.array(bias_mm)
    state = imaging_state(simulator, registration_bias_mm=np.array(bias_mm))

    result = simulate_e2e(
        simulator, state, seeded_noise(simulator, SEED), T_room_target
    )

    np.testing.assert_allclose(
        result.offset_mm, expected_mm, rtol=0.0, atol=SHIFT_TOL_MM
    )


def test_rotated_phantom_tells_the_target_frame_from_the_room_frame(
    simulator: Simulator,
) -> None:
    # For a 2 mm bias and a phantom turned by 2 to 3 degrees per axis, the room
    # vector and the target vector differ by 0.14 mm: far outside the tolerance.
    bias_mm = np.array([0.0, 0.0, 2.0])
    T_room_target = displaced_target()
    state = imaging_state(simulator, registration_bias_mm=bias_mm)

    result = simulate_e2e(
        simulator, state, seeded_noise(simulator, SEED), T_room_target
    )

    in_target_mm = T_room_target[:3, :3].T @ bias_mm
    assert np.max(np.abs(in_target_mm - bias_mm)) > 4.0 * SHIFT_TOL_MM
    assert np.max(np.abs(result.offset_mm - in_target_mm)) < SHIFT_TOL_MM
    assert np.max(np.abs(result.offset_mm - bias_mm)) > 4.0 * SHIFT_TOL_MM


@pytest.mark.parametrize("seed", [SEED, SEED + 1, SEED + 2, SEED + 3])
def test_random_registration_error_blurs_the_dose_without_shifting_it(
    simulator: Simulator, seed: int
) -> None:
    # Each of the 140 beams is shifted by its own draw of 1.5 mm per axis. The
    # centroid moves by about 1.27 sigma / sqrt(N) per axis, 0.16 mm at 1.5 mm
    # for 140 beams, and not by the mean of the draws, sigma / sqrt(N): each
    # beam constrains only the two axes across it. Meanwhile the edge of the
    # dose widens. Between the levels of the blur metric, 80 % and 50 %, it is
    # 2.77 mm wide in the plan: the mean of 2.707 mm on the axial and 2.838 mm
    # on the sagittal film. Random error adds 0.43 to 0.59 mm over twenty
    # seeds tried, at least forty times what a constant error of the same
    # size adds (the next test).
    planned_penumbra_mm = simulate_e2e(
        simulator,
        nominal_state(simulator),
        seeded_noise(simulator, seed),
        planned_target_pose(),
    ).penumbra_mm
    state = imaging_state(simulator, registration_noise_mm=NOISE_MM)

    result = simulate_e2e(
        simulator, state, seeded_noise(simulator, seed), planned_target_pose()
    )

    assert simulator.dose.metric.penumbra_levels == (0.8, 0.5)
    assert planned_penumbra_mm == pytest.approx(2.7725, rel=0.0, abs=1e-3)
    assert result.total_mm < NOISE_MM / 2.0
    assert result.penumbra_mm > planned_penumbra_mm + 0.35


def test_systematic_error_of_the_same_size_shifts_the_dose_without_blurring_it(
    simulator: Simulator,
) -> None:
    # The counterpart of the test above: a constant 1.5 mm error moves the
    # dose by 1.5 mm and leaves its edge within 0.02 mm of the planned width
    # (measured: 0.0095 mm wider, because the sagittal film, fixed in the
    # phantom, now cuts the shifted dose 1.5 mm off its centre).
    noise = seeded_noise(simulator, SEED)
    planned = simulate_e2e(
        simulator, nominal_state(simulator), noise, planned_target_pose()
    )
    state = imaging_state(
        simulator, registration_bias_mm=np.array([NOISE_MM, 0.0, 0.0])
    )

    result = simulate_e2e(simulator, state, noise, planned_target_pose())

    assert result.total_mm == pytest.approx(NOISE_MM, rel=0.0, abs=SHIFT_TOL_MM)
    assert abs(result.penumbra_mm - planned.penumbra_mm) < 0.02


@pytest.mark.parametrize("bias_mm", SUB_PIXEL_BIASES_MM)
def test_blur_does_not_depend_on_where_the_dose_sits_inside_a_pixel(
    simulator: Simulator, bias_mm: tuple[float, float, float]
) -> None:
    noise = seeded_noise(simulator, SEED)
    planned = simulate_e2e(
        simulator, nominal_state(simulator), noise, planned_target_pose()
    )
    state = imaging_state(simulator, registration_bias_mm=np.array(bias_mm))

    result = simulate_e2e(simulator, state, noise, planned_target_pose())

    assert max(np.abs(bias_mm)) < simulator.dose.films[0].pixel_mm
    np.testing.assert_allclose(result.offset_mm, bias_mm, rtol=0.0, atol=SHIFT_TOL_MM)
    assert result.penumbra_mm == pytest.approx(
        planned.penumbra_mm, rel=0.0, abs=SUB_PIXEL_BLUR_TOL_MM
    )


def test_simulation_is_fixed_by_the_seed_of_its_noise(simulator: Simulator) -> None:
    state = imaging_state(
        simulator,
        pixel_noise_px=0.5,
        registration_noise_mm=0.5,
        registration_noise_rad=2e-3,
    )
    T_room_target = displaced_target()

    first = simulate_e2e(simulator, state, seeded_noise(simulator, SEED), T_room_target)
    again = simulate_e2e(simulator, state, seeded_noise(simulator, SEED), T_room_target)
    other = simulate_e2e(
        simulator, state, seeded_noise(simulator, SEED + 1), T_room_target
    )

    assert first.offset_mm.tobytes() == again.offset_mm.tobytes()
    assert first.penumbra_mm == again.penumbra_mm
    assert not np.array_equal(first.offset_mm, other.offset_mm)
    assert first.penumbra_mm != other.penumbra_mm


def test_display_films_show_the_same_delivery_on_finer_pixels(
    simulator: Simulator,
) -> None:
    state = imaging_state(
        simulator,
        registration_noise_mm=0.5,
        registration_bias_mm=np.array([1.0, -0.5, 0.7]),
    )
    noise = seeded_noise(simulator, SEED)
    step = DISPLAY_PIXELS_PER_ANALYSIS_PIXEL

    coarse = delivered_films(simulator, state, noise, displaced_target())
    fine = delivered_display_films(simulator, state, noise, displaced_target())

    assert len(fine) == len(simulator.dose.display_films)
    for film, dose, analysed in zip(
        simulator.dose.display_films, fine, coarse, strict=True
    ):
        count = film.pixel_centres_mm.size
        assert dose.shape == (count, count)
        # Every fourth display pixel centre is an analysis pixel centre.
        np.testing.assert_allclose(
            dose[::step, ::step], analysed, rtol=0.0, atol=DOSE_TOL
        )


# --- the dose figure -----------------------------------------------------

# A hand-made dose: a cone of height 50 and base radius 40 mm whose tip is at
# this film position, on a pixel centre. Its 70 % isodose is the circle of
# radius 0.3 * 40 = 12 mm about the tip, and by symmetry its centroid is the tip.
CONE_TIP_MM = np.array([3.0, -2.0])
CONE_HEIGHT = 50.0
CONE_RADIUS_MM = 40.0
REFERENCE_MAX = 100.0
ISODOSE_LEVEL = 0.7
ISODOSE_RADIUS_MM = 12.0
BALL_RADIUS_MM = 15.0

FIGURE_CONFIG = DoseFigureConfig(size_px=(1200, 620), tick_step_mm=20.0)


def hand_film(name: str, axes: tuple[int, int]) -> FilmPlane:
    """Return a film of 1 mm pixels, 81 a side, along two axes of the target frame."""
    u_axis, v_axis = np.eye(3)[list(axes)]
    return FilmPlane(name, u_axis, v_axis, half_width_mm=40.0, pixel_mm=1.0)


def cone_dose(film: FilmPlane) -> FloatArray:
    """Return the hand-made cone on ``film``, rows along v and columns along u."""
    centres_mm = film.pixel_centres_mm
    u_mm, v_mm = np.meshgrid(centres_mm, centres_mm)
    distance_mm = np.hypot(u_mm - CONE_TIP_MM[0], v_mm - CONE_TIP_MM[1])
    cone: FloatArray = CONE_HEIGHT * np.maximum(1.0 - distance_mm / CONE_RADIUS_MM, 0.0)
    return cone


def hand_views() -> list[FilmView]:
    films = [hand_film("axial", (0, 2)), hand_film("sagittal", (1, 2))]
    return [
        film_view(film, cone_dose(film), REFERENCE_MAX, ISODOSE_LEVEL) for film in films
    ]


@pytest.fixture(scope="module")
def hand_figure() -> Figure:
    return draw_dose_figure(hand_views(), BALL_RADIUS_MM, FIGURE_CONFIG)


def artist_named(axes: Axes, name: str) -> Any:
    """Return the one artist of a panel that was drawn under ``name``."""
    (artist,) = [child for child in axes.get_children() if child.get_gid() == name]
    return artist


def test_film_view_scales_the_dose_and_finds_its_centroid() -> None:
    film = hand_film("axial", (0, 2))

    view = film_view(film, cone_dose(film), REFERENCE_MAX, ISODOSE_LEVEL)

    assert view.fraction.max() == pytest.approx(0.5, rel=0.0, abs=1e-12)
    np.testing.assert_allclose(
        view.fraction * REFERENCE_MAX, cone_dose(film), rtol=0.0, atol=1e-12
    )
    np.testing.assert_allclose(view.centroid_mm, CONE_TIP_MM, rtol=0.0, atol=1e-9)
    assert view.isodose_level == ISODOSE_LEVEL
    assert not view.fraction.flags.writeable


def test_dose_figure_has_one_panel_per_film_and_a_colour_bar(
    hand_figure: Figure,
) -> None:
    axial, sagittal, colour_bar = hand_figure.axes

    assert hand_figure.canvas.get_width_height() == FIGURE_CONFIG.size_px
    # The project style sets titles at the left of their panel.
    assert axial.get_title(loc="left") == "Axial film: target x-z plane"
    assert sagittal.get_title(loc="left") == "Sagittal film: target y-z plane"
    assert (axial.get_xlabel(), axial.get_ylabel()) == (
        "target x (mm)",
        "target z (mm)",
    )
    assert (sagittal.get_xlabel(), sagittal.get_ylabel()) == (
        "target y (mm)",
        "target z (mm)",
    )
    assert colour_bar.get_ylabel() == "dose (fraction of the planned maximum)"


@pytest.mark.parametrize("panel", [0, 1])
def test_panel_shows_the_dose_as_a_fraction_on_the_shared_scale(
    hand_figure: Figure, panel: int
) -> None:
    axes = hand_figure.axes[panel]
    view = hand_views()[panel]

    image = artist_named(axes, "dose")

    np.testing.assert_array_equal(image.get_array(), view.fraction)
    assert image.get_clim() == (0.0, 1.0)
    # Pixel centres run from -40 to 40 mm, so the image reaches half a pixel on.
    assert image.get_extent() == [-40.5, 40.5, -40.5, 40.5]
    assert image.origin == "lower"
    assert axes.get_aspect() == 1.0
    np.testing.assert_array_equal(axes.get_xticks(), [-40.0, -20.0, 0.0, 20.0, 40.0])
    np.testing.assert_array_equal(axes.get_yticks(), [-40.0, -20.0, 0.0, 20.0, 40.0])


@pytest.mark.parametrize("panel", [0, 1])
def test_panel_marks_the_isodose_line_the_ball_and_the_centroid(
    hand_figure: Figure, panel: int
) -> None:
    axes = hand_figure.axes[panel]

    isodose = artist_named(axes, "isodose")
    ball = artist_named(axes, "target_ball")
    centroid = artist_named(axes, "centroid")

    # 70 % of the film's own maximum of 0.5, and not of the scale's maximum.
    np.testing.assert_allclose(isodose.levels, [0.35], rtol=0.0, atol=1e-12)
    (path,) = isodose.get_paths()
    radii_mm = np.linalg.norm(path.vertices - CONE_TIP_MM, axis=1)
    # The line is interpolated linearly across 1 mm pixels of a cone.
    np.testing.assert_allclose(radii_mm, ISODOSE_RADIUS_MM, rtol=0.0, atol=0.05)
    assert isinstance(ball, Circle)
    assert ball.get_center() == (0.0, 0.0)
    assert ball.get_radius() == BALL_RADIUS_MM
    assert not ball.get_fill()
    assert ball.get_linestyle() == "--"
    np.testing.assert_allclose(centroid.get_xdata(), CONE_TIP_MM[:1], atol=1e-9)
    np.testing.assert_allclose(centroid.get_ydata(), CONE_TIP_MM[1:], atol=1e-9)
    assert centroid.get_marker() == "+"


def test_colour_bar_runs_from_no_dose_to_the_reference_maximum(
    hand_figure: Figure,
) -> None:
    colour_bar = hand_figure.axes[2]

    assert colour_bar.get_ylim() == (0.0, 1.0)


@pytest.mark.parametrize(
    ("reference_max", "extend"),
    [
        # The cone is 50 high: half the scale, exactly the scale, and a
        # quarter above it.
        (REFERENCE_MAX, "neither"),
        (CONE_HEIGHT, "neither"),
        (40.0, "max"),
    ],
)
def test_colour_bar_points_upward_when_a_dose_exceeds_the_reference_maximum(
    reference_max: float, extend: str
) -> None:
    films = [hand_film("axial", (0, 2)), hand_film("sagittal", (1, 2))]
    views = [
        film_view(films[0], cone_dose(films[0]), REFERENCE_MAX, ISODOSE_LEVEL),
        film_view(films[1], cone_dose(films[1]), reference_max, ISODOSE_LEVEL),
    ]

    figure = draw_dose_figure(views, BALL_RADIUS_MM, FIGURE_CONFIG)

    image = artist_named(figure.axes[0], "dose")
    assert views[1].fraction.max() == pytest.approx(
        CONE_HEIGHT / reference_max, rel=0.0, abs=1e-12
    )
    assert colour_bar_extend(views) == extend
    assert image.colorbar.extend == extend
    # The scale itself does not move: the excess takes the colour of 1.
    assert image.get_clim() == (0.0, 1.0)


def test_colour_bar_takes_round_off_above_the_reference_maximum_as_on_the_scale(
    simulator: Simulator,
) -> None:
    # The planned display films peak at 1.000000000000001 of the planned
    # maximum, which is found on the 1 mm lattice of the ball: round-off, not
    # a dose above the plan.
    film = hand_film("axial", (0, 2))
    above = float(np.nextafter(1.0, 2.0))
    rounded = film_view(film, cone_dose(film) * above, CONE_HEIGHT, ISODOSE_LEVEL)
    dose = simulator.dose
    planned = [
        film_view(film, on_film, simulator.planned_max, dose.metric.isodose_level)
        for film, on_film in zip(dose.films, simulator.planned_films, strict=True)
    ]

    assert rounded.fraction.max() > 1.0
    assert colour_bar_extend([rounded]) == "neither"
    assert colour_bar_extend(planned) == "neither"


@pytest.mark.parametrize(
    ("excess", "extend"),
    # The colour scale has 256 steps, so 1/256 is the smallest excess a panel
    # could show: a quarter of a step stays on the scale, two steps do not.
    [(0.25 / 256, "neither"), (2.0 / 256, "max")],
)
def test_colour_bar_points_upward_only_for_an_excess_the_scale_could_show(
    excess: float, extend: str
) -> None:
    film = hand_film("axial", (0, 2))
    view = film_view(film, cone_dose(film) * (1.0 + excess), CONE_HEIGHT, ISODOSE_LEVEL)

    assert view.fraction.max() == pytest.approx(1.0 + excess, rel=0.0, abs=1e-12)
    assert colour_bar_extend([view]) == extend


def test_colour_bar_is_as_tall_as_the_panels_and_stands_beside_them(
    hand_figure: Figure,
) -> None:
    axial, sagittal, colour_bar = hand_figure.axes
    hand_figure.draw_without_rendering()

    bar, panel = colour_bar.get_position(), axial.get_position()

    # Positions are fractions of the figure; 1e-9 of it is far below a pixel.
    assert bar.y0 == pytest.approx(panel.y0, rel=0.0, abs=1e-9)
    assert bar.height == pytest.approx(panel.height, rel=0.0, abs=1e-9)
    assert sagittal.get_position().height == pytest.approx(
        panel.height, rel=0.0, abs=1e-9
    )
    assert bar.x0 > sagittal.get_position().x1


def test_key_names_the_three_marks_with_their_level_and_radius(
    hand_figure: Figure,
) -> None:
    (legend,) = hand_figure.legends

    assert [text.get_text() for text in legend.get_texts()] == [
        "70% of the film's maximum dose",
        "target ball, radius 15 mm",
        "centroid of the dose in excess of 70%",
    ]


def test_panel_can_be_drawn_alone_on_any_axes() -> None:
    view = hand_views()[1]
    with project_style():
        figure = new_figure((600, 600))
        axes = figure.subplots()

        image = draw_dose_panel(axes, view, BALL_RADIUS_MM, 10.0)

    assert image is artist_named(axes, "dose")
    assert axes.get_ylabel() == "target z (mm)"
    np.testing.assert_array_equal(axes.get_xticks(), np.arange(-40.0, 41.0, 10.0))


def test_planned_dose_is_centred_and_encloses_the_ball(simulator: Simulator) -> None:
    dose = simulator.dose

    views = [
        film_view(film, planned, simulator.planned_max, dose.metric.isodose_level)
        for film, planned in zip(dose.films, simulator.planned_films, strict=True)
    ]

    for view in views:
        assert 0.9 < view.fraction.max() <= 1.0
        # The plan is centred to within 1 mm: beams from above only, attenuated,
        # pull the centroid 0.96 mm toward +z, the v axis of both films, and
        # leave it within 0.01 mm of the centre along x and y.
        assert abs(view.centroid_mm[0]) < 0.01
        assert 0.9 < view.centroid_mm[1] < 1.0
        centres_mm = view.film.pixel_centres_mm
        u_mm, v_mm = np.meshgrid(centres_mm, centres_mm)
        in_ball = np.hypot(u_mm, v_mm) <= dose.ball.radius_mm
        assert np.all(view.fraction[in_ball] > dose.metric.isodose_level)
