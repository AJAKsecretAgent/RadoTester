"""Dose model, virtual films, end-to-end metric and target coverage.

Lengths in mm. References are hand calculations or plain scalar code written
here; every comparison states its tolerance.
"""

import math
from dataclasses import replace
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from radotester.dose.e2e import E2EResult, measure_e2e
from radotester.dose.film import (
    film_dose,
    film_points,
    isodose_centroid_mm,
    penumbra_width_mm,
)
from radotester.dose.kernel import dose_at_points
from radotester.dose.model import (
    BeamModel,
    DoseConfig,
    DoseModel,
    E2EMetric,
    FilmPlane,
    TargetBall,
    dose_model,
    load_dose_config,
)
from radotester.dose.volume import ball_points, target_coverage
from radotester.nodes.nodeset import NodeSet, node_tool_poses
from radotester.room import Room
from radotester.transforms import FloatArray

# Agreement of the vectorised kernel with the scalar reference: round-off of a
# dozen float64 operations on lengths of up to 1000 mm.
KERNEL_RTOL = 1e-9

# Width of the 80-20 % band of a Gaussian edge in standard deviations, from
# the standard library and not from the code under test: 1.6832.
EDGE_WIDTH_SIGMAS = NormalDist().inv_cdf(0.8) - NormalDist().inv_cdf(0.2)

# A beam with every term at a plain value, for isolating one term at a time.
PLAIN_BEAM = BeamModel(
    reference_distance_mm=800.0,
    field_radius_mm=15.0,
    penumbra_sigma_mm=2.0,
    attenuation_per_mm=0.005,
    phantom_radius_mm=100.0,
)

# A field so wide that the profile is one everywhere in the phantom.
WIDE_FIELD_MM = 1.0e6

# Step of the dose profiles of the blur, in pixels: the value of dose.yaml.
PROFILE_STEP_PX = 0.1

# The soft-edged disc of ``disc_film`` is 0.5 erfc((d - 10) / 2.5) at the
# distance d from its centre: 0.5 at d = 10 mm and 0.8 where erfc is 1.6,
# which is 0.59512 of the 2.5 mm nearer (the complementary error function
# of -0.59512 is 1.6). Its 80-50 % width is 2.5 * 0.59512 = 1.4878 mm
# wherever the disc lies on the film.
DISC_WIDTH_MM = 1.4878

SHIFTS_MM = [
    (0.3, -0.4, 0.5),
    (0.1, 0.05, -0.07),
    (0.02, -0.03, 0.01),
    (1.0, 0.0, 0.0),
    (0.0, 0.0, 2.0),
    (-1.2, 0.9, 1.1),
    (1.15, -1.15, -1.15),
]


def pose_toward(source_mm: Any, aim_mm: Any = (0.0, 0.0, 0.0)) -> FloatArray:
    """Return ``T_target_source`` (1, 4, 4) of a beam from a source to an aim point."""
    return node_tool_poses(NodeSet(np.array([source_mm]), np.array([aim_mm])))


def entry_distance_mm(
    source_mm: FloatArray, point_mm: FloatArray, radius: float
) -> float:
    """Return how far from the source the ray to a point enters the phantom.

    Found by bisection on the distance from the phantom centre, between the
    source (outside) and the foot of the perpendicular from the centre onto
    the ray or the point itself, whichever comes first (inside).
    """
    path_mm = float(np.linalg.norm(point_mm - source_mm))
    direction = (point_mm - source_mm) / path_mm
    outside, inside = 0.0, min(path_mm, float(-source_mm @ direction))
    for _ in range(200):
        middle = 0.5 * (outside + inside)
        if np.linalg.norm(source_mm + middle * direction) > radius:
            outside = middle
        else:
            inside = middle
    return inside


def scalar_dose(beam: BeamModel, T_target_source: FloatArray, point_mm: Any) -> float:
    """Return the dose of one beam of unit weight at one point, the plain way."""
    source_mm = T_target_source[:3, 3]
    axis = T_target_source[:3, 2]
    offset_mm = np.asarray(point_mm, dtype=float) - source_mm
    along_mm = float(offset_mm @ axis)
    off_axis_mm = float(np.linalg.norm(offset_mm - along_mm * axis))
    at_reference_mm = off_axis_mm * beam.reference_distance_mm / along_mm
    profile = 0.5 * math.erfc(
        (at_reference_mm - beam.field_radius_mm)
        / (math.sqrt(2.0) * beam.penumbra_sigma_mm)
    )
    depth_mm = float(np.linalg.norm(offset_mm)) - entry_distance_mm(
        source_mm, np.asarray(point_mm, dtype=float), beam.phantom_radius_mm
    )
    return (
        profile
        * (beam.reference_distance_mm / along_mm) ** 2
        * math.exp(-beam.attenuation_per_mm * depth_mm)
    )


def shifted(T_target_source: FloatArray, shift_mm: Any) -> FloatArray:
    """Return the poses with every source moved rigidly by ``shift_mm``."""
    moved = T_target_source.copy()
    moved[:, :3, 3] += np.asarray(shift_mm)
    return moved


def disc_film(film: FilmPlane, centre_mm: Any, radius_mm: float = 10.0) -> FloatArray:
    """Return a round, soft-edged analytic dose blob centred at film (u, v)."""
    centres_mm = film.pixel_centres_mm
    distance_mm = np.hypot(
        centres_mm[np.newaxis, :] - centre_mm[0],
        centres_mm[:, np.newaxis] - centre_mm[1],
    )
    return np.array(
        [[0.5 * math.erfc((d - radius_mm) / 2.5) for d in row] for row in distance_mm]
    )


@pytest.fixture(scope="session")
def dose_config(config_dir: Path) -> DoseConfig:
    return load_dose_config(config_dir / "dose.yaml")


@pytest.fixture(scope="session")
def model(room: Room, dose_config: DoseConfig) -> DoseModel:
    return dose_model(
        dose_config,
        room.node_config.source_to_target_mm,
        room.scene_config.phantom.radius_mm,
    )


@pytest.fixture(scope="session")
def poses(room: Room) -> FloatArray:
    """Beam poses of the shipped node set; target and room frames coincide."""
    return node_tool_poses(room.nodes)


@pytest.fixture(scope="session")
def planned(model: DoseModel, poses: FloatArray) -> list[FloatArray]:
    weights = np.ones(len(poses))
    return [film_dose(model.beam, poses, weights, film) for film in model.films]


# --- Kernel -----------------------------------------------------------------------


def test_dose_matches_scalar_reference(model: DoseModel, poses: FloatArray) -> None:
    rng = np.random.default_rng(7)
    some = poses[::20]
    weights = rng.uniform(0.5, 2.0, len(some))
    directions = rng.standard_normal((40, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    points = np.vstack(
        [
            np.zeros((1, 3)),
            directions * rng.uniform(0.0, 95.0, (40, 1)),
            [[15.0, 0.0, 0.0], [0.0, -15.0, 3.0], [0.0, 0.0, 99.0], [0.0, 60.0, -70.0]],
        ]
    )

    dose = dose_at_points(model.beam, some, weights, points)

    expected = [
        sum(
            w * scalar_dose(model.beam, T_target_source, p)
            for w, T_target_source in zip(weights, some, strict=True)
        )
        for p in points
    ]
    assert dose.shape == (len(points),)
    np.testing.assert_allclose(dose, expected, rtol=KERNEL_RTOL, atol=0.0)


@pytest.mark.parametrize("depth_mm", [20.0, 100.0, 170.0])
def test_single_beam_on_axis_at_the_edge_and_off_axis(depth_mm: float) -> None:
    # Beam along -z from 800 mm above the centre; the points sit at one depth
    # below the top of the phantom, at distance z from the source.
    T_target_source = pose_toward((0.0, 0.0, 800.0))
    height = PLAIN_BEAM.phantom_radius_mm - depth_mm
    z = 800.0 - height
    edge = PLAIN_BEAM.field_radius_mm * z / 800.0
    points = np.array(
        [
            [0.0, 0.0, height],
            [edge, 0.0, height],
            [0.0, -edge, height],
            [9.0, 12.0, height],
        ]
    )

    dose = dose_at_points(PLAIN_BEAM, T_target_source, np.array([3.0]), points)

    on_axis = 3.0 * (800.0 / z) ** 2 * math.exp(-0.005 * depth_mm)
    assert dose[0] == pytest.approx(on_axis, rel=1e-9)
    # Half of the axis value at the field edge, apart from the slightly
    # shorter path through the round phantom, which the reference includes.
    for index in (1, 2, 3):
        assert dose[index] == pytest.approx(
            3.0 * scalar_dose(PLAIN_BEAM, T_target_source[0], points[index]),
            rel=KERNEL_RTOL,
        )
    unattenuated = replace(PLAIN_BEAM, attenuation_per_mm=0.0)
    bare = dose_at_points(unattenuated, T_target_source, np.array([3.0]), points)
    assert bare[1] == pytest.approx(0.5 * 3.0 * (800.0 / z) ** 2, rel=1e-9)
    assert bare[2] == pytest.approx(bare[1], rel=1e-9)


def test_inverse_square_alone() -> None:
    beam = replace(PLAIN_BEAM, field_radius_mm=WIDE_FIELD_MM, attenuation_per_mm=0.0)
    T_target_source = pose_toward((0.0, 0.0, 800.0))
    points = np.array(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 50.0], [0.0, 0.0, -80.0], [30.0, -40.0, 50.0]]
    )

    dose = dose_at_points(beam, T_target_source, np.array([1.0]), points)

    # The distance counts along the axis: 800, 750, 880 and again 750 mm.
    expected = [1.0, (800.0 / 750.0) ** 2, (800.0 / 880.0) ** 2, (800.0 / 750.0) ** 2]
    np.testing.assert_allclose(dose, expected, rtol=1e-12, atol=0.0)


def test_attenuation_alone() -> None:
    beam = replace(PLAIN_BEAM, field_radius_mm=WIDE_FIELD_MM)
    T_target_source = pose_toward((0.0, 0.0, 800.0))
    # On the axis the depth is 100 mm minus the height. The last point is
    # reached along a slanted ray whose depth is found by bisection.
    points = np.array(
        [[0.0, 0.0, 90.0], [0.0, 0.0, 0.0], [0.0, 0.0, -60.0], [60.0, 0.0, 0.0]]
    )
    slanted = math.hypot(60.0, 800.0) - entry_distance_mm(
        T_target_source[0, :3, 3], points[3], 100.0
    )

    dose = dose_at_points(beam, T_target_source, np.array([1.0]), points)

    inverse_square = (800.0 / (800.0 - points[:, 2])) ** 2
    depths = np.array([10.0, 100.0, 160.0, slanted])
    # By hand: the ray (60 t, 0, 800 - 800 t) meets the sphere where
    # 643600 t^2 - 1280000 t + 630000 = 0, at t = 0.894530; the depth is the
    # rest of its 802.247 mm, 84.613 mm.
    assert slanted == pytest.approx(84.613, abs=1e-3)
    np.testing.assert_allclose(
        dose / inverse_square, np.exp(-0.005 * depths), rtol=1e-9, atol=0.0
    )


@pytest.mark.parametrize("distance_mm", [400.0, 800.0, 1100.0])
def test_field_radius_grows_with_the_distance_from_the_source(
    distance_mm: float,
) -> None:
    # A phantom large enough to hold points at very different distances.
    beam = replace(PLAIN_BEAM, attenuation_per_mm=0.0, phantom_radius_mm=500.0)
    T_target_source = pose_toward((0.0, 0.0, 800.0))
    height = 800.0 - distance_mm
    radii = np.linspace(0.0, 40.0, 4001)
    points = np.column_stack([radii, np.zeros_like(radii), np.full_like(radii, height)])

    dose = dose_at_points(beam, T_target_source, np.array([1.0]), points)

    half_radius = radii[np.argmin(np.abs(dose - 0.5 * dose[0]))]
    assert half_radius == pytest.approx(15.0 * distance_mm / 800.0, abs=0.011)
    # The edge widens in the same proportion: 80 % to 20 % of the axis value.
    band = (
        radii[np.argmin(np.abs(dose - 0.2 * dose[0]))]
        - radii[np.argmin(np.abs(dose - 0.8 * dose[0]))]
    )
    assert band == pytest.approx(
        EDGE_WIDTH_SIGMAS * 2.0 * distance_mm / 800.0, abs=0.025
    )


def test_point_outside_the_phantom_is_refused() -> None:
    T_target_source = pose_toward((0.0, 0.0, 800.0))
    inside = np.array([[0.0, 0.0, 99.9]])
    outside = np.array([[0.0, 0.0, 0.0], [0.0, 80.0, 61.0]])

    assert dose_at_points(PLAIN_BEAM, T_target_source, np.array([1.0]), inside)[0] > 0.0
    with pytest.raises(ValueError, match="outside the phantom"):
        dose_at_points(PLAIN_BEAM, T_target_source, np.array([1.0]), outside)


def test_bad_beams_and_weights_are_refused() -> None:
    points = np.zeros((1, 3))
    # Aimed sideways: the phantom is not wholly ahead of the source.
    sideways = pose_toward((0.0, 0.0, 800.0), (800.0, 0.0, 800.0))

    with pytest.raises(ValueError, match="ahead of every source"):
        dose_at_points(PLAIN_BEAM, sideways, np.array([1.0]), points)
    with pytest.raises(ValueError, match="one weight per beam"):
        dose_at_points(PLAIN_BEAM, pose_toward((0.0, 0.0, 800.0)), np.ones(2), points)
    with pytest.raises(ValueError, match="shape"):
        dose_at_points(PLAIN_BEAM, np.eye(4), np.ones(1), points)


@pytest.mark.parametrize(
    "change",
    [
        {"field_radius_mm": 0.0},
        {"penumbra_sigma_mm": -1.0},
        {"attenuation_per_mm": -0.001},
        {"phantom_radius_mm": float("nan")},
    ],
)
def test_beam_model_rejects_bad_values(change: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="must be finite"):
        replace(PLAIN_BEAM, **change)


# --- Films ------------------------------------------------------------------------


def test_film_points_layout_and_axes(model: DoseModel) -> None:
    axial, sagittal = model.films
    centres = axial.pixel_centres_mm

    axial_points = film_points(axial)
    sagittal_points = film_points(sagittal)

    np.testing.assert_array_equal(centres, np.arange(-40.0, 41.0))
    assert (axial.name, sagittal.name) == ("axial", "sagittal")
    assert axial_points.shape == sagittal_points.shape == (81, 81, 3)
    # Rows run along v and columns along u: axial (u, v) = (x, z), sagittal
    # (u, v) = (y, z). Both films hold the anterior-posterior axis z.
    np.testing.assert_array_equal(axial_points[40, 40], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(axial_points[3, 70], [centres[70], 0.0, centres[3]])
    np.testing.assert_array_equal(
        sagittal_points[3, 70], [0.0, centres[70], centres[3]]
    )
    np.testing.assert_array_equal(axial_points[::-1, ::-1], -axial_points)
    assert film_points(model.display_films[0]).shape == (321, 321, 3)
    np.testing.assert_array_equal(film_points(model.display_films[1])[160, 160], 0.0)


def test_film_dose_is_the_dose_at_the_film_points(model: DoseModel) -> None:
    # One beam along -y, the normal of the axial film, aimed at x = 12,
    # z = -7: on that film its maximum lies at column u = 12 and row v = -7.
    T_target_source = pose_toward((12.0, 800.0, -7.0), (12.0, 0.0, -7.0))
    weights = np.array([1.0])
    axial, sagittal = model.films

    dose = film_dose(model.beam, T_target_source, weights, axial)

    assert dose.shape == (81, 81)
    # Within 1 % of the maximum, which lies off the axis where the path
    # through the round phantom is shorter.
    assert dose[40 - 7, 40 + 12] == pytest.approx(dose.max(), rel=0.01)
    assert dose[40 - 7, 40 + 12] > 100.0 * dose[40 + 12, 40 - 7]
    for film in (axial, sagittal):
        points = film_points(film)
        for row, column in ((0, 0), (33, 52), (80, 5)):
            assert film_dose(model.beam, T_target_source, weights, film)[
                row, column
            ] == pytest.approx(
                scalar_dose(model.beam, T_target_source[0], points[row, column]),
                rel=KERNEL_RTOL,
            )


def test_film_plane_rejects_a_fractional_pixel_count() -> None:
    axis = np.eye(3)
    with pytest.raises(ValueError, match="whole number of pixels"):
        FilmPlane("odd", axis[0], axis[1], half_width_mm=40.0, pixel_mm=0.3)


def test_film_plane_counts_whole_pixels_to_the_round_off_of_the_division() -> None:
    # 42 / 0.7 is 60.00000000000001 in floating point, and 60 pixels all the
    # same: 121 pixel centres from -42 to 42 mm.
    axis = np.eye(3)
    assert not (42.0 / 0.7).is_integer()

    film = FilmPlane("fine", axis[0], axis[1], half_width_mm=42.0, pixel_mm=0.7)

    centres = film.pixel_centres_mm
    assert centres.size == 121
    np.testing.assert_allclose(centres[[0, 60, -1]], [-42.0, 0.0, 42.0], atol=1e-12)
    with pytest.raises(ValueError, match="whole number of pixels"):
        FilmPlane("odd", axis[0], axis[1], half_width_mm=42.0, pixel_mm=0.8)


@pytest.mark.parametrize(
    ("u_axis", "v_axis"),
    [
        ((2.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ((1.0, 0.0, 0.0), (0.0, 0.0, 0.99)),
        ((1.0, 0.0, 0.0), (1.0, 0.0, 1.0)),
        ((1.0, 0.0, 0.0), (0.6, 0.0, 0.8)),
        ((1.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
    ],
)
def test_film_plane_rejects_axes_that_are_not_unit_vectors_at_right_angles(
    u_axis: tuple[float, float, float], v_axis: tuple[float, float, float]
) -> None:
    with pytest.raises(ValueError, match="unit vectors at right angles"):
        FilmPlane("bad", u_axis, v_axis, half_width_mm=40.0, pixel_mm=1.0)


def test_film_plane_accepts_any_pair_of_unit_axes_at_right_angles() -> None:
    # A film turned by 30 degrees about the y axis: (cos, 0, sin) and
    # (-sin, 0, cos), to the round-off of the two functions.
    angle = math.radians(30.0)
    u_axis = (math.cos(angle), 0.0, math.sin(angle))
    v_axis = (-math.sin(angle), 0.0, math.cos(angle))

    film = FilmPlane("turned", u_axis, v_axis, half_width_mm=40.0, pixel_mm=1.0)

    np.testing.assert_array_equal(film.u_axis, u_axis)
    np.testing.assert_array_equal(film.v_axis, v_axis)


# --- Centroid ---------------------------------------------------------------------


def test_centroid_weights_by_the_excess_over_the_level() -> None:
    film = FilmPlane(
        "small", np.eye(3)[0], np.eye(3)[1], half_width_mm=2.0, pixel_mm=1.0
    )
    dose = np.zeros((5, 5))
    dose[2, 2] = 10.0
    dose[2, 3] = 8.0
    dose[3, 2] = 7.5

    centroid = isodose_centroid_mm(film, dose, 0.7)

    # Excess over 7.0: 3.0 at (0, 0), 1.0 at (1, 0), 0.5 at (0, 1); a plain
    # pixel count would give (1/3, 1/3).
    np.testing.assert_allclose(centroid, [1.0 / 4.5, 0.5 / 4.5], rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("films", ["films", "display_films"])
@pytest.mark.parametrize("centre_mm", [(0.37, -0.61), (-3.2, 5.45), (0.0, 0.0)])
def test_centroid_recovers_a_sub_pixel_position(
    model: DoseModel, films: str, centre_mm: tuple[float, float]
) -> None:
    film = getattr(model, films)[0]

    centroid = isodose_centroid_mm(film, disc_film(film, centre_mm), 0.7)

    np.testing.assert_allclose(centroid, centre_mm, rtol=0.0, atol=0.01)


def test_centroid_refuses_a_region_at_the_film_edge(model: DoseModel) -> None:
    film = model.films[0]

    with pytest.raises(ValueError, match="touches the edge"):
        isodose_centroid_mm(film, disc_film(film, (31.0, 0.0)), 0.7)
    with pytest.raises(ValueError, match="holds no dose"):
        isodose_centroid_mm(film, np.zeros((81, 81)), 0.7)
    with pytest.raises(ValueError, match="expected a dose of shape"):
        isodose_centroid_mm(film, np.ones((80, 81)), 0.7)


# --- Blur -------------------------------------------------------------------------


def test_penumbra_of_a_cone_is_read_between_the_two_levels(model: DoseModel) -> None:
    film = model.films[0]
    centres = film.pixel_centres_mm
    distance = np.hypot(centres[np.newaxis, :], centres[:, np.newaxis])
    cone = np.maximum(0.0, 1.0 - distance / 10.0)

    width = penumbra_width_mm(film, cone, np.zeros(2), (0.8, 0.2), PROFILE_STEP_PX)

    # Along the axes the cone is linear: 0.8 at 2 mm and 0.2 at 8 mm, both on
    # pixel centres, where the spline through the pixels has their values.
    assert width == pytest.approx(6.0, abs=1e-9)


@pytest.mark.parametrize("films", ["films", "display_films"])
@pytest.mark.parametrize("distance_mm", [800.0, 600.0])
def test_penumbra_of_one_beam_along_the_film_normal(
    model: DoseModel, dose_config: DoseConfig, films: str, distance_mm: float
) -> None:
    # The axial film spans x and z, so its normal is the y axis. The width is
    # read between the levels by which the configuration states the penumbra
    # of one beam, 80 % and 20 %, and not between those of the blur metric.
    film = getattr(model, films)[0]
    levels = dose_config.beam.penumbra.levels
    T_target_source = pose_toward((0.0, distance_mm, 0.0))
    dose = film_dose(model.beam, T_target_source, np.array([1.0]), film)

    width = penumbra_width_mm(film, dose, np.zeros(2), levels, PROFILE_STEP_PX)

    # 2.9 mm at 800 mm by configuration, scaled by the divergence at the
    # film. Measured deviation: -0.07 % and +0.16 % on 1 mm pixels, -0.19 %
    # and -0.10 % on 0.25 mm pixels. (Read once per pixel on straight lines
    # the 1 mm films gave +4.1 % and +5.2 %.)
    sigma = model.beam.penumbra_sigma_mm * distance_mm / 800.0
    tolerance = 0.005
    assert levels == (0.8, 0.2)
    assert EDGE_WIDTH_SIGMAS * model.beam.penumbra_sigma_mm == pytest.approx(2.9)
    assert width == pytest.approx(EDGE_WIDTH_SIGMAS * sigma, rel=tolerance)
    assert width != pytest.approx(2.9 * 700.0 / 800.0, rel=tolerance)


@pytest.mark.parametrize(
    "centre_mm",
    [(0.0, 0.0), (0.5, 0.5), (0.5, 0.0), (0.37, -0.61), (0.25, 0.75), (-3.2, 5.45)],
)
def test_penumbra_does_not_depend_on_where_the_dose_sits_inside_a_pixel(
    model: DoseModel, centre_mm: tuple[float, float]
) -> None:
    # An edge narrower than two of the 1 mm pixels, read from its true centre
    # at several positions inside a pixel. Measured over these and thirty
    # random positions: 0.0002 to 0.0014 mm above the analytic width. Read
    # once per pixel on straight lines, as it was before, the same film gave
    # 0.059 mm too much on a pixel centre and up to 0.115 mm between pixels.
    film = model.films[0]
    dose = disc_film(film, centre_mm)

    width = penumbra_width_mm(
        film, dose, np.array(centre_mm), model.metric.penumbra_levels, PROFILE_STEP_PX
    )

    assert film.pixel_mm == 1.0
    assert model.metric.penumbra_levels == (0.8, 0.5)
    assert width == pytest.approx(DISC_WIDTH_MM, rel=0.0, abs=0.003)


@pytest.mark.parametrize("step_px", [0.5, 0.2, 0.1, 0.05])
def test_penumbra_is_read_in_mm_whatever_the_step_of_its_profiles(
    model: DoseModel, step_px: float
) -> None:
    # The step is counted in pixels and the width returned in mm: halving the
    # step must not halve the width. Between two samples a level is located
    # on a straight line; measured error for these steps: 0.0003 to 0.0026 mm.
    film = model.films[0]
    centre_mm = np.array([0.37, -0.61])
    dose = disc_film(film, centre_mm)

    width = penumbra_width_mm(film, dose, centre_mm, (0.8, 0.5), step_px)

    assert width == pytest.approx(DISC_WIDTH_MM, rel=0.0, abs=0.005)


def test_penumbra_refuses_a_level_that_is_not_crossed(model: DoseModel) -> None:
    film = model.films[0]
    flat = np.ones((81, 81))

    with pytest.raises(ValueError, match="lower level is not crossed"):
        penumbra_width_mm(film, flat, np.zeros(2), (0.8, 0.2), PROFILE_STEP_PX)
    with pytest.raises(ValueError, match="off the film"):
        penumbra_width_mm(
            film, flat, np.array([41.0, 0.0]), (0.8, 0.2), PROFILE_STEP_PX
        )


# --- End-to-end metric ------------------------------------------------------------


def test_identical_films_give_exactly_zero_offset(
    model: DoseModel, planned: list[FloatArray]
) -> None:
    result = measure_e2e(model.films, planned, planned, model.metric)

    widths = [
        penumbra_width_mm(
            film,
            dose,
            isodose_centroid_mm(film, dose, 0.7),
            model.metric.penumbra_levels,
            model.metric.profile_step_px,
        )
        for film, dose in zip(model.films, planned, strict=True)
    ]
    np.testing.assert_array_equal(result.offset_mm, np.zeros(3))
    assert result.total_mm == 0.0
    assert result.penumbra_mm == pytest.approx(np.mean(widths), rel=1e-12)
    assert not result.offset_mm.flags.writeable


def test_total_is_the_length_of_the_offset() -> None:
    # Components of a published table: 0.08, -0.07, -0.16 give 0.19.
    result = E2EResult(np.array([0.08, -0.07, -0.16]), 3.0)

    assert result.total_mm == pytest.approx(math.sqrt(0.08**2 + 0.07**2 + 0.16**2))
    assert round(result.total_mm, 2) == 0.19


@pytest.mark.parametrize("shift_mm", SHIFTS_MM)
def test_rigid_shift_of_the_beams_is_recovered(
    model: DoseModel, poses: FloatArray, planned: list[FloatArray], shift_mm: Any
) -> None:
    weights = np.ones(len(poses))
    moved = shifted(poses, shift_mm)
    delivered = [film_dose(model.beam, moved, weights, film) for film in model.films]

    result = measure_e2e(model.films, planned, delivered, model.metric)

    # The phantom does not move with the beams, so the attenuation changes
    # and the dose moves about 1 % farther than the beams. Measured worst
    # component error over these shifts: 0.0164 mm.
    np.testing.assert_allclose(result.offset_mm, shift_mm, rtol=0.0, atol=0.025)


@pytest.mark.parametrize("shift_mm", SHIFTS_MM)
def test_rigid_shift_without_attenuation_is_recovered_more_closely(
    model: DoseModel, poses: FloatArray, shift_mm: Any
) -> None:
    beam = replace(model.beam, attenuation_per_mm=0.0)
    weights = np.ones(len(poses))
    plan = [film_dose(beam, poses, weights, film) for film in model.films]
    moved = shifted(poses, shift_mm)
    delivered = [film_dose(beam, moved, weights, film) for film in model.films]

    result = measure_e2e(model.films, plan, delivered, model.metric)

    # What is left is the sampling on 1 mm pixels. Measured worst: 0.0031 mm.
    np.testing.assert_allclose(result.offset_mm, shift_mm, rtol=0.0, atol=0.005)


def test_attenuation_is_what_makes_the_shift_inexact(
    model: DoseModel, poses: FloatArray
) -> None:
    # On the display films (0.25 mm pixels) the sampling error is small
    # enough to separate the two cases by a factor of ten: measured error
    # along z for a 2 mm shift along z, 0.0163 mm with attenuation and
    # below 0.0001 mm without.
    weights = np.ones(len(poses))
    shift_mm = np.array([0.0, 0.0, 2.0])
    errors = []
    for beam in (model.beam, replace(model.beam, attenuation_per_mm=0.0)):
        doses = [
            [
                film_dose(beam, T_target_source, weights, film)
                for film in model.display_films
            ]
            for T_target_source in (poses, shifted(poses, shift_mm))
        ]
        result = measure_e2e(model.display_films, doses[0], doses[1], model.metric)
        errors.append(result.offset_mm - shift_mm)

    assert 0.012 < errors[0][2] < 0.020
    assert np.abs(errors[1]).max() < 0.002


def test_offsets_combine_across_the_films(model: DoseModel) -> None:
    axial, sagittal = model.films
    plan = [disc_film(axial, (0.0, 0.0)), disc_film(sagittal, (0.0, 0.0))]
    # Axial sees (x, z) = (0.8, -0.3); sagittal sees (y, z) = (1.4, -0.5).
    delivered = [disc_film(axial, (0.8, -0.3)), disc_film(sagittal, (1.4, -0.5))]

    result = measure_e2e(model.films, plan, delivered, model.metric)

    # x from the axial film, y from the sagittal film, z the mean of both.
    np.testing.assert_allclose(result.offset_mm, [0.8, 1.4, -0.4], rtol=0.0, atol=0.01)


def test_offset_is_measured_from_the_planned_centroid(model: DoseModel) -> None:
    axial, sagittal = model.films
    # A plan centred at (x, y, z) = (1, -1, 2), delivered 0.5 mm toward +x.
    plan = [disc_film(axial, (1.0, 2.0)), disc_film(sagittal, (-1.0, 2.0))]
    delivered = [disc_film(axial, (1.5, 2.0)), disc_film(sagittal, (-1.0, 2.0))]

    result = measure_e2e(model.films, plan, delivered, model.metric)

    np.testing.assert_allclose(result.offset_mm, [0.5, 0.0, 0.0], rtol=0.0, atol=0.01)


def test_films_that_miss_an_axis_are_refused(model: DoseModel) -> None:
    axial = model.films[0]
    dose = disc_film(axial, (0.0, 0.0))

    with pytest.raises(ValueError, match="three dimensions"):
        measure_e2e([axial, axial], [dose, dose], [dose, dose], model.metric)
    with pytest.raises(ValueError, match=r"shorter|longer"):
        measure_e2e(model.films, [dose], [dose, dose], model.metric)


def test_metric_levels_are_checked() -> None:
    with pytest.raises(ValueError, match="isodose_level"):
        E2EMetric(1.0, (0.8, 0.2), PROFILE_STEP_PX)
    with pytest.raises(ValueError, match="penumbra_levels"):
        E2EMetric(0.7, (0.2, 0.8), PROFILE_STEP_PX)


@pytest.mark.parametrize("step_px", [0.0, -0.1, 1.5, float("nan")])
def test_metric_profile_step_must_be_a_fraction_of_a_pixel(step_px: float) -> None:
    assert E2EMetric(0.7, (0.8, 0.5), 1.0).profile_step_px == 1.0
    with pytest.raises(ValueError, match="profile_step_px"):
        E2EMetric(0.7, (0.8, 0.5), step_px)


# --- Volume -----------------------------------------------------------------------


def test_ball_points_are_the_voxel_centres_inside_the_radius() -> None:
    points = ball_points(TargetBall(radius_mm=2.0, voxel_mm=1.0))

    # Whole-number points within 2 of the origin: 1 + 6 + 12 + 8 + 6 = 33.
    expected = {
        (float(x), float(y), float(z))
        for x in range(-2, 3)
        for y in range(-2, 3)
        for z in range(-2, 3)
        if x * x + y * y + z * z <= 4
    }
    assert len(points) == len(expected) == 33
    assert {tuple(point) for point in points.tolist()} == expected
    assert len(ball_points(TargetBall(radius_mm=2.0, voxel_mm=0.5))) == 257


def test_coverage_of_a_uniform_dose_is_all_or_nothing() -> None:
    # A source so far away, with a field so wide, that the dose is 1 in the
    # whole ball to within 4e-5.
    beam = BeamModel(1.0e6, WIDE_FIELD_MM * 1.0e3, 2.0, 0.0, 100.0)
    T_target_source = pose_toward((0.0, 0.0, 1.0e6))
    ball = TargetBall(radius_mm=15.0, voxel_mm=1.0)
    weights = np.array([1.0])

    assert target_coverage(beam, T_target_source, weights, ball, 0.999) == 1.0
    assert target_coverage(beam, T_target_source, weights, ball, 1.001) == 0.0


def test_coverage_is_the_fraction_of_voxels_at_or_above_the_threshold() -> None:
    # A far, narrow beam along z: the profile is at least one half within
    # 6 mm of the z axis, so half the weight is reached in that cylinder.
    beam = BeamModel(1.0e6, 6.0, 0.5, 0.0, 100.0)
    T_target_source = pose_toward((0.0, 0.0, 1.0e6))
    ball = TargetBall(radius_mm=10.0, voxel_mm=1.0)

    coverage = target_coverage(beam, T_target_source, np.array([1.0]), ball, 0.4999)

    voxels = [
        (x, y, z)
        for x in range(-10, 11)
        for y in range(-10, 11)
        for z in range(-10, 11)
        if x * x + y * y + z * z <= 100
    ]
    covered = [voxel for voxel in voxels if voxel[0] ** 2 + voxel[1] ** 2 <= 36]
    assert 0.0 < len(covered) < len(voxels)
    assert coverage == pytest.approx(len(covered) / len(voxels), abs=1e-12)


def test_planned_isodose_encloses_the_target_ball(
    model: DoseModel, poses: FloatArray
) -> None:
    weights = np.ones(len(poses))
    dose = dose_at_points(model.beam, poses, weights, ball_points(model.ball))
    threshold = model.metric.isodose_level * dose.max()

    assert target_coverage(model.beam, poses, weights, model.ball, threshold) == 1.0
    assert target_coverage(model.beam, poses, weights, model.ball, dose.max()) < 0.01
    # Moving the beams by 2 mm uncovers part of the ball.
    moved = shifted(poses, (2.0, 0.0, 0.0))
    assert (
        0.9 < target_coverage(model.beam, moved, weights, model.ball, threshold) < 1.0
    )


# --- Configuration ----------------------------------------------------------------


def test_dose_configuration_round_trips(
    config_dir: Path, dose_config: DoseConfig, model: DoseModel
) -> None:
    document = yaml.safe_load((config_dir / "dose.yaml").read_text(encoding="utf-8"))

    assert dose_config.model_dump(mode="json") == document
    assert DoseConfig.model_validate(dose_config.model_dump()) == dose_config
    assert document["beam"]["field_diameter_mm"] == 30.0
    assert document["beam"]["attenuation_per_mm"] == 0.0047
    assert document["metric"] == {
        "isodose_level": 0.7,
        "penumbra_levels": [0.8, 0.5],
        "profile_step_px": PROFILE_STEP_PX,
    }
    assert document["beam"]["penumbra"] == {"width_mm": 2.9, "levels": [0.8, 0.2]}
    assert document["films"]["planes"] == [
        {"name": "axial", "axes": ["x", "z"]},
        {"name": "sagittal", "axes": ["y", "z"]},
    ]
    assert model.beam.reference_distance_mm == 800.0
    assert model.beam.phantom_radius_mm == 100.0
    assert model.beam.field_radius_mm == 15.0
    assert model.beam.attenuation_per_mm == 0.0047
    assert model.beam.penumbra_sigma_mm == pytest.approx(
        2.9 / EDGE_WIDTH_SIGMAS, rel=1e-12
    )
    assert model.metric.isodose_level == 0.7
    assert model.metric.penumbra_levels == (0.8, 0.5)
    assert model.metric.profile_step_px == PROFILE_STEP_PX
    assert (model.ball.radius_mm, model.ball.voxel_mm) == (15.0, 1.0)
    assert [film.pixel_mm for film in model.films] == [1.0, 1.0]
    assert [film.pixel_mm for film in model.display_films] == [0.25, 0.25]
    assert [film.half_width_mm for film in model.films] == [40.0, 40.0]


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("beam", "field_diameter_mm"), 0.0, "greater than 0"),
        (("beam", "penumbra", "width_mm"), -2.9, "greater than 0"),
        (("beam", "penumbra", "levels"), [0.2, 0.8], "upper"),
        (("beam", "attenuation_per_mm"), -0.0047, "greater than or equal to 0"),
        (("metric", "isodose_level"), 1.0, "less than 1"),
        (("metric", "isodose_level"), 0.0, "greater than 0"),
        (("metric", "penumbra_levels"), [0.8, 0.8], "upper"),
        (("metric", "penumbra_levels"), [1.2, 0.2], "less than 1"),
        (("metric", "profile_step_px"), 0.0, "greater than 0"),
        (("metric", "profile_step_px"), 1.5, "less than or equal to 1"),
        (("target", "radius_mm"), 0.0, "greater than 0"),
        (("target", "voxel_mm"), -1.0, "greater than 0"),
        (("films", "half_width_mm"), 40.3, "whole number of pixels"),
        (("films", "display_pixel_mm"), 0.3, "whole number of pixels"),
        (("films", "analysis_pixel_mm"), 0.0, "greater than 0"),
        (("films", "planes", 0, "axes"), ["x", "x"], "two different axes"),
        (("films", "planes", 0, "axes"), ["x", "w"], "'x', 'y' or 'z'"),
        (("films", "planes", 1, "axes"), ["z", "x"], "span the x, y and z axes"),
        (("films", "planes", 1, "name"), "axial", "names must differ"),
        (("films", "planes"), [{"name": "axial", "axes": ["x", "z"]}], "at least 2"),
        (("beam", "phantom_radius_mm"), 100.0, "Extra inputs"),
    ],
)
def test_dose_configuration_rejects_bad_values(
    config_dir: Path, tmp_path: Path, path: tuple[Any, ...], value: Any, message: str
) -> None:
    document = yaml.safe_load((config_dir / "dose.yaml").read_text(encoding="utf-8"))
    holder = document
    for key in path[:-1]:
        holder = holder[key]
    holder[path[-1]] = value
    written = tmp_path / "dose.yaml"
    written.write_text(yaml.safe_dump(document), encoding="utf-8")

    with pytest.raises(ValidationError, match=message):
        load_dose_config(written)


def test_dose_configuration_counts_whole_pixels_to_round_off(
    dose_config: DoseConfig,
) -> None:
    # 42 mm is 60 pixels of 0.7 mm, though 42 / 0.7 is not a whole float.
    films = dose_config.films.model_dump() | {
        "half_width_mm": 42.0,
        "analysis_pixel_mm": 0.7,
        "display_pixel_mm": 0.35,
    }
    config = DoseConfig.model_validate(dose_config.model_dump() | {"films": films})

    model = dose_model(config, 800.0, 100.0)

    assert [film.pixel_centres_mm.size for film in model.films] == [121, 121]
    assert [film.pixel_centres_mm.size for film in model.display_films] == [241, 241]


def test_films_and_ball_must_fit_in_the_phantom(dose_config: DoseConfig) -> None:
    # The film corners lie 40 * sqrt(2) = 56.6 mm from the centre.
    assert dose_model(dose_config, 800.0, 57.0).beam.phantom_radius_mm == 57.0
    with pytest.raises(ValueError, match="does not fit in a phantom"):
        dose_model(dose_config, 800.0, 56.0)
    big_ball = dose_config.model_copy(
        update={"target": dose_config.target.model_copy(update={"radius_mm": 90.0})}
    )
    with pytest.raises(ValueError, match="target ball"):
        dose_model(big_ball, 800.0, 80.0)
