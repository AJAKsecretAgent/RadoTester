"""Pinhole projection, triangulation and rigid registration against references.

Lengths in mm, angles in rad, detector coordinates in px. Every comparison
states its absolute tolerance and switches the relative one off.
"""

from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.spatial.transform import Rotation

from radotester.imaging.model import ImagingModel, PinholeCamera
from radotester.imaging.projection import (
    on_detector,
    pixel_rays,
    project_points,
    source_directions,
)
from radotester.imaging.registration import (
    fit_rigid_transform,
    fit_rigid_transforms,
    points_are_collinear,
)
from radotester.imaging.triangulation import triangulate
from radotester.transforms import (
    FloatArray,
    make_transform,
    rotation_from_vector,
    rotation_x,
    transform_points,
)

# Round-off allowed between two float64 routes to the same quantity. Points a
# few metres from a source carry about 1e-12 mm, which the focal length of
# 8250 px over a depth of about 2100 mm turns into a few 1e-12 px; unit
# vectors and rotation entries carry about 1e-15.
ROUND_OFF_MM = 1e-9
ROUND_OFF_PX = 1e-9
ROUND_OFF = 1e-12

# Shipped geometry, restated by hand: each source is 1500 mm to the side of
# and 1500 mm above the target, and the detector is 3300 mm from the source.
SOURCE_TO_TARGET_MM = 1500.0 * np.sqrt(2.0)
SOURCE_TO_DETECTOR_MM = 3300.0
PIXEL_PITCH_MM = 0.4
PRINCIPAL_POINT_PX = (511.5, 511.5)

# Room-frame unit vectors of the shipped cameras, derived by hand from their
# poses: the central ray points from the source at the origin, and detector
# columns run across it in the lateral plane.
CENTRAL_RAY = (
    np.array([-1.0, 0.0, -1.0]) / np.sqrt(2.0),
    np.array([1.0, 0.0, -1.0]) / np.sqrt(2.0),
)
COLUMN_AXIS = (
    np.array([-1.0, 0.0, 1.0]) / np.sqrt(2.0),
    np.array([-1.0, 0.0, -1.0]) / np.sqrt(2.0),
)

BOTH_CAMERAS = pytest.mark.parametrize("index", [0, 1])


def vectors(limit: float) -> st.SearchStrategy[FloatArray]:
    """Return a strategy of 3-vectors with every component within ``limit``."""
    return st.lists(st.floats(-limit, limit), min_size=3, max_size=3).map(np.array)


points_near_target_mm = vectors(200.0)
pixels_on_detector_px = st.lists(st.floats(0.0, 1023.0), min_size=2, max_size=2).map(
    np.array
)
small_rotations_rad = vectors(0.5)
shifts_mm = vectors(100.0)


def bench_camera() -> PinholeCamera:
    """Return a camera at the room origin looking along room +z.

    Its focal length is 1000 mm / 0.5 mm = 2000 px and its principal point
    differs in u and v, so that hand calculations stay short and a swap of the
    two detector axes shows.
    """
    return PinholeCamera(np.eye(4), 1000.0, 0.5, np.array([100.0, 200.0]), (400, 300))


def overhead_camera() -> PinholeCamera:
    """Return a third camera 2000 mm above the target, looking straight down."""
    pose = make_transform(rotation_x(np.pi), np.array([0.0, 0.0, 2000.0]))
    return PinholeCamera(pose, 3000.0, 0.4, np.array([511.5, 511.5]), (1024, 1024))


def ray_through(camera: PinholeCamera, pixel_px: FloatArray) -> FloatArray:
    """Return a room-frame vector, not normalised, along the ray through a pixel."""
    on_detector_mm = (pixel_px - camera.principal_point_px) * camera.pixel_pitch_mm
    ray_camera_mm = np.array([*on_detector_mm, camera.source_to_detector_mm])
    ray_room_mm: FloatArray = camera.T_room_camera[:3, :3] @ ray_camera_mm
    return ray_room_mm


def two_ray_midpoint(
    first_mm: FloatArray,
    first_ray: FloatArray,
    second_mm: FloatArray,
    second_ray: FloatArray,
) -> FloatArray:
    """Return the midpoint of the shortest segment joining two skew lines, in mm.

    Each line is given by a point and a direction of any length. The textbook
    closed form: the segment is perpendicular to both lines.
    """
    between_mm = first_mm - second_mm
    a, b, c = first_ray @ first_ray, first_ray @ second_ray, second_ray @ second_ray
    d, e = first_ray @ between_mm, second_ray @ between_mm
    along_first = (b * e - c * d) / (a * c - b * b)
    along_second = (a * e - b * d) / (a * c - b * b)
    midpoint_mm: FloatArray = 0.5 * (
        first_mm + along_first * first_ray + second_mm + along_second * second_ray
    )
    return midpoint_mm


def summed_squared_distance(
    cameras: tuple[PinholeCamera, ...], pixels_px: FloatArray, point_mm: FloatArray
) -> float:
    """Return the summed squared distance in mm^2 from a point to one ray per camera."""
    total = 0.0
    for camera, pixel_px in zip(cameras, pixels_px, strict=True):
        ray = ray_through(camera, pixel_px)
        offset_mm = point_mm - camera.T_room_camera[:3, 3]
        total += float(np.sum(np.cross(ray / np.linalg.norm(ray), offset_mm) ** 2))
    return total


# --- Projection -------------------------------------------------------------------


@BOTH_CAMERAS
def test_room_origin_projects_to_the_principal_point(
    imaging: ImagingModel, index: int
) -> None:
    pixel_px = project_points(imaging.cameras[index], np.zeros(3))

    np.testing.assert_allclose(
        pixel_px, PRINCIPAL_POINT_PX, rtol=0.0, atol=ROUND_OFF_PX
    )


@BOTH_CAMERAS
def test_a_point_along_room_y_moves_along_detector_rows_only(
    imaging: ImagingModel, index: int
) -> None:
    pixel_px = project_points(imaging.cameras[index], np.array([0.0, 10.0, 0.0]))

    # The point stays at the depth of the target, so it is magnified by the
    # ratio of the two distances from the source: about 38.89 px for 10 mm.
    shift_px = 10.0 * SOURCE_TO_DETECTOR_MM / SOURCE_TO_TARGET_MM / PIXEL_PITCH_MM
    assert pixel_px[0] == pytest.approx(PRINCIPAL_POINT_PX[0], abs=ROUND_OFF_PX)
    assert pixel_px[1] == pytest.approx(
        PRINCIPAL_POINT_PX[1] + shift_px, abs=ROUND_OFF_PX
    )


@BOTH_CAMERAS
def test_a_point_along_the_column_axis_moves_along_detector_columns_only(
    imaging: ImagingModel, index: int
) -> None:
    pixel_px = project_points(imaging.cameras[index], 10.0 * COLUMN_AXIS[index])

    shift_px = 10.0 * SOURCE_TO_DETECTOR_MM / SOURCE_TO_TARGET_MM / PIXEL_PITCH_MM
    assert pixel_px[0] == pytest.approx(
        PRINCIPAL_POINT_PX[0] + shift_px, abs=ROUND_OFF_PX
    )
    assert pixel_px[1] == pytest.approx(PRINCIPAL_POINT_PX[1], abs=ROUND_OFF_PX)


@BOTH_CAMERAS
@pytest.mark.parametrize("along_mm", [-500.0, 300.0])
def test_a_point_on_the_central_ray_stays_at_the_principal_point(
    imaging: ImagingModel, index: int, along_mm: float
) -> None:
    pixel_px = project_points(imaging.cameras[index], along_mm * CENTRAL_RAY[index])

    np.testing.assert_allclose(
        pixel_px, PRINCIPAL_POINT_PX, rtol=0.0, atol=ROUND_OFF_PX
    )


@BOTH_CAMERAS
def test_a_point_nearer_the_source_is_magnified_more(
    imaging: ImagingModel, index: int
) -> None:
    # 10 mm off the central ray along room +y, 500 mm nearer the source than
    # the target: magnified by 3300 over the remaining depth.
    point_mm = np.array([0.0, 10.0, 0.0]) - 500.0 * CENTRAL_RAY[index]

    pixel_px = project_points(imaging.cameras[index], point_mm)

    shift_px = (
        10.0 * SOURCE_TO_DETECTOR_MM / (SOURCE_TO_TARGET_MM - 500.0) / PIXEL_PITCH_MM
    )
    assert pixel_px[0] == pytest.approx(PRINCIPAL_POINT_PX[0], abs=ROUND_OFF_PX)
    assert pixel_px[1] == pytest.approx(
        PRINCIPAL_POINT_PX[1] + shift_px, abs=ROUND_OFF_PX
    )


def test_projection_uses_focal_length_pitch_and_principal_point() -> None:
    # 2000 px focal length: x / z = 10 / 500 gives +40 px in u from 100, and
    # y / z = -20 / 500 gives -80 px in v from 200.
    pixel_px = project_points(bench_camera(), np.array([10.0, -20.0, 500.0]))

    np.testing.assert_allclose(pixel_px, [140.0, 120.0], rtol=0.0, atol=ROUND_OFF_PX)


def test_projection_keeps_leading_shapes(imaging: ImagingModel) -> None:
    grid_mm = np.linspace(-90.0, 90.0, 30).reshape(2, 5, 3)

    pixels_px = project_points(imaging.cameras[0], grid_mm)

    assert pixels_px.shape == (2, 5, 2)
    for row in range(2):
        for column in range(5):
            np.testing.assert_allclose(
                pixels_px[row, column],
                project_points(imaging.cameras[0], grid_mm[row, column]),
                rtol=0.0,
                atol=ROUND_OFF_PX,
            )


@BOTH_CAMERAS
@pytest.mark.parametrize("behind_mm", [0.0, 10.0])
def test_a_point_not_in_front_of_the_source_cannot_be_projected(
    imaging: ImagingModel, index: int, behind_mm: float
) -> None:
    source_mm = imaging.cameras[index].T_room_camera[:3, 3]
    points_mm = np.array([np.zeros(3), source_mm - behind_mm * CENTRAL_RAY[index]])

    with pytest.raises(ValueError, match="in front of the X-ray source"):
        project_points(imaging.cameras[index], points_mm)


# --- Detector area ----------------------------------------------------------------


def test_the_detector_reaches_half_a_pixel_beyond_its_outer_pixel_centres() -> None:
    # The bench detector has 400 columns and 300 rows, so its pixel centres
    # run from 0 to 399 in u and from 0 to 299 in v.
    camera = bench_camera()
    corners_px = np.array([[-0.5, -0.5], [399.5, -0.5], [-0.5, 299.5], [399.5, 299.5]])
    outward = np.array([[-1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]])

    assert np.all(on_detector(camera, corners_px))
    for axis in (0, 1):
        beyond_px = corners_px.copy()
        beyond_px[:, axis] = np.nextafter(
            corners_px[:, axis], corners_px[:, axis] + outward[:, axis]
        )
        assert not np.any(on_detector(camera, beyond_px))


@pytest.mark.parametrize(
    ("pixel_px", "seen"),
    [
        ((199.5, 149.5), True),
        ((0.0, 0.0), True),
        ((399.0, 299.0), True),
        # Within the 400 columns but past the 300 rows, and the reverse.
        ((350.0, 350.0), False),
        ((250.0, 350.0), False),
        ((450.0, 250.0), False),
        ((-1.0, 150.0), False),
        ((200.0, -1.0), False),
    ],
)
def test_columns_bound_u_and_rows_bound_v(
    pixel_px: tuple[float, float], seen: bool
) -> None:
    assert bool(on_detector(bench_camera(), np.array(pixel_px))) is seen


def test_on_detector_keeps_leading_shapes_and_judges_each_pixel_alone() -> None:
    pixels_px = np.array(
        [
            [[10.0, 10.0], [500.0, 10.0], [10.0, 500.0]],
            [[399.5, 299.5], [-0.6, 10.0], [10.0, -0.6]],
        ]
    )

    seen = on_detector(bench_camera(), pixels_px)

    assert seen.shape == (2, 3)
    assert seen.dtype == np.bool_
    assert seen.tolist() == [[True, False, False], [True, False, False]]


# --- Pixel rays -------------------------------------------------------------------


@BOTH_CAMERAS
def test_the_ray_through_the_principal_point_is_the_central_ray(
    imaging: ImagingModel, index: int
) -> None:
    ray = pixel_rays(imaging.cameras[index], np.array(PRINCIPAL_POINT_PX))

    np.testing.assert_allclose(ray, CENTRAL_RAY[index], rtol=0.0, atol=ROUND_OFF)


@BOTH_CAMERAS
def test_a_ray_one_column_over_leans_toward_the_column_axis(
    imaging: ImagingModel, index: int
) -> None:
    # 825 columns of 0.4 mm are 330 mm on a detector 3300 mm away.
    pixel_px = np.array([PRINCIPAL_POINT_PX[0] + 825.0, PRINCIPAL_POINT_PX[1]])

    ray = pixel_rays(imaging.cameras[index], pixel_px)

    expected = (CENTRAL_RAY[index] + 0.1 * COLUMN_AXIS[index]) / np.sqrt(1.01)
    np.testing.assert_allclose(ray, expected, rtol=0.0, atol=ROUND_OFF)


def test_rays_use_pitch_focal_length_and_principal_point() -> None:
    # The pixel at which the bench camera sees (10, -20, 500) mm.
    ray = pixel_rays(bench_camera(), np.array([140.0, 120.0]))

    expected = np.array([10.0, -20.0, 500.0]) / np.sqrt(100.0 + 400.0 + 250000.0)
    np.testing.assert_allclose(ray, expected, rtol=0.0, atol=ROUND_OFF)


def test_rays_keep_leading_shapes_and_have_unit_length(imaging: ImagingModel) -> None:
    pixels_px = np.linspace(0.0, 1023.0, 24).reshape(3, 4, 2)

    rays = pixel_rays(imaging.cameras[1], pixels_px)

    assert rays.shape == (3, 4, 3)
    np.testing.assert_allclose(
        np.linalg.norm(rays, axis=-1), np.ones((3, 4)), rtol=0.0, atol=ROUND_OFF
    )
    np.testing.assert_allclose(
        rays[2, 1],
        pixel_rays(imaging.cameras[1], pixels_px[2, 1]),
        rtol=0.0,
        atol=ROUND_OFF,
    )


@given(point_mm=points_near_target_mm, index=st.sampled_from([0, 1]))
def test_the_ray_through_the_image_of_a_point_passes_through_the_point(
    imaging: ImagingModel, point_mm: FloatArray, index: int
) -> None:
    camera = imaging.cameras[index]
    to_point_mm = point_mm - camera.T_room_camera[:3, 3]

    ray = pixel_rays(camera, project_points(camera, point_mm))

    np.testing.assert_allclose(
        ray, to_point_mm / np.linalg.norm(to_point_mm), rtol=0.0, atol=ROUND_OFF
    )


@given(
    pixel_px=pixels_on_detector_px,
    depth_mm=st.floats(500.0, 3000.0),
    index=st.sampled_from([0, 1]),
)
def test_a_point_on_the_ray_through_a_pixel_is_seen_at_that_pixel(
    imaging: ImagingModel, pixel_px: FloatArray, depth_mm: float, index: int
) -> None:
    camera = imaging.cameras[index]
    point_mm = camera.T_room_camera[:3, 3] + depth_mm * pixel_rays(camera, pixel_px)

    np.testing.assert_allclose(
        project_points(camera, point_mm), pixel_px, rtol=0.0, atol=ROUND_OFF_PX
    )


# --- Directions to the sources ----------------------------------------------------


def test_sources_are_seen_from_the_target_at_45_degrees_either_side(
    imaging: ImagingModel,
) -> None:
    directions = source_directions(imaging.cameras, np.zeros(3))

    expected = np.array([[1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]]) / np.sqrt(2.0)
    assert directions.shape == (2, 3)
    np.testing.assert_allclose(directions, expected, rtol=0.0, atol=ROUND_OFF)


def test_source_directions_start_from_the_given_point(imaging: ImagingModel) -> None:
    # From 1500 mm along room +x the first source is straight overhead, and
    # the second is 3000 mm back and 1500 mm up.
    directions = source_directions(imaging.cameras, np.array([1500.0, 0.0, 0.0]))

    expected = np.array(
        [[0.0, 0.0, 1.0], [-2.0 / np.sqrt(5.0), 0.0, 1.0 / np.sqrt(5.0)]]
    )
    np.testing.assert_allclose(directions, expected, rtol=0.0, atol=ROUND_OFF)


def test_source_directions_follow_the_order_and_number_of_cameras(
    imaging: ImagingModel,
) -> None:
    cameras = (overhead_camera(), *imaging.cameras[::-1])

    directions = source_directions(cameras, np.zeros(3))

    expected = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [1.0, 0.0, 1.0]])
    expected[1:] /= np.sqrt(2.0)
    np.testing.assert_allclose(directions, expected, rtol=0.0, atol=ROUND_OFF)


@BOTH_CAMERAS
def test_a_point_at_a_source_has_no_direction_to_it(
    imaging: ImagingModel, index: int
) -> None:
    source_mm = imaging.cameras[index].T_room_camera[:3, 3]

    with pytest.raises(ValueError, match="X-ray source coincides with the point"):
        source_directions(imaging.cameras, source_mm)


# --- Triangulation ----------------------------------------------------------------


@given(first_px=pixels_on_detector_px, second_px=pixels_on_detector_px)
def test_two_camera_triangulation_is_the_midpoint_between_the_rays(
    imaging: ImagingModel, first_px: FloatArray, second_px: FloatArray
) -> None:
    first, second = imaging.cameras

    point_mm = triangulate(imaging.cameras, np.array([[first_px], [second_px]]))

    midpoint_mm = two_ray_midpoint(
        first.T_room_camera[:3, 3],
        ray_through(first, first_px),
        second.T_room_camera[:3, 3],
        ray_through(second, second_px),
    )
    assert point_mm.shape == (1, 3)
    np.testing.assert_allclose(point_mm[0], midpoint_mm, rtol=0.0, atol=ROUND_OFF_MM)


def test_triangulation_of_skew_rays_lies_off_both_rays(imaging: ImagingModel) -> None:
    # Hand-derived: both cameras see the origin, then the first camera's image
    # is moved one row up. Its ray now passes the origin at a distance of one
    # pixel demagnified to the target; the second ray still passes through it,
    # so the estimate sits halfway, along room +y.
    pixels_px = np.array([[[511.5, 512.5]], [[511.5, 511.5]]])

    point_mm = triangulate(imaging.cameras, pixels_px)[0]

    row_at_target_mm = PIXEL_PITCH_MM * SOURCE_TO_TARGET_MM / SOURCE_TO_DETECTOR_MM
    # The ray is tilted by 0.4 / 3300 rad, so the closest point differs from
    # the point at target depth by that angle squared times 2100 mm: 3e-5 mm.
    np.testing.assert_allclose(
        point_mm, [0.0, 0.5 * row_at_target_mm, 0.0], rtol=0.0, atol=1e-4
    )
    assert point_mm[1] > 0.1


@given(points_mm=st.lists(points_near_target_mm, min_size=1, max_size=5).map(np.array))
def test_triangulating_exact_images_recovers_the_points(
    imaging: ImagingModel, points_mm: FloatArray
) -> None:
    cameras = (*imaging.cameras, overhead_camera())
    pixels_px = np.stack([project_points(camera, points_mm) for camera in cameras])

    assert triangulate(cameras, pixels_px).shape == points_mm.shape
    np.testing.assert_allclose(
        triangulate(cameras, pixels_px), points_mm, rtol=0.0, atol=ROUND_OFF_MM
    )
    np.testing.assert_allclose(
        triangulate(cameras[:2], pixels_px[:2]), points_mm, rtol=0.0, atol=ROUND_OFF_MM
    )


@given(
    point_mm=points_near_target_mm,
    offsets_px=st.lists(st.floats(-5.0, 5.0), min_size=6, max_size=6),
)
def test_three_camera_triangulation_cannot_be_improved_by_a_small_step(
    imaging: ImagingModel, point_mm: FloatArray, offsets_px: list[float]
) -> None:
    # The summed squared distance to the rays curves by at least 1 mm^2 per
    # mm^2 in every direction, so a result more than about half a step away
    # from the minimum is improved by one of the six steps tried.
    cameras = (*imaging.cameras, overhead_camera())
    pixels_px = np.stack([project_points(camera, point_mm) for camera in cameras])
    pixels_px = pixels_px + np.array(offsets_px).reshape(3, 2)
    step_mm = 1.0e-3

    estimate_mm = triangulate(cameras, pixels_px[:, None, :])[0]

    best = summed_squared_distance(cameras, pixels_px, estimate_mm)
    for step in step_mm * np.vstack([np.eye(3), -np.eye(3)]):
        assert summed_squared_distance(cameras, pixels_px, estimate_mm + step) > best


def test_triangulation_takes_each_camera_with_its_own_pixels(
    imaging: ImagingModel,
) -> None:
    # A point off the plane of symmetry between the cameras: handing the
    # images to the wrong cameras must not give it back.
    point_mm = np.array([[40.0, -15.0, 25.0]])
    pixels_px = np.stack(
        [project_points(camera, point_mm) for camera in imaging.cameras]
    )

    swapped_mm = triangulate(imaging.cameras, pixels_px[::-1])

    assert np.linalg.norm(swapped_mm - point_mm) > 1.0


def test_triangulation_needs_two_cameras(imaging: ImagingModel) -> None:
    with pytest.raises(ValueError, match="at least 2 cameras, got 1"):
        triangulate(imaging.cameras[:1], np.zeros((1, 4, 2)))


@pytest.mark.parametrize("shape", [(3, 4, 2), (1, 4, 2), (2, 4, 3), (2, 2), (4, 2)])
def test_triangulation_needs_one_row_of_pixels_per_camera(
    imaging: ImagingModel, shape: tuple[int, ...]
) -> None:
    with pytest.raises(ValueError, match="expected shape") as raised:
        triangulate(imaging.cameras, np.full(shape, 511.5))
    assert str(raised.value) == f"pixels_px: expected shape (2, -1, 2), got {shape}"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_triangulation_needs_finite_pixels(imaging: ImagingModel, value: float) -> None:
    pixels_px = np.full((2, 4, 2), 511.5)
    pixels_px[1, 2, 0] = value

    with pytest.raises(ValueError, match="must be finite") as raised:
        triangulate(imaging.cameras, pixels_px)
    assert str(raised.value) == "pixels_px: every value must be finite"


@pytest.mark.parametrize("turn_rad", [0.0, 0.01])
def test_cameras_that_share_a_source_cannot_triangulate(
    imaging: ImagingModel, turn_rad: float
) -> None:
    # Two cameras at one source, the second turned about room y: both rays to
    # a point run from that source to the point, so they are one line and fix
    # no position along it.
    first = imaging.cameras[0]
    turned = make_transform(
        rotation_from_vector(np.array([0.0, turn_rad, 0.0]))
        @ first.T_room_camera[:3, :3],
        first.T_room_camera[:3, 3],
    )
    cameras = (first, replace(first, T_room_camera=turned))
    pixels_px = np.stack(
        [project_points(camera, imaging.fiducials_mm) for camera in cameras]
    )

    with pytest.raises(ValueError, match="parallel and do not determine it"):
        triangulate(cameras, pixels_px)


@pytest.mark.parametrize("along", [0.5, 0.2, 0.9])
def test_a_point_on_the_line_through_both_sources_cannot_be_triangulated(
    imaging: ImagingModel, along: float
) -> None:
    # Seen from either source, a point between the two lies toward the other
    # source: the two rays are the same line. One such point among others
    # that are well determined is enough to refuse.
    first_mm, second_mm = (camera.T_room_camera[:3, 3] for camera in imaging.cameras)
    between_mm = first_mm + along * (second_mm - first_mm)
    assert np.all(np.cross(between_mm - first_mm, between_mm - second_mm) == 0.0)
    points_mm = np.array([[10.0, -20.0, 30.0], between_mm, [0.0, 0.0, 0.0]])
    pixels_px = np.stack(
        [project_points(camera, points_mm) for camera in imaging.cameras]
    )

    np.testing.assert_allclose(
        triangulate(imaging.cameras, pixels_px[:, ::2]),
        points_mm[::2],
        rtol=0.0,
        atol=ROUND_OFF_MM,
    )
    with pytest.raises(ValueError, match="parallel and do not determine it"):
        triangulate(imaging.cameras, pixels_px)


def test_a_third_camera_elsewhere_makes_up_for_two_that_share_a_source(
    imaging: ImagingModel,
) -> None:
    cameras = (imaging.cameras[0], imaging.cameras[0], overhead_camera())
    pixels_px = np.stack(
        [project_points(camera, imaging.fiducials_mm) for camera in cameras]
    )

    np.testing.assert_allclose(
        triangulate(cameras, pixels_px),
        imaging.fiducials_mm,
        rtol=0.0,
        atol=ROUND_OFF_MM,
    )


def test_rays_that_meet_at_a_small_angle_still_determine_the_point(
    imaging: ImagingModel,
) -> None:
    # Two sources 1 mm apart see the target along rays 1 / 2121 rad apart.
    # That is poorly conditioned, not undetermined: the summed projectors
    # keep a smallest eigenvalue of one minus the cosine of that angle,
    # 1.1e-7, which magnifies the round-off of a source position, 2121 mm
    # times 2.2e-16, to some 4e-6 mm along the rays.
    first = imaging.cameras[0]
    beside = make_transform(
        first.T_room_camera[:3, :3], first.T_room_camera[:3, 3] + [0.0, 1.0, 0.0]
    )
    cameras = (first, replace(first, T_room_camera=beside))
    pixels_px = np.stack(
        [project_points(camera, imaging.fiducials_mm) for camera in cameras]
    )

    points_mm = triangulate(cameras, pixels_px)

    np.testing.assert_allclose(points_mm, imaging.fiducials_mm, rtol=0.0, atol=1.0e-4)


# --- Rigid registration -----------------------------------------------------------


@given(
    layout_shift_mm=st.lists(vectors(5.0), min_size=4, max_size=4).map(np.array),
    rotation_rad=small_rotations_rad,
    translation_mm=shifts_mm,
    noise_mm=st.lists(vectors(2.0), min_size=4, max_size=4).map(np.array),
)
def test_registration_matches_an_independent_least_squares_alignment(
    imaging: ImagingModel,
    layout_shift_mm: FloatArray,
    rotation_rad: FloatArray,
    translation_mm: FloatArray,
    noise_mm: FloatArray,
) -> None:
    # The shipped layout with every fiducial moved by up to 5 mm per axis
    # stays far from a line, so the best rotation is well determined.
    reference_mm = imaging.fiducials_mm + layout_shift_mm
    T_measured_reference_true = make_transform(
        rotation_from_vector(rotation_rad), translation_mm
    )
    measured_mm = transform_points(T_measured_reference_true, reference_mm) + noise_mm

    T_measured_reference_fit = fit_rigid_transform(reference_mm, measured_mm)

    reference_centre_mm = reference_mm.mean(axis=0)
    measured_centre_mm = measured_mm.mean(axis=0)
    aligned, _ = Rotation.align_vectors(
        measured_mm - measured_centre_mm, reference_mm - reference_centre_mm
    )
    np.testing.assert_allclose(
        T_measured_reference_fit[:3, :3], aligned.as_matrix(), rtol=0.0, atol=ROUND_OFF
    )
    np.testing.assert_allclose(
        T_measured_reference_fit[:3, 3],
        measured_centre_mm - aligned.apply(reference_centre_mm),
        rtol=0.0,
        atol=ROUND_OFF_MM,
    )
    assert np.array_equal(T_measured_reference_fit[3], [0.0, 0.0, 0.0, 1.0])


@given(rotation_rad=small_rotations_rad, translation_mm=shifts_mm)
def test_registration_recovers_a_rigid_motion_of_three_points(
    rotation_rad: FloatArray, translation_mm: FloatArray
) -> None:
    # Three points span only a plane, so the fit must complete the rotation
    # with the right handedness by itself.
    reference_mm = np.array(
        [[20.0, 5.0, -10.0], [-12.0, 18.0, -8.0], [-8.0, -22.0, -6.0]]
    )
    T_measured_reference_true = make_transform(
        rotation_from_vector(rotation_rad), translation_mm
    )

    T_measured_reference_fit = fit_rigid_transform(
        reference_mm, transform_points(T_measured_reference_true, reference_mm)
    )

    np.testing.assert_allclose(
        T_measured_reference_fit[:3, :3],
        T_measured_reference_true[:3, :3],
        rtol=0.0,
        atol=ROUND_OFF,
    )
    np.testing.assert_allclose(
        T_measured_reference_fit[:3, 3],
        T_measured_reference_true[:3, 3],
        rtol=0.0,
        atol=ROUND_OFF_MM,
    )


def test_registration_returns_a_rotation_where_plain_svd_gives_a_reflection(
    imaging: ImagingModel,
) -> None:
    # The measured points are the mirror image of the layout, so the closest
    # orthogonal matrix is a reflection: the unguarded formula returns it.
    reference_mm = imaging.fiducials_mm
    measured_mm = reference_mm * np.array([1.0, 1.0, -1.0]) + np.array([3.0, -4.0, 5.0])
    reference_centred_mm = reference_mm - reference_mm.mean(axis=0)
    measured_centred_mm = measured_mm - measured_mm.mean(axis=0)
    left, _, right_transposed = np.linalg.svd(
        reference_centred_mm.T @ measured_centred_mm
    )
    assert np.linalg.det(right_transposed.T @ left.T) == pytest.approx(
        -1.0, abs=ROUND_OFF
    )

    T_measured_reference_fit = fit_rigid_transform(reference_mm, measured_mm)

    aligned, _ = Rotation.align_vectors(measured_centred_mm, reference_centred_mm)
    assert np.linalg.det(T_measured_reference_fit[:3, :3]) == pytest.approx(
        1.0, abs=ROUND_OFF
    )
    np.testing.assert_allclose(
        T_measured_reference_fit[:3, :3] @ T_measured_reference_fit[:3, :3].T,
        np.eye(3),
        rtol=0.0,
        atol=ROUND_OFF,
    )
    np.testing.assert_allclose(
        T_measured_reference_fit[:3, :3], aligned.as_matrix(), rtol=0.0, atol=ROUND_OFF
    )


def test_registration_maps_reference_onto_measured_not_the_reverse() -> None:
    # A quarter turn about z followed by a shift: reference x becomes measured y.
    reference_mm = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [0.0, 20.0, 0.0]])
    measured_mm = np.array([[1.0, 2.0, 3.0], [1.0, 12.0, 3.0], [-19.0, 2.0, 3.0]])

    T_measured_reference_fit = fit_rigid_transform(reference_mm, measured_mm)

    quarter_turn = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    np.testing.assert_allclose(
        T_measured_reference_fit[:3, :3], quarter_turn, rtol=0.0, atol=ROUND_OFF
    )
    np.testing.assert_allclose(
        T_measured_reference_fit[:3, 3], [1.0, 2.0, 3.0], rtol=0.0, atol=ROUND_OFF_MM
    )


@pytest.mark.parametrize(
    ("reference_shape", "measured_shape", "message"),
    [
        ((4, 3), (5, 3), "measured_mm: expected shape (4, 3), got (5, 3)"),
        ((4, 3), (4, 2), "measured_mm: expected shape (4, 3), got (4, 2)"),
        ((4, 2), (4, 2), "reference_mm: expected shape (-1, 3), got (4, 2)"),
        ((3,), (3,), "reference_mm: expected shape (-1, 3), got (3,)"),
        ((2, 3), (2, 3), "registration needs at least 3 points, got 2"),
        ((0, 3), (0, 3), "registration needs at least 3 points, got 0"),
    ],
)
def test_registration_rejects_point_sets_it_cannot_use(
    reference_shape: tuple[int, ...], measured_shape: tuple[int, ...], message: str
) -> None:
    rng = np.random.default_rng(0)

    with pytest.raises(ValueError, match=r"expected shape|at least 3 points") as raised:
        fit_rigid_transform(rng.random(reference_shape), rng.random(measured_shape))
    assert str(raised.value) == message


@pytest.mark.parametrize(
    "reference_mm",
    [
        [[1001, 1002, 1003], [1002, 1004, 1006], [1004, 1008, 1012]],
        [[0, 0, 0], [1, 1, 1], [2, 2, 2], [-5, -5, -5]],
        [[7, 7, 7], [7, 7, 7], [7, 7, 7]],
    ],
)
def test_registration_rejects_reference_points_on_one_line(
    imaging: ImagingModel, reference_mm: list[list[int]]
) -> None:
    measured_mm = imaging.fiducials_mm[: len(reference_mm)]

    with pytest.raises(ValueError, match="must not all lie on one line"):
        fit_rigid_transform(np.array(reference_mm, dtype=float), measured_mm)


def test_collinearity_is_judged_on_the_points_not_on_their_place_in_space() -> None:
    on_one_line = np.array([[1001.0, 1002.0, 1003.0], [1002.0, 1004.0, 1006.0]])
    third_on_line = np.array([[1004.0, 1008.0, 1012.0]])
    third_off_line = np.array([[1004.0, 1008.0, 1012.001]])

    assert points_are_collinear(np.vstack([on_one_line, third_on_line]))
    assert not points_are_collinear(np.vstack([on_one_line, third_off_line]))


def test_batched_rigid_fit_is_the_single_fit_of_each_measurement() -> None:
    # Noisy measurements, some mirrored so that the reflection guard has work
    # to do, in a batch of two rows of three.
    rng = np.random.default_rng(7)
    reference_mm = rng.normal(0.0, 20.0, (5, 3))
    measured_mm = reference_mm + rng.normal(0.0, 5.0, (2, 3, 5, 3))
    measured_mm[1] *= np.array([1.0, 1.0, -1.0])

    T_measured_reference = fit_rigid_transforms(reference_mm, measured_mm)

    assert T_measured_reference.shape == (2, 3, 4, 4)
    for index in np.ndindex(2, 3):
        expected = fit_rigid_transform(reference_mm, measured_mm[index])
        np.testing.assert_allclose(
            T_measured_reference[index], expected, rtol=0.0, atol=1e-10
        )
        assert np.linalg.det(T_measured_reference[index][:3, :3]) > 0.0


def test_batched_rigid_fit_of_one_measurement_is_the_single_fit_bit_for_bit() -> None:
    rng = np.random.default_rng(8)
    reference_mm = rng.normal(0.0, 20.0, (4, 3))
    measured_mm = reference_mm + rng.normal(0.0, 5.0, (4, 3))

    T_measured_reference = fit_rigid_transforms(reference_mm, measured_mm[None])

    expected = fit_rigid_transform(reference_mm, measured_mm)
    assert T_measured_reference[0].tobytes() == expected.tobytes()


@pytest.mark.parametrize("measured_shape", [(2, 5, 3), (2, 4, 2), (3,)])
def test_batched_rigid_fit_rejects_measurements_of_another_layout(
    measured_shape: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError, match="measured_mm: expected shape"):
        fit_rigid_transforms(np.eye(4, 3), np.zeros(measured_shape))


def test_batched_rigid_fit_keeps_the_checks_of_the_single_fit() -> None:
    line_mm = np.outer(np.arange(4.0), [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="at least 3 points"):
        fit_rigid_transforms(np.eye(3)[:2], np.zeros((6, 2, 3)))
    with pytest.raises(ValueError, match="must not all lie on one line"):
        fit_rigid_transforms(line_mm, np.zeros((6, 4, 3)))
    with pytest.raises(ValueError, match="measured_mm: every value must be finite"):
        fit_rigid_transforms(np.eye(4, 3), np.full((6, 4, 3), np.nan))
