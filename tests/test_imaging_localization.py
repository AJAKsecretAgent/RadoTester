"""Imaging error model and target localisation, checked against analytic cases.

Lengths in mm, angles in rad, detector coordinates in px. Every comparison
states its absolute tolerance and switches the relative one off.
"""

import ast
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import radotester.imaging
from radotester.errors.imaging import (
    ImagingError,
    LocalizationNoise,
    draw_localization_noise,
    localize_target,
    localize_with_noise,
    perturbed_cameras,
)
from radotester.imaging.localization import estimate_target_pose, image_points
from radotester.imaging.model import ImagingModel
from radotester.imaging.projection import on_detector, project_points
from radotester.imaging.registration import fit_rigid_transform
from radotester.imaging.triangulation import triangulate
from radotester.transforms import (
    FloatArray,
    invert_transform,
    make_transform,
    rotation_from_vector,
    rotation_vector,
    transform_points,
)

# Round-off of a pose that went through projection, triangulation and
# registration. No length in that chain exceeds the source-to-detector
# distance D, so one rounding moves a point by at most eps * D; the chain is
# allowed this many of them. The orientation is found from points one fiducial
# spread apart, so it carries that position error divided by the spread.
ROUNDINGS = 20
EPSILON = float(np.finfo(np.float64).eps)

# Round-off of positions a few metres from the room origin and of unit vectors.
ROUND_OFF_MM = 1e-9
ROUND_OFF = 1e-12

# Shipped geometry, restated by hand: each source is 1500 mm to the side of
# and 1500 mm above the target; the central rays run from the sources through
# the target, and detector columns of the first camera run across its ray.
SOURCE_MM = (np.array([1500.0, 0.0, 1500.0]), np.array([-1500.0, 0.0, 1500.0]))
SOURCE_TO_TARGET_MM = 1500.0 * np.sqrt(2.0)
CENTRAL_RAY = (
    np.array([-1.0, 0.0, -1.0]) / np.sqrt(2.0),
    np.array([1.0, 0.0, -1.0]) / np.sqrt(2.0),
)
FIRST_COLUMN_AXIS = np.array([-1.0, 0.0, 1.0]) / np.sqrt(2.0)
ROOM_Y = np.array([0.0, 1.0, 0.0])

# Shipped detectors, restated by hand: 1024 pixels of 0.4 mm along each axis,
# 3300 mm from the source, with the principal point at pixel 511.5 in the
# middle. Each edge therefore lies 512 pixels, 204.8 mm, from the foot of the
# central ray.
PIXEL_PITCH_MM = 0.4
SOURCE_TO_DETECTOR_MM = 3300.0
PRINCIPAL_POINT_PX = 511.5
DETECTOR_HALF_WIDTH_MM = 512 * PIXEL_PITCH_MM

# Size at the target of one detector pixel: 0.4 mm demagnified by 3300 mm over
# the source-to-target distance, about 0.257 mm.
PIXEL_AT_TARGET_MM = PIXEL_PITCH_MM * SOURCE_TO_TARGET_MM / SOURCE_TO_DETECTOR_MM

# How far each side of a detector edge the field-of-view tests place an image:
# a millionth of a millimetre or of a milliradian at the target, some 1e-5 px,
# where the round-off of an image is about 1e-12 px.
EDGE_MARGIN_MM = 1e-9
EDGE_MARGIN_RAD = 1e-9

# Trials of the statistical tests. A standard deviation estimated from n
# normal samples has a relative standard error of 1 / sqrt(2 (n - 1)), here
# 1.6 %; the tests allow four of those, which a correct model exceeds about
# once in 16 000 comparisons. The seed is fixed, so they cannot flicker.
TRIAL_COUNT = 2000
STD_TOLERANCE = 4.0 / np.sqrt(2.0 * (TRIAL_COUNT - 1))
MEAN_TOLERANCE = 4.0 / np.sqrt(TRIAL_COUNT)

SEED = 20240


def vectors(limit: float) -> st.SearchStrategy[FloatArray]:
    """Return a strategy of 3-vectors with every component within ``limit``."""
    return st.lists(st.floats(-limit, limit), min_size=3, max_size=3).map(np.array)


# Target poses: up to 50 mm per axis and 0.15 rad (8.6 degrees) per axis from
# the planned pose.
TARGET_SHIFT_LIMIT_MM = 50.0
target_shifts_mm = vectors(TARGET_SHIFT_LIMIT_MM)
target_turns_rad = vectors(0.15)

# Room points out to four times that shift on every axis: more than far enough
# to reach beyond any fiducial of those target poses.
points_about_target_mm = vectors(4.0 * TARGET_SHIFT_LIMIT_MM)

# Rigid motions of the whole imaging system: up to 20 mm and 0.05 rad per axis.
system_shifts_mm = vectors(20.0)
system_turns_rad = vectors(0.05)


def pose(rotation_rad: FloatArray, translation_mm: FloatArray) -> FloatArray:
    """Return the transform with the given axis-angle vector and translation."""
    return make_transform(rotation_from_vector(rotation_rad), translation_mm)


def error_with(
    *,
    camera_translation_mm: FloatArray | None = None,
    camera_rotation_rad: FloatArray | None = None,
    pixel_noise_px: float = 0.0,
    registration_noise_mm: float = 0.0,
    registration_noise_rad: float = 0.0,
) -> ImagingError:
    """Return the error of a two-camera system that is zero except where given."""
    zeros = np.zeros((2, 3))
    return ImagingError(
        zeros if camera_translation_mm is None else camera_translation_mm,
        zeros if camera_rotation_rad is None else camera_rotation_rad,
        pixel_noise_px,
        registration_noise_mm,
        registration_noise_rad,
        np.zeros(3),
    )


def biased(bias_mm: FloatArray) -> ImagingError:
    """Return the error of a two-camera system whose only fault is a bias."""
    return replace(ImagingError.none(2), registration_bias_mm=bias_mm)


def one_camera(index: int, vector: FloatArray) -> FloatArray:
    """Return per-camera rows that are ``vector`` for one camera and zero elsewhere."""
    rows = np.zeros((2, 3))
    rows[index] = vector
    return rows


def pose_difference(
    T_room_target_estimate: FloatArray, T_room_target: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Return how an estimated pose differs from a reference, both in the room frame.

    The first result is the estimated minus the reference position in mm; the
    second the axis-angle vector in rad of the rotation that takes the
    reference orientation to the estimated one.
    """
    shift_mm = T_room_target_estimate[:3, 3] - T_room_target[:3, 3]
    turn = T_room_target_estimate[:3, :3] @ T_room_target[:3, :3].T
    return shift_mm, rotation_vector(turn)


def position_round_off_mm(model: ImagingModel) -> float:
    """Return the round-off allowed on a localised position, in mm."""
    largest_mm = max(camera.source_to_detector_mm for camera in model.cameras)
    return ROUNDINGS * EPSILON * largest_mm


def fiducial_spread_mm(model: ImagingModel) -> float:
    """Return the root-mean-square distance of the fiducials from their centre."""
    centred_mm = model.fiducials_mm - model.fiducials_mm.mean(axis=0)
    return float(np.sqrt(np.mean(np.sum(centred_mm**2, axis=1))))


def rotation_round_off_rad(model: ImagingModel) -> float:
    """Return the round-off allowed on a localised orientation, in rad."""
    return position_round_off_mm(model) / fiducial_spread_mm(model)


def fiducial_reach_mm(model: ImagingModel) -> float:
    """Return the largest distance of a fiducial from the target centre, in mm."""
    return float(np.linalg.norm(model.fiducials_mm, axis=1).max())


def assert_same_pose(
    model: ImagingModel, T_room_target_estimate: FloatArray, T_room_target: FloatArray
) -> None:
    """Assert that two poses agree to the round-off of the localisation chain."""
    shift_mm, turn_rad = pose_difference(T_room_target_estimate, T_room_target)
    assert np.linalg.norm(shift_mm) <= position_round_off_mm(model)
    assert np.linalg.norm(turn_rad) <= rotation_round_off_rad(model)
    assert np.array_equal(T_room_target_estimate[3], [0.0, 0.0, 0.0, 1.0])


def depth_mm(points_mm: FloatArray) -> FloatArray:
    """Return the distance of room points from each shipped source along its ray.

    ``points_mm`` has shape (n, 3), mm; the result has shape (n, 2), one column
    per camera, mm.
    """
    depths_mm: FloatArray = np.column_stack(
        [
            (points_mm - source_mm) @ central_ray
            for source_mm, central_ray in zip(SOURCE_MM, CENTRAL_RAY, strict=True)
        ]
    )
    return depths_mm


def shift_along_y_to_the_edge_mm(model: ImagingModel, sign: float) -> FloatArray:
    """Return how far the target moves along signed room y until each image leaves.

    Detector rows run along room +y in both shipped cameras and a shift along
    y changes no depth, so a fiducial at height y and depth z is imaged
    y * 3300 / z from the principal row. It is at the edge when that equals
    the 204.8 mm from the principal point to the edge. The result has shape
    (n_fiducials, 2), one column per camera, in mm and positive.
    """
    edge_at_fiducial_mm = (
        DETECTOR_HALF_WIDTH_MM * depth_mm(model.fiducials_mm) / SOURCE_TO_DETECTOR_MM
    )
    limit_mm: FloatArray = edge_at_fiducial_mm - sign * model.fiducials_mm[:, 1:2]
    return limit_mm


def first_camera_tilt_about_y_to_the_edge_rad(
    model: ImagingModel, sign: float
) -> FloatArray:
    """Return the tilt of the first camera about signed room y that loses each image.

    Room +y is that camera's own +y axis, so the tilt turns the camera in the
    plane of its central ray and its column axis, toward the column axis. A
    fiducial seen at an angle from the central ray toward the column axis is
    then seen at that angle minus the tilt, at any height, and it is at the
    edge when this equals the angle the edge subtends, atan(204.8 / 3300).
    The result has shape (n_fiducials,), in rad and positive.
    """
    angle_rad = np.arctan2(
        model.fiducials_mm @ FIRST_COLUMN_AXIS, depth_mm(model.fiducials_mm)[:, 0]
    )
    edge_rad = np.arctan2(DETECTOR_HALF_WIDTH_MM, SOURCE_TO_DETECTOR_MM)
    limit_rad: FloatArray = edge_rad + sign * angle_rad
    return limit_rad


# --- Layering ---------------------------------------------------------------------


def test_the_imaging_package_imports_nothing_from_the_error_models() -> None:
    # The error model builds on the nominal geometry, never the reverse.
    imported = set()
    for directory in radotester.imaging.__path__:
        for source in sorted(Path(directory).glob("*.py")):
            for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom) and node.module is not None:
                    imported.add(node.module)
                elif isinstance(node, ast.Import):
                    imported.update(alias.name for alias in node.names)

    assert "radotester.imaging.model" in imported
    assert not [name for name in imported if name.startswith("radotester.errors")]


# --- Imaging error ----------------------------------------------------------------


def test_perfect_imaging_error_is_zero_for_every_camera() -> None:
    error = ImagingError.none(3)

    assert np.array_equal(error.camera_translation_mm, np.zeros((3, 3)))
    assert np.array_equal(error.camera_rotation_rad, np.zeros((3, 3)))
    assert error.pixel_noise_px == 0.0
    assert error.registration_noise_mm == 0.0
    assert error.registration_noise_rad == 0.0
    assert np.array_equal(error.registration_bias_mm, np.zeros(3))


@pytest.mark.parametrize(
    ("translation_shape", "rotation_shape", "message"),
    [
        ((2, 2), (2, 3), "camera_translation_mm: expected shape (-1, 3), got (2, 2)"),
        ((3,), (3,), "camera_translation_mm: expected shape (-1, 3), got (3,)"),
        ((2, 3), (3, 3), "camera_rotation_rad: expected shape (2, 3), got (3, 3)"),
        ((2, 3), (3,), "camera_rotation_rad: expected shape (2, 3), got (3,)"),
        ((2, 3), (2, 2), "camera_rotation_rad: expected shape (2, 3), got (2, 2)"),
    ],
)
def test_imaging_error_rejects_mismatched_shapes(
    translation_shape: tuple[int, ...], rotation_shape: tuple[int, ...], message: str
) -> None:
    with pytest.raises(ValueError, match="expected shape") as raised:
        ImagingError(
            np.zeros(translation_shape),
            np.zeros(rotation_shape),
            0.0,
            0.0,
            0.0,
            np.zeros(3),
        )
    assert str(raised.value) == message


@pytest.mark.parametrize(
    "field", ["pixel_noise_px", "registration_noise_mm", "registration_noise_rad"]
)
@pytest.mark.parametrize(
    "value", [-1.0e-9, -1.0, float("nan"), float("inf"), float("-inf")]
)
def test_imaging_error_rejects_noise_levels_that_are_not_finite_and_zero_or_positive(
    field: str, value: float
) -> None:
    with pytest.raises(ValueError, match="standard deviation") as raised:
        error_with(**{field: value})
    assert str(raised.value) == (
        f"{field}: a standard deviation must be finite and zero or positive, "
        f"got {value}"
    )


@pytest.mark.parametrize(
    "field", ["pixel_noise_px", "registration_noise_mm", "registration_noise_rad"]
)
@pytest.mark.parametrize("value", [0.0, 5.0e-324, 1.0e300])
def test_imaging_error_accepts_any_finite_noise_level_from_zero_up(
    field: str, value: float
) -> None:
    assert getattr(error_with(**{field: value}), field) == value


@pytest.mark.parametrize("field", ["camera_translation_mm", "camera_rotation_rad"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_imaging_error_rejects_camera_rows_that_are_not_finite(
    field: str, value: float
) -> None:
    with pytest.raises(ValueError, match="must be finite") as raised:
        error_with(**{field: one_camera(1, np.array([0.0, value, 0.0]))})
    assert str(raised.value) == f"{field}: every value must be finite"


def test_imaging_error_keeps_each_noise_level_in_its_own_field() -> None:
    error = ImagingError(
        np.zeros((2, 3)), np.zeros((2, 3)), 0.5, 0.25, 0.125, np.zeros(3)
    )

    assert error.pixel_noise_px == 0.5
    assert error.registration_noise_mm == 0.25
    assert error.registration_noise_rad == 0.125


def test_imaging_error_arrays_are_read_only_copies() -> None:
    translation_mm = np.full((2, 3), 0.5)
    rotation_rad = np.full((2, 3), 1.0e-3)

    error = error_with(
        camera_translation_mm=translation_mm, camera_rotation_rad=rotation_rad
    )
    translation_mm += 1.0
    rotation_rad += 1.0

    assert np.array_equal(error.camera_translation_mm, np.full((2, 3), 0.5))
    assert np.array_equal(error.camera_rotation_rad, np.full((2, 3), 1.0e-3))
    for name in ("camera_translation_mm", "camera_rotation_rad"):
        with pytest.raises(ValueError, match="read-only"):
            getattr(error, name)[...] = 0.0


# --- Real cameras -----------------------------------------------------------------


def test_perfect_cameras_are_the_assumed_ones(imaging: ImagingModel) -> None:
    real = perturbed_cameras(imaging.cameras, ImagingError.none(2))

    assert isinstance(real, tuple)
    assert len(real) == 2
    for actual, assumed in zip(real, imaging.cameras, strict=True):
        assert np.array_equal(actual.T_room_camera, assumed.T_room_camera)


def test_camera_translation_moves_one_source_in_the_room_frame(
    imaging: ImagingModel,
) -> None:
    shift_mm = np.array([0.3, -0.2, 0.1])
    error = error_with(camera_translation_mm=one_camera(1, shift_mm))

    moved = perturbed_cameras(imaging.cameras, error)

    assert np.array_equal(moved[0].T_room_camera, imaging.cameras[0].T_room_camera)
    np.testing.assert_allclose(
        moved[1].T_room_camera[:3, 3],
        SOURCE_MM[1] + shift_mm,
        rtol=0.0,
        atol=ROUND_OFF_MM,
    )
    assert np.array_equal(
        moved[1].T_room_camera[:3, :3], imaging.cameras[1].T_room_camera[:3, :3]
    )


def test_camera_rotation_turns_one_camera_about_its_own_source_in_the_room_frame(
    imaging: ImagingModel,
) -> None:
    # A quarter turn about room +z takes room +x to room +y. Applied in the
    # room frame it swings the first camera's central ray from (-1, 0, -1) to
    # (0, -1, -1) and its column axis from (-1, 0, 1) to (0, -1, 1); a turn in
    # the camera's own frame would leave the central ray where it was.
    quarter_turn_rad = np.array([0.0, 0.0, np.pi / 2])
    error = error_with(camera_rotation_rad=one_camera(0, quarter_turn_rad))

    turned = perturbed_cameras(imaging.cameras, error)

    assert np.array_equal(turned[0].T_room_camera[:3, 3], SOURCE_MM[0])
    np.testing.assert_allclose(
        turned[0].T_room_camera[:3, 2],
        np.array([0.0, -1.0, -1.0]) / np.sqrt(2.0),
        rtol=0.0,
        atol=ROUND_OFF,
    )
    np.testing.assert_allclose(
        turned[0].T_room_camera[:3, 0],
        np.array([0.0, -1.0, 1.0]) / np.sqrt(2.0),
        rtol=0.0,
        atol=ROUND_OFF,
    )
    assert np.array_equal(turned[1].T_room_camera, imaging.cameras[1].T_room_camera)


def test_camera_shift_is_not_turned_along_with_the_camera(
    imaging: ImagingModel,
) -> None:
    shift_mm = np.array([2.0, 0.0, 0.0])
    error = error_with(
        camera_translation_mm=one_camera(0, shift_mm),
        camera_rotation_rad=one_camera(0, np.array([0.0, 0.0, np.pi / 2])),
    )

    moved = perturbed_cameras(imaging.cameras, error)

    np.testing.assert_allclose(
        moved[0].T_room_camera[:3, 3],
        SOURCE_MM[0] + shift_mm,
        rtol=0.0,
        atol=ROUND_OFF_MM,
    )


def test_perturbing_keeps_the_detector_and_leaves_the_assumed_cameras_untouched(
    imaging: ImagingModel,
) -> None:
    before = [camera.T_room_camera.copy() for camera in imaging.cameras]
    error = error_with(
        camera_translation_mm=np.full((2, 3), 0.5),
        camera_rotation_rad=np.full((2, 3), 1.0e-3),
    )

    real = perturbed_cameras(imaging.cameras, error)

    for actual, assumed, pose_before in zip(real, imaging.cameras, before, strict=True):
        assert np.array_equal(assumed.T_room_camera, pose_before)
        assert not np.array_equal(actual.T_room_camera, pose_before)
        assert actual.source_to_detector_mm == assumed.source_to_detector_mm
        assert actual.pixel_pitch_mm == assumed.pixel_pitch_mm
        assert np.array_equal(actual.principal_point_px, assumed.principal_point_px)
        assert actual.detector_size_px == assumed.detector_size_px
        with pytest.raises(ValueError, match="read-only"):
            actual.T_room_camera[...] = 0.0


@pytest.mark.parametrize("camera_count", [1, 3])
def test_error_must_describe_every_camera(
    imaging: ImagingModel, camera_count: int
) -> None:
    with pytest.raises(
        ValueError, match=f"error describes {camera_count} cameras, got 2"
    ):
        perturbed_cameras(imaging.cameras, ImagingError.none(camera_count))


# --- Localisation with a perfect imaging system -----------------------------------


@given(rotation_rad=target_turns_rad, translation_mm=target_shifts_mm)
def test_perfect_imaging_recovers_the_target_pose(
    imaging: ImagingModel, rotation_rad: FloatArray, translation_mm: FloatArray
) -> None:
    T_room_target = pose(rotation_rad, translation_mm)

    T_room_target_estimate = localize_target(
        imaging, T_room_target, ImagingError.none(2), np.random.default_rng(SEED)
    )

    assert_same_pose(imaging, T_room_target_estimate, T_room_target)


def test_the_round_off_allowance_is_far_below_any_modelled_error(
    imaging: ImagingModel,
) -> None:
    # 20 roundings of 3300 mm, and that over a fiducial spread of some 20 mm.
    assert position_round_off_mm(imaging) == pytest.approx(1.47e-11, rel=0.01)
    assert 15.0 < fiducial_spread_mm(imaging) < 30.0
    assert rotation_round_off_rad(imaging) < 1.0e-12


def test_planned_pose_is_recovered_as_the_identity(imaging: ImagingModel) -> None:
    T_room_target_estimate = localize_target(
        imaging, np.eye(4), ImagingError.none(2), np.random.default_rng(SEED)
    )

    assert_same_pose(imaging, T_room_target_estimate, np.eye(4))


def test_without_noise_the_estimate_does_not_depend_on_the_random_stream(
    imaging: ImagingModel,
) -> None:
    # The cameras are off, so the estimate is not simply the true pose; with
    # every standard deviation at zero it must still be the same for any seed.
    T_room_target = pose(np.array([0.05, -0.1, 0.08]), np.array([12.0, -30.0, 25.0]))
    error = error_with(camera_rotation_rad=np.full((2, 3), 1.0e-3))

    first = localize_target(imaging, T_room_target, error, np.random.default_rng(1))
    second = localize_target(imaging, T_room_target, error, np.random.default_rng(2))

    assert np.array_equal(first, second)
    assert np.linalg.norm(first[:3, 3] - T_room_target[:3, 3]) > 0.1


def test_exact_images_of_the_fiducials_give_back_the_pose_that_placed_them(
    imaging: ImagingModel,
) -> None:
    # Hand-built pose: a quarter turn about room z, which takes target x to
    # room y and target y to room -x, then a shift.
    quarter_turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    shift_mm = np.array([12.0, -30.0, 25.0])
    fiducials_room_mm = imaging.fiducials_mm @ quarter_turn.T + shift_mm
    pixels_px = np.stack(
        [project_points(camera, fiducials_room_mm) for camera in imaging.cameras]
    )

    T_room_target_estimate = estimate_target_pose(imaging, pixels_px)

    assert_same_pose(
        imaging, T_room_target_estimate, make_transform(quarter_turn, shift_mm)
    )


# --- Field of view ----------------------------------------------------------------


@given(point_mm=points_about_target_mm, index=st.sampled_from([0, 1]))
def test_every_fiducial_of_the_target_poses_used_here_is_seen_on_both_detectors(
    imaging: ImagingModel, point_mm: FloatArray, index: int
) -> None:
    # A target centre up to 50 mm per axis from the room origin is at most
    # 50 sqrt(3) mm from it, and a fiducial at most its reach farther. Points
    # drawn beyond that ball are pulled back onto its surface.
    camera = imaging.cameras[index]
    reach_mm = TARGET_SHIFT_LIMIT_MM * np.sqrt(3.0) + fiducial_reach_mm(imaging)
    within_reach_mm = reach_mm * point_mm / max(reach_mm, np.linalg.norm(point_mm))
    assert np.linalg.norm(within_reach_mm) <= reach_mm + ROUND_OFF_MM

    pixel_px = project_points(camera, within_reach_mm)

    assert np.all(pixel_px >= -0.5)
    assert np.all(pixel_px <= np.array(camera.detector_size_px) - 0.5)
    assert on_detector(camera, pixel_px)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_target_can_move_along_room_y_until_a_fiducial_image_reaches_the_edge(
    imaging: ImagingModel, sign: float
) -> None:
    limits_mm = shift_along_y_to_the_edge_mm(imaging, sign)
    fiducial, camera = np.unravel_index(np.argmin(limits_mm), limits_mm.shape)
    limit_mm = limits_mm[fiducial, camera]
    just_inside = pose(np.zeros(3), sign * (limit_mm - EDGE_MARGIN_MM) * ROOM_Y)
    just_outside = pose(np.zeros(3), sign * (limit_mm + EDGE_MARGIN_MM) * ROOM_Y)

    T_room_target_estimate = localize_target(
        imaging, just_inside, ImagingError.none(2), np.random.default_rng(SEED)
    )

    # About 110 mm: the 204.8 mm to the edge demagnified to some 132 mm at
    # the target, less the 18 or 22 mm of the outermost fiducial.
    assert 105.0 < limit_mm < 115.0
    assert_same_pose(imaging, T_room_target_estimate, just_inside)
    with pytest.raises(ValueError, match="imaged off the detector") as raised:
        localize_target(
            imaging, just_outside, ImagingError.none(2), np.random.default_rng(SEED)
        )
    assert str(raised.value).startswith(
        f"fiducial {fiducial} is imaged off the detector of camera {camera}: "
    )
    assert str(raised.value).endswith(" px on a detector of 1024 by 1024 px")


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_one_camera_can_tilt_about_room_y_until_a_fiducial_image_reaches_the_edge(
    imaging: ImagingModel, sign: float
) -> None:
    limits_rad = first_camera_tilt_about_y_to_the_edge_rad(imaging, sign)
    fiducial = int(np.argmin(limits_rad))
    limit_rad = limits_rad[fiducial]
    just_inside = error_with(
        camera_rotation_rad=one_camera(0, sign * (limit_rad - EDGE_MARGIN_RAD) * ROOM_Y)
    )
    just_outside = error_with(
        camera_rotation_rad=one_camera(0, sign * (limit_rad + EDGE_MARGIN_RAD) * ROOM_Y)
    )

    T_room_target_estimate = localize_target(
        imaging, np.eye(4), just_inside, np.random.default_rng(SEED)
    )

    # About 0.05 rad: the 0.062 rad the edge subtends, less or plus the
    # 0.01 rad at which the outermost fiducial is seen.
    assert 0.05 < limit_rad < 0.06
    assert T_room_target_estimate.shape == (4, 4)
    assert np.all(np.isfinite(T_room_target_estimate))
    with pytest.raises(ValueError, match="imaged off the detector") as raised:
        localize_target(imaging, np.eye(4), just_outside, np.random.default_rng(SEED))
    assert str(raised.value).startswith(
        f"fiducial {fiducial} is imaged off the detector of camera 0: "
    )


def test_field_of_view_is_judged_on_the_true_images_not_the_noisy_ones(
    imaging: ImagingModel,
) -> None:
    # One fiducial image lies a hair from the edge, where detector noise of
    # 5 px throws the noisy image to either side in half the draws. Twenty
    # draws would all fall on the true side with a chance of one in a million.
    limit_mm = shift_along_y_to_the_edge_mm(imaging, 1.0).min()
    just_inside = pose(np.zeros(3), (limit_mm - EDGE_MARGIN_MM) * ROOM_Y)
    just_outside = pose(np.zeros(3), (limit_mm + EDGE_MARGIN_MM) * ROOM_Y)
    error = error_with(pixel_noise_px=5.0)
    rng = np.random.default_rng(SEED)

    for _ in range(20):
        assert localize_target(imaging, just_inside, error, rng).shape == (4, 4)
        with pytest.raises(ValueError, match="imaged off the detector"):
            localize_target(imaging, just_outside, error, rng)


def test_each_fiducial_must_fall_on_the_detector_of_its_own_camera(
    imaging: ImagingModel,
) -> None:
    # At the planned pose the highest image in the second camera is that of
    # the fiducial farthest along room +y for its depth. A second detector cut
    # off just above that row still sees everything; one row fewer does not,
    # whatever the size of the first detector.
    rows_from_principal_px = (
        imaging.fiducials_mm[:, 1]
        * SOURCE_TO_DETECTOR_MM
        / depth_mm(imaging.fiducials_mm)[:, 1]
        / PIXEL_PITCH_MM
    )
    fiducial = int(np.argmax(rows_from_principal_px))
    enough_rows = int(np.ceil(PRINCIPAL_POINT_PX + rows_from_principal_px.max() + 0.5))
    first, second = imaging.cameras

    def with_second_rows(rows: int) -> ImagingModel:
        cut_off = replace(second, detector_size_px=(1024, rows))
        return ImagingModel((first, cut_off), imaging.fiducials_mm)

    T_room_target_estimate = localize_target(
        with_second_rows(enough_rows),
        np.eye(4),
        ImagingError.none(2),
        np.random.default_rng(SEED),
    )

    assert 512 < enough_rows < 1024
    assert_same_pose(imaging, T_room_target_estimate, np.eye(4))
    with pytest.raises(ValueError, match="imaged off the detector") as raised:
        localize_target(
            with_second_rows(enough_rows - 1),
            np.eye(4),
            ImagingError.none(2),
            np.random.default_rng(SEED),
        )
    assert str(raised.value).startswith(
        f"fiducial {fiducial} is imaged off the detector of camera 1: "
    )
    assert str(raised.value).endswith(
        f" px on a detector of 1024 by {enough_rows - 1} px"
    )


def test_columns_of_the_first_detector_bound_its_images_along_u(
    imaging: ImagingModel,
) -> None:
    # The same along detector columns of the first camera, whose images are
    # displaced along u by the part of a fiducial along the column axis.
    columns_from_principal_px = (
        (imaging.fiducials_mm @ FIRST_COLUMN_AXIS)
        * SOURCE_TO_DETECTOR_MM
        / depth_mm(imaging.fiducials_mm)[:, 0]
        / PIXEL_PITCH_MM
    )
    enough_columns = int(
        np.ceil(PRINCIPAL_POINT_PX + columns_from_principal_px.max() + 0.5)
    )
    first, second = imaging.cameras

    def with_first_columns(columns: int) -> ImagingModel:
        cut_off = replace(first, detector_size_px=(columns, 1024))
        return ImagingModel((cut_off, second), imaging.fiducials_mm)

    T_room_target_estimate = localize_target(
        with_first_columns(enough_columns),
        np.eye(4),
        ImagingError.none(2),
        np.random.default_rng(SEED),
    )

    assert 512 < enough_columns < 1024
    assert_same_pose(imaging, T_room_target_estimate, np.eye(4))
    with pytest.raises(ValueError, match="imaged off the detector of camera 0"):
        localize_target(
            with_first_columns(enough_columns - 1),
            np.eye(4),
            ImagingError.none(2),
            np.random.default_rng(SEED),
        )


# --- Camera errors ----------------------------------------------------------------


@given(
    system_turn_rad=system_turns_rad,
    system_shift_mm=system_shifts_mm,
    rotation_rad=target_turns_rad,
    translation_mm=target_shifts_mm,
)
def test_moving_the_whole_imaging_system_moves_the_estimate_the_opposite_way(
    imaging: ImagingModel,
    system_turn_rad: FloatArray,
    system_shift_mm: FloatArray,
    rotation_rad: FloatArray,
    translation_mm: FloatArray,
) -> None:
    # Let one rigid motion G of the room carry every real camera:
    # T_room_camera_real = G @ T_room_camera_assumed. A real camera then sees a
    # room point p exactly where its assumed twin would see inverse(G) p, so
    # triangulating with the assumed cameras returns inverse(G) p for every
    # fiducial and the registered pose is inverse(G) @ T_room_target.
    # In the error model G turns every camera by its rotation, and moves the
    # source s of each camera from s to G s.
    T_room_moved = pose(system_turn_rad, system_shift_mm)
    T_room_target = pose(rotation_rad, translation_mm)
    sources_mm = np.array(SOURCE_MM)
    moved_sources_mm = sources_mm @ T_room_moved[:3, :3].T + T_room_moved[:3, 3]
    error = error_with(
        camera_translation_mm=moved_sources_mm - sources_mm,
        camera_rotation_rad=np.tile(system_turn_rad, (2, 1)),
    )

    T_room_target_estimate = localize_target(
        imaging, T_room_target, error, np.random.default_rng(SEED)
    )

    assert_same_pose(
        imaging, T_room_target_estimate, invert_transform(T_room_moved) @ T_room_target
    )


@pytest.mark.parametrize(
    "system_shift_mm", [(2.0, 0.0, 0.0), (0.0, -3.0, 0.0), (0.5, 1.5, -2.5)]
)
def test_shifting_both_cameras_shifts_the_estimate_the_opposite_way(
    imaging: ImagingModel, system_shift_mm: tuple[float, float, float]
) -> None:
    T_room_target = pose(np.array([0.05, -0.1, 0.08]), np.array([12.0, -30.0, 25.0]))
    error = error_with(camera_translation_mm=np.tile(system_shift_mm, (2, 1)))

    T_room_target_estimate = localize_target(
        imaging, T_room_target, error, np.random.default_rng(SEED)
    )

    expected = T_room_target.copy()
    expected[:3, 3] -= system_shift_mm
    assert_same_pose(imaging, T_room_target_estimate, expected)


def test_tilting_one_camera_moves_a_point_on_its_axis_along_the_other_axis(
    imaging: ImagingModel,
) -> None:
    # The first camera really is turned by an angle about room +y, in the
    # plane of both central rays. Its image of the target centre is then read
    # as a ray turned back by that angle about the source, which meets the
    # other camera's central ray at the source-to-target distance times the
    # tangent of the angle from the target. Exact, not first order.
    tilt_rad = 1.0e-3
    error = error_with(camera_rotation_rad=one_camera(0, tilt_rad * ROOM_Y))
    pixels_px = image_points(
        perturbed_cameras(imaging.cameras, error), np.zeros((1, 3))
    )

    point_mm = triangulate(imaging.cameras, pixels_px)[0]

    expected_mm = SOURCE_TO_TARGET_MM * np.tan(tilt_rad) * CENTRAL_RAY[1]
    np.testing.assert_allclose(point_mm, expected_mm, rtol=0.0, atol=ROUND_OFF_MM)


@pytest.mark.parametrize(
    ("index", "axis", "shift_per_rad_mm"),
    [
        # In the plane of the rays: the full lever arm, along the other ray.
        (0, ROOM_Y, (1500.0, 0.0, -1500.0)),
        (1, ROOM_Y, (1500.0, 0.0, 1500.0)),
        # About its column axis the ray leaves that plane, the two rays no
        # longer meet, and the estimate goes halfway: half the lever arm.
        (0, FIRST_COLUMN_AXIS, (0.0, 0.5 * SOURCE_TO_TARGET_MM, 0.0)),
        # About its own central ray the target centre, on that ray, stays put.
        (0, CENTRAL_RAY[0], (0.0, 0.0, 0.0)),
    ],
)
def test_tilting_one_camera_shifts_the_estimate_by_the_lever_arm(
    imaging: ImagingModel,
    index: int,
    axis: FloatArray,
    shift_per_rad_mm: tuple[float, float, float],
) -> None:
    # A camera really turned by a small rotation vector r about its source s
    # has its rays read as if turned back, which displaces the ray through a
    # point p by -r x (p - s): at the target centre by r x s, the angle times
    # the 2121 mm from source to target.
    tilt_rad = 1.0e-4
    error = error_with(camera_rotation_rad=one_camera(index, tilt_rad * axis))

    T_room_target_estimate = localize_target(
        imaging, np.eye(4), error, np.random.default_rng(SEED)
    )

    # First order in the tilt, and exact only at the target centre: over the
    # fiducials the displacement varies by the tilt times their distance from
    # the centre, which is all the registered position can be off by.
    tolerance_mm = tilt_rad * fiducial_reach_mm(imaging)
    np.testing.assert_allclose(
        T_room_target_estimate[:3, 3],
        tilt_rad * np.array(shift_per_rad_mm),
        rtol=0.0,
        atol=tolerance_mm,
    )
    assert tolerance_mm < 0.02 * tilt_rad * SOURCE_TO_TARGET_MM


@pytest.mark.parametrize(
    ("direction", "shift_per_mm"),
    [
        # Along the other camera's central ray: seen in full by this camera.
        (CENTRAL_RAY[1], -CENTRAL_RAY[1]),
        # Along room +y, where both cameras measure: the estimate goes halfway.
        (ROOM_Y, -0.5 * ROOM_Y),
        # Along its own central ray: the image of the target centre is unmoved.
        (CENTRAL_RAY[0], np.zeros(3)),
    ],
)
def test_shifting_one_camera_shifts_the_estimate_by_the_part_it_can_see(
    imaging: ImagingModel, direction: FloatArray, shift_per_mm: FloatArray
) -> None:
    # A source really displaced by d sees a point p where the assumed camera
    # would see p - d, so the assumed ray passes through p - d while the other
    # camera's ray still passes through p.
    shift_mm = 0.5
    error = error_with(camera_translation_mm=one_camera(0, shift_mm * direction))

    T_room_target_estimate = localize_target(
        imaging, np.eye(4), error, np.random.default_rng(SEED)
    )

    # Exact for a point at the target centre; the rays to the fiducials are
    # inclined to the central rays by up to their distance from the centre
    # over the source-to-target distance, about 0.011 rad.
    tolerance_mm = shift_mm * fiducial_reach_mm(imaging) / SOURCE_TO_TARGET_MM
    np.testing.assert_allclose(
        T_room_target_estimate[:3, 3],
        shift_mm * shift_per_mm,
        rtol=0.0,
        atol=tolerance_mm,
    )
    assert tolerance_mm < 0.02 * shift_mm


# --- Detector noise ---------------------------------------------------------------


def test_detector_noise_is_reproducible_from_the_seed(imaging: ImagingModel) -> None:
    T_room_target = pose(np.array([0.05, -0.1, 0.08]), np.array([12.0, -30.0, 25.0]))
    error = error_with(pixel_noise_px=0.5)

    first = localize_target(imaging, T_room_target, error, np.random.default_rng(SEED))
    again = localize_target(imaging, T_room_target, error, np.random.default_rng(SEED))
    other = localize_target(
        imaging, T_room_target, error, np.random.default_rng(SEED + 1)
    )

    assert np.array_equal(first, again)
    assert np.linalg.norm(first[:3, 3] - other[:3, 3]) > 1.0e-3


def test_pose_error_from_detector_noise_scales_with_its_standard_deviation(
    imaging: ImagingModel,
) -> None:
    T_room_target = pose(np.array([0.05, -0.1, 0.08]), np.array([12.0, -30.0, 25.0]))
    noise_px = 0.1

    single_mm, single_rad = pose_difference(
        localize_target(
            imaging,
            T_room_target,
            error_with(pixel_noise_px=noise_px),
            np.random.default_rng(SEED),
        ),
        T_room_target,
    )
    double_mm, double_rad = pose_difference(
        localize_target(
            imaging,
            T_room_target,
            error_with(pixel_noise_px=2.0 * noise_px),
            np.random.default_rng(SEED),
        ),
        T_room_target,
    )

    # The same random numbers scaled twice as large displace every fiducial
    # twice as far. Registration is linear in those displacements up to their
    # square over the fiducial spread, some 1e-6 mm for errors of 1e-2 mm.
    assert np.linalg.norm(single_mm) > 0.02 * noise_px * PIXEL_AT_TARGET_MM
    assert np.linalg.norm(single_rad) > 0.0
    second_order_mm = np.linalg.norm(double_mm) ** 2 / fiducial_spread_mm(imaging)
    second_order_rad = np.linalg.norm(double_rad) ** 2
    np.testing.assert_allclose(
        double_mm, 2.0 * single_mm, rtol=0.0, atol=second_order_mm
    )
    np.testing.assert_allclose(
        double_rad, 2.0 * single_rad, rtol=0.0, atol=second_order_rad
    )
    assert second_order_mm < 0.01 * np.linalg.norm(single_mm)
    assert second_order_rad < 0.01 * np.linalg.norm(single_rad)


def test_detector_noise_gives_the_position_scatter_the_geometry_predicts(
    imaging: ImagingModel,
) -> None:
    # One pixel of noise is 0.257 mm at the target. Along either central ray
    # only the other camera measures, so a triangulated fiducial scatters by
    # that much; along room +y both cameras measure and it scatters by that
    # over sqrt(2). The target position averages the four fiducials.
    noise_px = 0.5
    rng = np.random.default_rng(SEED)
    error = error_with(pixel_noise_px=noise_px)

    position_mm = np.array(
        [
            localize_target(imaging, np.eye(4), error, rng)[:3, 3]
            for _ in range(TRIAL_COUNT)
        ]
    )

    fiducial_count = len(imaging.fiducials_mm)
    along_ray_mm = noise_px * PIXEL_AT_TARGET_MM / np.sqrt(fiducial_count)
    # On top of the sampling tolerance: the fiducials sit at depths up to
    # 1.2 % from the target's, and the fitted rotation acting on the small
    # offset of their centre adds under 1 % to the scatter.
    tolerance = STD_TOLERANCE + 0.02
    for direction, expected_mm in [
        (CENTRAL_RAY[0], along_ray_mm),
        (CENTRAL_RAY[1], along_ray_mm),
        (ROOM_Y, along_ray_mm / np.sqrt(2.0)),
    ]:
        scatter_mm = np.std(position_mm @ direction, ddof=1)
        assert scatter_mm == pytest.approx(expected_mm, rel=tolerance)
        assert abs(np.mean(position_mm @ direction)) < MEAN_TOLERANCE * expected_mm


# --- Registration noise and the random stream -------------------------------------


def test_localisation_follows_the_documented_steps_and_random_stream(
    imaging: ImagingModel,
) -> None:
    # The noise is rebuilt here from a second generator with the same seed,
    # drawn in the documented order and shapes, and each step is carried out
    # with the separately tested building blocks.
    T_room_target = pose(np.array([0.05, -0.1, 0.08]), np.array([12.0, -30.0, 25.0]))
    error = ImagingError(
        camera_translation_mm=np.array([[0.4, -0.3, 0.2], [-0.1, 0.5, 0.3]]),
        camera_rotation_rad=np.array([[1e-3, -2e-3, 5e-4], [-8e-4, 3e-4, 1e-3]]),
        pixel_noise_px=0.3,
        registration_noise_mm=0.2,
        registration_noise_rad=4.0e-3,
        registration_bias_mm=np.zeros(3),
    )
    reference = np.random.default_rng(SEED)
    detector_noise = reference.standard_normal((2, 4, 2))
    position_noise = reference.standard_normal(3)
    rotation_noise = reference.standard_normal(3)

    T_room_target_estimate = localize_target(
        imaging, T_room_target, error, np.random.default_rng(SEED)
    )

    fiducials_room_mm = transform_points(T_room_target, imaging.fiducials_mm)
    pixels_px = np.stack(
        [
            project_points(camera, fiducials_room_mm)
            for camera in perturbed_cameras(imaging.cameras, error)
        ]
    )
    T_room_target_fit = fit_rigid_transform(
        imaging.fiducials_mm,
        triangulate(imaging.cameras, pixels_px + 0.3 * detector_noise),
    )
    expected = make_transform(
        rotation_from_vector(4.0e-3 * rotation_noise) @ T_room_target_fit[:3, :3],
        T_room_target_fit[:3, 3] + 0.2 * position_noise,
    )
    np.testing.assert_allclose(
        T_room_target_estimate[:3, 3], expected[:3, 3], rtol=0.0, atol=ROUND_OFF_MM
    )
    np.testing.assert_allclose(
        T_room_target_estimate[:3, :3], expected[:3, :3], rtol=0.0, atol=ROUND_OFF
    )


def test_registration_noise_is_added_in_the_room_frame(imaging: ImagingModel) -> None:
    # With perfect cameras the fit returns the true pose, so the estimate
    # differs from it by the registration noise alone: the position by the
    # second array drawn, the orientation by the third, as a rotation vector
    # applied on the room side of a target that is itself turned.
    T_room_target = pose(np.array([0.5, -0.4, 0.3]), np.array([12.0, -30.0, 25.0]))
    error = error_with(registration_noise_mm=0.2, registration_noise_rad=4.0e-3)
    reference = np.random.default_rng(SEED)
    reference.standard_normal((2, 4, 2))
    position_noise = reference.standard_normal(3)
    rotation_noise = reference.standard_normal(3)

    shift_mm, turn_rad = pose_difference(
        localize_target(imaging, T_room_target, error, np.random.default_rng(SEED)),
        T_room_target,
    )

    np.testing.assert_allclose(
        shift_mm, 0.2 * position_noise, rtol=0.0, atol=position_round_off_mm(imaging)
    )
    np.testing.assert_allclose(
        turn_rad,
        4.0e-3 * rotation_noise,
        rtol=0.0,
        atol=rotation_round_off_rad(imaging),
    )


def test_registration_noise_has_the_stated_standard_deviation(
    imaging: ImagingModel,
) -> None:
    T_room_target = pose(np.array([0.05, -0.1, 0.08]), np.array([12.0, -30.0, 25.0]))
    noise_mm, noise_rad = 0.3, 2.0e-3
    error = error_with(registration_noise_mm=noise_mm, registration_noise_rad=noise_rad)
    rng = np.random.default_rng(SEED)

    differences = [
        pose_difference(
            localize_target(imaging, T_room_target, error, rng), T_room_target
        )
        for _ in range(TRIAL_COUNT)
    ]

    shift_mm = np.array([shift for shift, _ in differences])
    turn_rad = np.array([turn for _, turn in differences])
    for samples, sigma in [(shift_mm, noise_mm), (turn_rad, noise_rad)]:
        assert samples.shape == (TRIAL_COUNT, 3)
        np.testing.assert_allclose(
            samples.std(axis=0, ddof=1), np.full(3, sigma), rtol=STD_TOLERANCE, atol=0.0
        )
        np.testing.assert_allclose(
            samples.mean(axis=0), np.zeros(3), rtol=0.0, atol=MEAN_TOLERANCE * sigma
        )


@pytest.mark.parametrize(
    "error",
    [
        ImagingError.none(2),
        error_with(pixel_noise_px=0.7),
        error_with(registration_noise_mm=0.4, registration_noise_rad=3.0e-3),
        error_with(
            pixel_noise_px=5.0, registration_noise_mm=2.0, registration_noise_rad=0.1
        ),
    ],
)
def test_the_random_stream_consumed_does_not_depend_on_the_noise_levels(
    imaging: ImagingModel, error: ImagingError
) -> None:
    rng = np.random.default_rng(SEED)
    reference = np.random.default_rng(SEED)
    for shape in [(2, 4, 2), (3,), (3,)]:
        reference.standard_normal(shape)

    localize_target(imaging, np.eye(4), error, rng)

    assert rng.bit_generator.state == reference.bit_generator.state
    assert rng.standard_normal() == reference.standard_normal()


# --- Registration bias ------------------------------------------------------------


def test_registration_bias_shifts_the_estimated_position_and_nothing_else(
    imaging: ImagingModel,
) -> None:
    # With no other error the fit returns the true pose, so the estimate is
    # the true pose with the bias added to its position in the room frame,
    # whatever the orientation of the target.
    T_room_target = pose(np.array([0.5, -0.4, 0.3]), np.array([12.0, -30.0, 25.0]))
    bias_mm = np.array([0.7, -1.3, 0.4])

    T_room_target_estimate = localize_target(
        imaging,
        T_room_target,
        biased(bias_mm),
        np.random.default_rng(SEED),
    )

    np.testing.assert_allclose(
        T_room_target_estimate[:3, 3],
        np.array([12.7, -31.3, 25.4]),
        rtol=0.0,
        atol=ROUND_OFF_MM,
    )
    np.testing.assert_allclose(
        T_room_target_estimate[:3, :3], T_room_target[:3, :3], rtol=0.0, atol=ROUND_OFF
    )


@pytest.mark.parametrize("bias", [np.zeros(2), np.zeros((1, 3)), np.zeros((2, 3))])
def test_imaging_error_rejects_a_bias_that_is_not_one_3_vector(
    bias: FloatArray,
) -> None:
    with pytest.raises(ValueError, match="registration_bias_mm: expected shape"):
        biased(bias)


def test_imaging_error_rejects_a_bias_that_is_not_finite_and_freezes_it() -> None:
    with pytest.raises(ValueError, match="registration_bias_mm: every value"):
        biased(np.array([0.0, float("nan"), 0.0]))
    bias_mm = np.array([0.1, 0.2, 0.3])

    error = biased(bias_mm)

    bias_mm[0] = 9.0
    assert error.registration_bias_mm[0] == 0.1
    assert not error.registration_bias_mm.flags.writeable


# --- Acquisitions in a batch, with explicit noise ---------------------------------

# An imaging chain with every error but the bias, as localisation stood before
# the bias and the batch were added.
BUSY_ERROR = error_with(
    camera_translation_mm=np.array([[0.4, -0.3, 0.2], [-0.1, 0.5, 0.3]]),
    camera_rotation_rad=np.array([[1e-3, -2e-3, 5e-4], [-8e-4, 3e-4, 1e-3]]),
    pixel_noise_px=0.3,
    registration_noise_mm=0.2,
    registration_noise_rad=4.0e-3,
)
BUSY_TARGET = pose(np.array([0.05, -0.1, 0.08]), np.array([12.0, -30.0, 25.0]))
ACQUISITION_COUNT = 5


def one_acquisition_by_steps(
    model: ImagingModel,
    error: ImagingError,
    detector: FloatArray,
    registration: tuple[FloatArray, FloatArray],
) -> FloatArray:
    """Return the estimate of ``BUSY_TARGET`` in one acquisition, without the bias.

    This is localisation as it was before acquisitions were batched, written
    out with the single-acquisition building blocks: ``detector``, shape
    (n_cameras, n_fiducials, 2), and the position and rotation draws of
    ``registration``, shape (3,) each, are unit-variance noise.
    """
    fiducials_room_mm = transform_points(BUSY_TARGET, model.fiducials_mm)
    pixels_px = np.stack(
        [
            project_points(camera, fiducials_room_mm)
            for camera in perturbed_cameras(model.cameras, error)
        ]
    )
    pixels_px = pixels_px + detector * error.pixel_noise_px
    T_room_target_fit = fit_rigid_transform(
        model.fiducials_mm, triangulate(model.cameras, pixels_px)
    )
    position_noise_mm = registration[0] * error.registration_noise_mm
    rotation_noise_rad = registration[1] * error.registration_noise_rad
    return make_transform(
        rotation_from_vector(rotation_noise_rad) @ T_room_target_fit[:3, :3],
        T_room_target_fit[:3, 3] + position_noise_mm,
    )


@pytest.mark.parametrize("error", [BUSY_ERROR, ImagingError.none(2)])
def test_one_localisation_is_bit_for_bit_what_it_was_before_bias_and_batch(
    imaging: ImagingModel, error: ImagingError
) -> None:
    # Three calls in a row on one generator: every pose, and the state the
    # generator is left in, must match the steps taken one acquisition at a
    # time with a zero bias nowhere in them.
    rng = np.random.default_rng(SEED)
    reference = np.random.default_rng(SEED)

    for _ in range(3):
        T_room_target_estimate = localize_target(imaging, BUSY_TARGET, error, rng)

        detector = reference.standard_normal((2, 4, 2))
        registration = (reference.standard_normal(3), reference.standard_normal(3))
        expected = one_acquisition_by_steps(imaging, error, detector, registration)
        assert T_room_target_estimate.tobytes() == expected.tobytes()
    assert rng.standard_normal() == reference.standard_normal()


def test_noise_is_drawn_as_detector_then_position_then_rotation(
    imaging: ImagingModel,
) -> None:
    reference = np.random.default_rng(SEED)
    detector = reference.standard_normal((ACQUISITION_COUNT, 2, 4, 2))
    position = reference.standard_normal((ACQUISITION_COUNT, 3))
    rotation = reference.standard_normal((ACQUISITION_COUNT, 3))

    noise = draw_localization_noise(
        np.random.default_rng(SEED), imaging, ACQUISITION_COUNT
    )

    assert len(noise) == ACQUISITION_COUNT
    assert np.array_equal(noise.detector, detector)
    assert np.array_equal(noise.position, position)
    assert np.array_equal(noise.rotation, rotation)
    assert not noise.detector.flags.writeable


@pytest.mark.parametrize(
    ("detector_shape", "position_shape", "rotation_shape"),
    [
        ((5, 2, 4, 3), (5, 3), (5, 3)),
        ((2, 4, 2), (1, 3), (1, 3)),
        ((5, 2, 4, 2), (4, 3), (5, 3)),
        ((5, 2, 4, 2), (5, 3), (5, 2)),
        ((5, 2, 4, 2), (5, 3), (3,)),
    ],
)
def test_localization_noise_rejects_arrays_that_do_not_share_one_count(
    detector_shape: tuple[int, ...],
    position_shape: tuple[int, ...],
    rotation_shape: tuple[int, ...],
) -> None:
    with pytest.raises(ValueError, match="expected shape"):
        LocalizationNoise(
            np.zeros(detector_shape), np.zeros(position_shape), np.zeros(rotation_shape)
        )


def test_each_acquisition_of_a_batch_is_the_single_acquisition_with_its_noise(
    imaging: ImagingModel,
) -> None:
    noise = draw_localization_noise(
        np.random.default_rng(SEED), imaging, ACQUISITION_COUNT
    )

    estimates = localize_with_noise(imaging, BUSY_TARGET, BUSY_ERROR, noise)

    assert estimates.shape == (ACQUISITION_COUNT, 4, 4)
    for index, estimate in enumerate(estimates):
        expected = one_acquisition_by_steps(
            imaging,
            BUSY_ERROR,
            noise.detector[index],
            (noise.position[index], noise.rotation[index]),
        )
        np.testing.assert_allclose(
            estimate[:3, 3], expected[:3, 3], rtol=0.0, atol=ROUND_OFF_MM
        )
        np.testing.assert_allclose(
            estimate[:3, :3], expected[:3, :3], rtol=0.0, atol=ROUND_OFF
        )
        assert np.array_equal(estimate[3], [0.0, 0.0, 0.0, 1.0])


def test_acquisitions_with_noise_differ_and_the_same_noise_reproduces_them(
    imaging: ImagingModel,
) -> None:
    # Every pair of acquisitions is apart by far more than round-off: the
    # registration noise alone is 0.2 mm per axis.
    noise = draw_localization_noise(
        np.random.default_rng(SEED), imaging, ACQUISITION_COUNT
    )
    copy = LocalizationNoise(noise.detector, noise.position, noise.rotation)

    estimates = localize_with_noise(imaging, BUSY_TARGET, BUSY_ERROR, noise)
    again = localize_with_noise(imaging, BUSY_TARGET, BUSY_ERROR, copy)

    position_mm = estimates[:, :3, 3]
    apart_mm = np.linalg.norm(position_mm[:, None] - position_mm[None], axis=-1)
    assert np.all(apart_mm[~np.eye(ACQUISITION_COUNT, dtype=bool)] > 1e-3)
    assert estimates.tobytes() == again.tobytes()


def test_noise_of_the_same_kind_differs_between_acquisitions_of_one_batch(
    imaging: ImagingModel,
) -> None:
    # Detector noise alone, then registration noise alone: each must reach
    # every acquisition with its own values, not the first acquisition's.
    noise = draw_localization_noise(
        np.random.default_rng(SEED), imaging, ACQUISITION_COUNT
    )
    for error in (
        error_with(pixel_noise_px=0.3),
        error_with(registration_noise_mm=0.2),
        error_with(registration_noise_rad=4.0e-3),
    ):
        estimates = localize_with_noise(imaging, BUSY_TARGET, error, noise)

        apart = np.abs(estimates[1:] - estimates[0]).max(axis=(1, 2))
        assert np.all(apart > 1e-6)


def test_zero_noise_draws_give_the_noise_free_estimate_in_every_acquisition(
    imaging: ImagingModel,
) -> None:
    # The standard deviations are not zero here: the draws are.
    silent = LocalizationNoise(
        np.zeros((ACQUISITION_COUNT, 2, 4, 2)),
        np.zeros((ACQUISITION_COUNT, 3)),
        np.zeros((ACQUISITION_COUNT, 3)),
    )
    expected = one_acquisition_by_steps(
        imaging, BUSY_ERROR, np.zeros((2, 4, 2)), (np.zeros(3), np.zeros(3))
    )

    estimates = localize_with_noise(imaging, BUSY_TARGET, BUSY_ERROR, silent)

    assert estimates.shape == (ACQUISITION_COUNT, 4, 4)
    for estimate in estimates:
        np.testing.assert_allclose(
            estimate[:3, 3], expected[:3, 3], rtol=0.0, atol=ROUND_OFF_MM
        )
        np.testing.assert_allclose(
            estimate[:3, :3], expected[:3, :3], rtol=0.0, atol=ROUND_OFF
        )


def test_the_bias_is_common_to_every_acquisition_of_a_batch(
    imaging: ImagingModel,
) -> None:
    noise = draw_localization_noise(
        np.random.default_rng(SEED), imaging, ACQUISITION_COUNT
    )
    bias_mm = np.array([0.7, -1.3, 0.4])
    biased = replace(BUSY_ERROR, registration_bias_mm=bias_mm)

    unbiased_estimates = localize_with_noise(imaging, BUSY_TARGET, BUSY_ERROR, noise)
    estimates = localize_with_noise(imaging, BUSY_TARGET, biased, noise)

    np.testing.assert_allclose(
        estimates[:, :3, 3] - unbiased_estimates[:, :3, 3],
        np.tile(bias_mm, (ACQUISITION_COUNT, 1)),
        rtol=0.0,
        atol=ROUND_OFF_MM,
    )
    assert np.array_equal(estimates[:, :3, :3], unbiased_estimates[:, :3, :3])


def test_noise_drawn_for_another_fiducial_layout_is_refused(
    imaging: ImagingModel,
) -> None:
    three_fiducials = replace(imaging, fiducials_mm=imaging.fiducials_mm[:3])
    noise = draw_localization_noise(np.random.default_rng(SEED), three_fiducials, 2)

    with pytest.raises(ValueError, match="detector draws of shape"):
        localize_with_noise(imaging, BUSY_TARGET, BUSY_ERROR, noise)


def test_a_localisation_that_raises_draws_nothing_from_the_generator(
    imaging: ImagingModel,
) -> None:
    # A target 1 m along room y is imaged off both detectors.
    rng = np.random.default_rng(SEED)
    far_away = pose(np.zeros(3), np.array([0.0, 1000.0, 0.0]))

    with pytest.raises(ValueError, match="off the detector"):
        localize_target(imaging, far_away, BUSY_ERROR, rng)

    assert rng.standard_normal() == np.random.default_rng(SEED).standard_normal()
