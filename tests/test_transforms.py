"""Property-based tests of the rigid-transform helpers. Lengths in mm, angles in rad.

Expected values are built with numpy and scipy directly, never with the helper
under test, so each property compares two separate computations.
"""

import re
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from scipy.spatial.transform import Rotation

from radotester.transforms import (
    FloatArray,
    freeze_fields,
    frozen_array,
    frozen_transform,
    invert_transform,
    make_transform,
    rotation_from_vector,
    rotation_vector,
    rotation_x,
    rotation_z,
    transform_points,
)

# Largest translation component drawn, a generous room size.
MAX_LENGTH_MM = 5000.0

# A handful of float64 operations (relative round-off 2.2e-16) on lengths up to
# MAX_LENGTH_MM leave errors near 1e-12 mm; the largest seen while writing these
# tests was 5.5e-12 mm. The limit sits two orders above that and is still a
# million times finer than a micrometre.
LENGTH_TOLERANCE_MM = 1e-9

# Rotation matrix entries and angles are of order one, so their round-off is near
# 1e-15 (largest seen: 1.3e-15); the limits sit three orders above that.
ROTATION_TOLERANCE = 1e-12
ANGLE_TOLERANCE_RAD = 1e-12

# An axis-angle vector is unique only for angles below pi: at exactly pi the
# vector and its negative describe the same rotation. The round trip is tested
# up to this margin below pi.
ANGLE_MARGIN_RAD = 1e-6

# Shortest direction vector accepted before normalizing it to a rotation axis.
MIN_DIRECTION_NORM = 0.1

# Leading batch shape used to compare batched calls with per-item calls.
BATCH_SHAPE = (2, 3)
BATCH_SIZE = int(np.prod(BATCH_SHAPE))

IDENTITY = np.eye(4)
BOTTOM_ROW = np.array([0.0, 0.0, 0.0, 1.0])

AxisRotation = Callable[[float], FloatArray]
AXIS_ROTATIONS: tuple[tuple[str, AxisRotation], ...] = (
    ("x", rotation_x),
    ("z", rotation_z),
)


def vectors(bound: float) -> st.SearchStrategy[FloatArray]:
    """Draw vectors of shape (3,) whose components lie within ``bound``."""
    return hnp.arrays(np.float64, (3,), elements=st.floats(-bound, bound))


@st.composite
def rotation_vectors(
    draw: st.DrawFn, max_angle_rad: float = np.pi - ANGLE_MARGIN_RAD
) -> FloatArray:
    """Draw axis-angle vectors in rad with an angle of at most ``max_angle_rad``."""
    direction = draw(vectors(1.0))
    norm = float(np.linalg.norm(direction))
    assume(norm > MIN_DIRECTION_NORM)
    angle_rad = draw(st.floats(0.0, max_angle_rad))
    vector: FloatArray = angle_rad * direction / norm
    return vector


@st.composite
def rigid_transforms(draw: st.DrawFn) -> FloatArray:
    """Draw 4x4 rigid transforms with translations in mm."""
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_rotvec(draw(rotation_vectors())).as_matrix()
    transform[:3, 3] = draw(vectors(MAX_LENGTH_MM))
    return transform


def batches(items: st.SearchStrategy[FloatArray]) -> st.SearchStrategy[FloatArray]:
    """Draw arrays of items stacked to the leading shape ``BATCH_SHAPE``."""
    stacked = st.lists(items, min_size=BATCH_SIZE, max_size=BATCH_SIZE)
    return stacked.map(
        lambda drawn: np.array(drawn).reshape(*BATCH_SHAPE, *drawn[0].shape)
    )


def assert_rotations_close(actual: FloatArray, expected: FloatArray) -> None:
    """Assert that two rotation matrices agree entry by entry."""
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=ROTATION_TOLERANCE)


def assert_lengths_close(actual_mm: FloatArray, expected_mm: FloatArray) -> None:
    """Assert that two arrays of lengths in mm agree entry by entry."""
    np.testing.assert_allclose(
        actual_mm, expected_mm, rtol=0.0, atol=LENGTH_TOLERANCE_MM
    )


def assert_transforms_close(actual: FloatArray, expected: FloatArray) -> None:
    """Assert that two transforms agree in rotation, translation and bottom row."""
    assert_rotations_close(actual[..., :3, :3], expected[..., :3, :3])
    assert_lengths_close(actual[..., :3, 3], expected[..., :3, 3])
    np.testing.assert_array_equal(actual[..., 3, :], expected[..., 3, :])


def assert_proper_rotation(rotation: FloatArray) -> None:
    """Assert that a 3x3 matrix is orthonormal with determinant +1."""
    assert_rotations_close(rotation.T @ rotation, np.eye(3))
    assert np.linalg.det(rotation) == pytest.approx(1.0, abs=ROTATION_TOLERANCE)


# --- invert_transform -------------------------------------------------------------


@given(rigid_transforms())
def test_inverse_of_inverse_is_the_original(T_a_b: FloatArray) -> None:
    assert_transforms_close(invert_transform(invert_transform(T_a_b)), T_a_b)


@given(rigid_transforms())
def test_transform_times_its_inverse_is_identity(T_a_b: FloatArray) -> None:
    T_b_a = invert_transform(T_a_b)
    assert_transforms_close(T_a_b @ T_b_a, IDENTITY)
    assert_transforms_close(T_b_a @ T_a_b, IDENTITY)


@given(rigid_transforms())
def test_inverse_matches_general_matrix_inverse(T_a_b: FloatArray) -> None:
    assert_transforms_close(invert_transform(T_a_b), np.linalg.inv(T_a_b))


@given(rigid_transforms(), rigid_transforms())
def test_inverse_of_a_product_reverses_the_factors(
    T_a_b: FloatArray, T_b_c: FloatArray
) -> None:
    T_c_a = invert_transform(T_a_b @ T_b_c)
    assert_transforms_close(T_c_a, invert_transform(T_b_c) @ invert_transform(T_a_b))


@given(batches(rigid_transforms()))
def test_batched_inverse_equals_per_item_inverse(T_a_b: FloatArray) -> None:
    T_b_a = invert_transform(T_a_b)
    assert T_b_a.shape == (*BATCH_SHAPE, 4, 4)
    for index in np.ndindex(*BATCH_SHAPE):
        assert_transforms_close(T_b_a[index], invert_transform(T_a_b[index]))


# --- rotation_from_vector and rotation_vector -------------------------------------


@given(rotation_vectors())
def test_rotation_vector_round_trip_below_pi(vector_rad: FloatArray) -> None:
    recovered_rad = rotation_vector(rotation_from_vector(vector_rad))
    np.testing.assert_allclose(
        recovered_rad, vector_rad, rtol=0.0, atol=ANGLE_TOLERANCE_RAD
    )


@given(rotation_vectors(max_angle_rad=np.pi))
def test_rotation_matrix_round_trip(vector_rad: FloatArray) -> None:
    rotation = Rotation.from_rotvec(vector_rad).as_matrix()
    assert_rotations_close(rotation_from_vector(rotation_vector(rotation)), rotation)


@given(rotation_vectors(max_angle_rad=4.0 * np.pi))
def test_rotation_from_vector_is_a_proper_rotation(vector_rad: FloatArray) -> None:
    assert_proper_rotation(rotation_from_vector(vector_rad))


@given(rotation_vectors(max_angle_rad=4.0 * np.pi))
def test_rotation_vector_angle_never_exceeds_pi(vector_rad: FloatArray) -> None:
    recovered_rad = rotation_vector(rotation_from_vector(vector_rad))
    assert np.linalg.norm(recovered_rad) <= np.pi + ANGLE_TOLERANCE_RAD


@given(rotation_vectors(), vectors(1.0))
def test_rotation_from_vector_turns_right_handed_about_its_axis(
    vector_rad: FloatArray, point: FloatArray
) -> None:
    # Rodrigues' formula written out: the part of the point along the axis stays,
    # the part across it turns by the angle in the right-handed sense.
    angle_rad = float(np.linalg.norm(vector_rad))
    assume(angle_rad > 0.0)
    axis = vector_rad / angle_rad
    expected = (
        point * np.cos(angle_rad)
        + np.cross(axis, point) * np.sin(angle_rad)
        + axis * np.dot(axis, point) * (1.0 - np.cos(angle_rad))
    )
    assert_rotations_close(rotation_from_vector(vector_rad) @ point, expected)


def test_zero_rotation_vector_is_the_identity() -> None:
    assert_rotations_close(rotation_from_vector(np.zeros(3)), np.eye(3))
    np.testing.assert_allclose(
        rotation_vector(np.eye(3)), np.zeros(3), rtol=0.0, atol=ANGLE_TOLERANCE_RAD
    )


@given(batches(rotation_vectors()))
def test_batched_rotation_conversions_equal_per_item_calls(
    vectors_rad: FloatArray,
) -> None:
    rotations = rotation_from_vector(vectors_rad)
    recovered_rad = rotation_vector(rotations)
    assert rotations.shape == (*BATCH_SHAPE, 3, 3)
    assert recovered_rad.shape == (*BATCH_SHAPE, 3)
    for index in np.ndindex(*BATCH_SHAPE):
        assert_rotations_close(
            rotations[index], rotation_from_vector(vectors_rad[index])
        )
        np.testing.assert_allclose(
            recovered_rad[index],
            rotation_vector(rotations[index]),
            rtol=0.0,
            atol=ANGLE_TOLERANCE_RAD,
        )


# --- rotation_x and rotation_z ---------------------------------------------------


@pytest.mark.parametrize(("axis", "rotate"), AXIS_ROTATIONS)
@given(angle_rad=st.floats(-2.0 * np.pi, 2.0 * np.pi))
def test_axis_rotation_is_a_proper_rotation_matching_scipy(
    axis: str, rotate: AxisRotation, angle_rad: float
) -> None:
    rotation = rotate(angle_rad)
    assert_proper_rotation(rotation)
    assert_rotations_close(rotation, Rotation.from_euler(axis, angle_rad).as_matrix())


@pytest.mark.parametrize("rotate", [rotation_x, rotation_z])
@given(first_rad=st.floats(-np.pi, np.pi), second_rad=st.floats(-np.pi, np.pi))
def test_axis_rotations_about_one_axis_add_their_angles(
    rotate: AxisRotation, first_rad: float, second_rad: float
) -> None:
    assert_rotations_close(
        rotate(first_rad) @ rotate(second_rad), rotate(first_rad + second_rad)
    )


@pytest.mark.parametrize(
    ("rotate", "start", "end"),
    [
        # A right-handed quarter turn carries each axis onto the next in the
        # cycle x -> y -> z -> x: about x it takes y to z, about z it takes x
        # to y.
        (rotation_x, [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
        (rotation_z, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
    ],
)
def test_quarter_turn_follows_the_right_hand_rule(
    rotate: AxisRotation, start: list[float], end: list[float]
) -> None:
    assert_rotations_close(rotate(np.pi / 2.0) @ np.array(start), np.array(end))


# --- make_transform ---------------------------------------------------------------


@given(rotation_vectors(), vectors(MAX_LENGTH_MM))
def test_make_transform_layout(
    vector_rad: FloatArray, translation_mm: FloatArray
) -> None:
    rotation = Rotation.from_rotvec(vector_rad).as_matrix()
    transform = make_transform(rotation, translation_mm)
    assert transform.shape == (4, 4)
    assert transform.dtype == np.float64
    np.testing.assert_array_equal(transform[:3, :3], rotation)
    np.testing.assert_array_equal(transform[:3, 3], translation_mm)
    np.testing.assert_array_equal(transform[3], BOTTOM_ROW)


@given(batches(rotation_vectors()), batches(vectors(MAX_LENGTH_MM)))
def test_batched_make_transform_equals_per_item_calls(
    vectors_rad: FloatArray, translations_mm: FloatArray
) -> None:
    rotations = Rotation.from_rotvec(vectors_rad.reshape(-1, 3)).as_matrix()
    rotations = rotations.reshape(*BATCH_SHAPE, 3, 3)
    transforms = make_transform(rotations, translations_mm)
    assert transforms.shape == (*BATCH_SHAPE, 4, 4)
    for index in np.ndindex(*BATCH_SHAPE):
        np.testing.assert_array_equal(
            transforms[index], make_transform(rotations[index], translations_mm[index])
        )


@given(batches(rotation_vectors()), vectors(MAX_LENGTH_MM))
def test_make_transform_shares_one_translation_across_a_batch(
    vectors_rad: FloatArray, translation_mm: FloatArray
) -> None:
    rotations = Rotation.from_rotvec(vectors_rad.reshape(-1, 3)).as_matrix()
    transforms = make_transform(rotations, translation_mm)
    for transform, rotation in zip(transforms, rotations, strict=True):
        np.testing.assert_array_equal(
            transform, make_transform(rotation, translation_mm)
        )


# --- transform_points -------------------------------------------------------------


def test_transform_points_maps_frame_b_coordinates_into_frame_a() -> None:
    # Frame b sits at (1, 2, 3) in a, turned a quarter turn about z: its x
    # axis is a's y axis.
    T_a_b = np.array(
        [
            [0.0, -1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 2.0],
            [0.0, 0.0, 1.0, 3.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    points_a_mm = transform_points(T_a_b, np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]))

    assert_lengths_close(points_a_mm, np.array([[1.0, 2.0, 3.0], [1.0, 7.0, 3.0]]))


@given(rigid_transforms(), vectors(MAX_LENGTH_MM))
def test_transform_points_matches_the_homogeneous_matrix_product(
    T_a_b: FloatArray, point_b_mm: FloatArray
) -> None:
    homogeneous_a_mm = T_a_b @ np.append(point_b_mm, 1.0)

    assert_lengths_close(transform_points(T_a_b, point_b_mm), homogeneous_a_mm[:3])


@given(rigid_transforms(), batches(vectors(MAX_LENGTH_MM)))
def test_batched_transform_points_equals_per_point_products(
    T_a_b: FloatArray, points_b_mm: FloatArray
) -> None:
    points_a_mm = transform_points(T_a_b, points_b_mm)

    assert points_a_mm.shape == (*BATCH_SHAPE, 3)
    for index in np.ndindex(*BATCH_SHAPE):
        expected_mm = T_a_b[:3, :3] @ points_b_mm[index] + T_a_b[:3, 3]
        assert_lengths_close(points_a_mm[index], expected_mm)


# --- frozen_array -----------------------------------------------------------------

SHAPES = hnp.array_shapes(min_dims=0, max_dims=3, min_side=1, max_side=4)
MAX_ENTRY = 1.0e6
ARRAY_NAME = "offset_mm"
NON_FINITE = [float("nan"), float("inf"), float("-inf")]


def shape_error(
    name: str, expected_shape: tuple[int, ...], shape: tuple[int, ...]
) -> str:
    """Return the message expected for an array called ``name`` of a wrong shape."""
    return f"{name}: expected shape {expected_shape}, got {shape}"


@given(st.data())
def test_frozen_array_is_a_read_only_copy_of_matching_values(
    data: st.DataObject,
) -> None:
    shape = data.draw(SHAPES)
    elements = st.floats(-MAX_ENTRY, MAX_ENTRY)
    values = data.draw(hnp.arrays(np.float64, shape, elements=elements))
    is_wildcard = data.draw(st.tuples(*[st.booleans()] * len(shape)))
    expected_shape = tuple(
        -1 if wildcard else side
        for wildcard, side in zip(is_wildcard, shape, strict=True)
    )
    original = values.copy()

    frozen = frozen_array(values, expected_shape, ARRAY_NAME)

    assert frozen.dtype == np.float64
    np.testing.assert_array_equal(frozen, original)
    assert not frozen.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        frozen[...] = 0.0
    values += 1.0
    np.testing.assert_array_equal(frozen, original)


@given(SHAPES, SHAPES)
def test_frozen_array_rejects_a_different_shape(
    shape: tuple[int, ...], expected_shape: tuple[int, ...]
) -> None:
    assume(shape != expected_shape)
    with pytest.raises(ValueError, match="expected shape") as raised:
        frozen_array(np.zeros(shape), expected_shape, ARRAY_NAME)
    assert str(raised.value) == shape_error(ARRAY_NAME, expected_shape, shape)


@pytest.mark.parametrize(
    ("shape", "expected_shape"),
    [
        ((2, 3), (-1,)),
        ((6,), (-1, 6)),
        ((2, 3), (-1, 4)),
        ((2, 3), (3, -1)),
        ((), (-1,)),
    ],
)
def test_frozen_array_wildcard_does_not_excuse_a_mismatch(
    shape: tuple[int, ...], expected_shape: tuple[int, ...]
) -> None:
    with pytest.raises(ValueError, match="expected shape") as raised:
        frozen_array(np.zeros(shape), expected_shape, ARRAY_NAME)
    assert str(raised.value) == shape_error(ARRAY_NAME, expected_shape, shape)


@pytest.mark.parametrize("name", ["a_mm", "tool_offset_mm", "T_room_base"])
def test_frozen_array_error_names_the_array(name: str) -> None:
    with pytest.raises(ValueError, match=re.escape(f"{name}: expected shape")):
        frozen_array(np.zeros(5), (6,), name)


def test_frozen_array_converts_nested_integers_to_floats() -> None:
    frozen = frozen_array([[1, 2, 3], [4, 5, 6]], (-1, 3), ARRAY_NAME)
    assert frozen.dtype == np.float64
    np.testing.assert_array_equal(frozen, np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))


@given(st.data())
def test_frozen_array_rejects_a_value_that_is_not_finite(data: st.DataObject) -> None:
    shape = data.draw(SHAPES)
    elements = st.floats(-MAX_ENTRY, MAX_ENTRY)
    values = data.draw(hnp.arrays(np.float64, shape, elements=elements))
    place = data.draw(st.tuples(*[st.integers(0, side - 1) for side in shape]))
    values[place] = data.draw(st.sampled_from(NON_FINITE))

    with pytest.raises(ValueError, match="must be finite") as raised:
        frozen_array(values, shape, ARRAY_NAME)
    assert str(raised.value) == f"{ARRAY_NAME}: every value must be finite"


@pytest.mark.parametrize("name", ["a_mm", "tool_offset_mm", "T_room_base"])
@pytest.mark.parametrize("value", NON_FINITE)
def test_frozen_array_error_names_the_array_that_is_not_finite(
    name: str, value: float
) -> None:
    with pytest.raises(ValueError, match="must be finite") as raised:
        frozen_array([0.0, value, 1.0], (3,), name)
    assert str(raised.value) == f"{name}: every value must be finite"


def test_frozen_array_accepts_the_extreme_finite_floats() -> None:
    largest = float(np.finfo(np.float64).max)
    smallest = float(np.nextafter(0.0, 1.0))

    frozen = frozen_array([largest, -largest, smallest, -0.0], (4,), ARRAY_NAME)

    np.testing.assert_array_equal(frozen, [largest, -largest, smallest, 0.0])


# --- frozen_transform -------------------------------------------------------------

TRANSFORM_NAME = "T_room_target"


def changed_identity(row: int, column: int, value: float) -> FloatArray:
    """Return the identity transform with one entry replaced by ``value``."""
    transform = np.eye(4)
    transform[row, column] = value
    return transform


@given(rigid_transforms(), rigid_transforms())
def test_frozen_transform_is_a_read_only_copy_of_a_rigid_transform(
    T_a_b: FloatArray, T_b_c: FloatArray
) -> None:
    # A drawn transform and a product of two, which carries their round-off.
    for transform in (T_a_b, T_a_b @ T_b_c):
        frozen = frozen_transform(transform, TRANSFORM_NAME)

        np.testing.assert_array_equal(frozen, transform)
        assert frozen is not transform
        assert not frozen.flags.writeable
        assert transform.flags.writeable


@pytest.mark.parametrize(
    ("transform", "message"),
    [
        # Scaled by 1 %: the matrix the delivery chain once took in silence.
        (np.diag([1.01, 1.01, 1.01, 1.0]), "not orthonormal"),
        # One axis stretched, and one axis leaning 0.001 rad into another.
        (changed_identity(1, 1, 1.001), "not orthonormal"),
        (changed_identity(0, 1, 0.001), "not orthonormal"),
        # A mirror: orthonormal, with determinant -1.
        (np.diag([1.0, 1.0, -1.0, 1.0]), "determinant -1"),
        (changed_identity(3, 3, 2.0), "last row"),
        (changed_identity(3, 0, 1e-3), "last row"),
    ],
)
def test_frozen_transform_rejects_a_matrix_that_is_not_rigid(
    transform: FloatArray, message: str
) -> None:
    with pytest.raises(ValueError, match=message) as raised:
        frozen_transform(transform, TRANSFORM_NAME)

    assert str(raised.value).startswith(f"{TRANSFORM_NAME}: ")


@pytest.mark.parametrize("shape", [(3, 3), (1, 4, 4), (4,), (3, 4)])
def test_frozen_transform_rejects_another_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="expected shape") as raised:
        frozen_transform(np.zeros(shape), TRANSFORM_NAME)

    assert str(raised.value) == (
        f"{TRANSFORM_NAME}: expected shape (4, 4), got {shape}"
    )


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_frozen_transform_rejects_a_value_that_is_not_finite(value: float) -> None:
    with pytest.raises(ValueError, match="must be finite"):
        frozen_transform(changed_identity(0, 3, value), TRANSFORM_NAME)


# --- freeze_fields ----------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Record:
    """A frozen record with two array fields and one field that is not an array."""

    offset_mm: object
    grid_mm: object
    label: str


RECORD_SHAPES = {"offset_mm": (3,), "grid_mm": (-1, 3)}


def test_freeze_fields_replaces_arrays_by_read_only_float_copies() -> None:
    grid_mm = np.arange(6).reshape(2, 3)
    original = grid_mm.copy()
    record = Record([1, 2, 3], grid_mm, "kept")

    freeze_fields(record, RECORD_SHAPES)

    for name, expected in (("offset_mm", [1.0, 2.0, 3.0]), ("grid_mm", original)):
        frozen = getattr(record, name)
        assert isinstance(frozen, np.ndarray)
        assert frozen.dtype == np.float64
        np.testing.assert_array_equal(frozen, expected)
        with pytest.raises(ValueError, match="read-only"):
            frozen[...] = 0.0
    grid_mm += 1
    np.testing.assert_array_equal(record.grid_mm, original)
    assert record.label == "kept"


@pytest.mark.parametrize(
    ("offset_shape", "grid_shape", "message"),
    [
        ((2,), (4, 3), shape_error("offset_mm", (3,), (2,))),
        ((3,), (4, 2), shape_error("grid_mm", (-1, 3), (4, 2))),
        ((3,), (3,), shape_error("grid_mm", (-1, 3), (3,))),
    ],
)
def test_freeze_fields_names_the_field_of_the_wrong_shape(
    offset_shape: tuple[int, ...], grid_shape: tuple[int, ...], message: str
) -> None:
    record = Record(np.zeros(offset_shape), np.zeros(grid_shape), "")

    with pytest.raises(ValueError, match="expected shape") as raised:
        freeze_fields(record, RECORD_SHAPES)
    assert str(raised.value) == message


@pytest.mark.parametrize("value", NON_FINITE)
def test_freeze_fields_names_the_field_that_is_not_finite(value: float) -> None:
    record = Record(np.zeros(3), [[0.0, 1.0, 2.0], [3.0, value, 5.0]], "")

    with pytest.raises(ValueError, match="must be finite") as raised:
        freeze_fields(record, RECORD_SHAPES)
    assert str(raised.value) == "grid_mm: every value must be finite"


def test_freeze_fields_leaves_unlisted_fields_alone() -> None:
    grid_mm = np.zeros((2, 3))
    record = Record(np.zeros(3), grid_mm, "")

    freeze_fields(record, {"offset_mm": (3,)})

    assert record.grid_mm is grid_mm
    assert grid_mm.flags.writeable
