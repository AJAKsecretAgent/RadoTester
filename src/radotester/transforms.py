"""Rigid transforms as 4x4 homogeneous matrices. Lengths in mm, angles in rad.

A transform named ``T_a_b`` is the pose of frame b expressed in frame a: it maps
coordinates of a point given in b to coordinates of the same point in a, so
``T_a_c = T_a_b @ T_b_c``. Functions documented with a ``(..., n)`` shape accept
leading batch dimensions; the single-axis rotations take one scalar angle.
"""

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]


def frozen_array(values: Any, shape: tuple[int, ...], name: str) -> FloatArray:
    """Return a read-only float copy of ``values``, checked against ``shape``.

    A ``-1`` entry in ``shape`` matches any length along that axis. ``name``
    identifies the array in the error raised.

    Raises
    ------
    ValueError
        If the shape does not match, or a value is NaN or infinite.
    """
    array = np.array(values, dtype=np.float64)
    matches = array.ndim == len(shape) and all(
        want in (-1, got) for want, got in zip(shape, array.shape, strict=True)
    )
    if not matches:
        raise ValueError(f"{name}: expected shape {shape}, got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name}: every value must be finite")
    array.setflags(write=False)
    return array


def freeze_fields(instance: object, shapes: Mapping[str, tuple[int, ...]]) -> None:
    """Replace array attributes of a frozen dataclass by read-only checked copies.

    ``shapes`` maps each attribute name to its required shape, with ``-1``
    matching any length along an axis. Every value must be finite.
    """
    for name, shape in shapes.items():
        array = frozen_array(getattr(instance, name), shape, name)
        object.__setattr__(instance, name, array)


def rotation_x(angle_rad: float) -> FloatArray:
    """Return the 3x3 rotation by ``angle_rad`` about the x axis."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rotation_z(angle_rad: float) -> FloatArray:
    """Return the 3x3 rotation by ``angle_rad`` about the z axis."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rotation_from_vector(rotation_vector_rad: FloatArray) -> FloatArray:
    """Return the rotation matrix for an axis-angle vector in rad, shape (..., 3)."""
    matrix: FloatArray = Rotation.from_rotvec(rotation_vector_rad).as_matrix()
    return matrix


def rotation_vector(rotation: FloatArray) -> FloatArray:
    """Return the axis-angle vector in rad of a rotation matrix, shape (..., 3, 3)."""
    vector: FloatArray = Rotation.from_matrix(rotation).as_rotvec()
    return vector


def make_transform(rotation: FloatArray, translation_mm: FloatArray) -> FloatArray:
    """Assemble a transform from a rotation (..., 3, 3) and a translation in mm.

    The translation, shape (3,) or (..., 3), is broadcast to the batch shape of
    the rotation.
    """
    rotation = np.asarray(rotation, dtype=np.float64)
    transform = np.zeros((*rotation.shape[:-2], 4, 4))
    transform[..., :3, :3] = rotation
    transform[..., :3, 3] = translation_mm
    transform[..., 3, 3] = 1.0
    return transform


def invert_transform(T_a_b: FloatArray) -> FloatArray:
    """Return ``T_b_a`` for a rigid transform ``T_a_b`` of shape (..., 4, 4)."""
    rotation_b_a = np.swapaxes(T_a_b[..., :3, :3], -1, -2)
    translation_mm = -np.einsum("...ij,...j->...i", rotation_b_a, T_a_b[..., :3, 3])
    return make_transform(rotation_b_a, translation_mm)


def transform_points(T_a_b: FloatArray, points_b_mm: FloatArray) -> FloatArray:
    """Return points given in frame b, shape (..., 3) in mm, expressed in frame a."""
    points_a_mm: FloatArray = points_b_mm @ T_a_b[:3, :3].T + T_a_b[:3, 3]
    return points_a_mm
