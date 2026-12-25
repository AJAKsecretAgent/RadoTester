"""Rigid registration of a known point layout to its measured positions, in mm."""

import numpy as np

from radotester.transforms import FloatArray, frozen_array, make_transform

MIN_POINT_COUNT = 3

# Rank of a point set, taken relative to one of its points, that spans a plane;
# a set on one line has less.
PLANE_RANK = 2


def points_are_collinear(points_mm: FloatArray) -> bool:
    """Return whether the points, shape (n, 3) in mm, all lie on one line.

    Coinciding points count as collinear. The points are judged as the floats
    they are, to machine precision: a set that is a line only up to a larger
    rounding of its coordinates is not reported.
    """
    from_first_mm = points_mm - points_mm[0]
    return int(np.linalg.matrix_rank(from_first_mm)) < PLANE_RANK


def fit_rigid_transform(
    reference_mm: FloatArray, measured_mm: FloatArray
) -> FloatArray:
    """Return the least-squares rigid transform from reference to measured points.

    Parameters
    ----------
    reference_mm
        Known point layout in its own frame, shape (n, 3), mm.
    measured_mm
        The same points in the same order as measured in another frame,
        shape (n, 3), mm.

    Returns
    -------
    ``T_measured_reference``, shape (4, 4), mm: the proper rigid transform
    that minimises the summed squared distance between the transformed
    reference points and the measured ones.

    Raises
    ------
    ValueError
        If the arrays are not matching (n, 3) arrays, hold fewer than three
        points, or the reference points all lie on one line.
    """
    reference_mm = frozen_array(reference_mm, (-1, 3), "reference_mm")
    measured_mm = frozen_array(measured_mm, reference_mm.shape, "measured_mm")
    return fit_rigid_transforms(reference_mm, measured_mm)


def fit_rigid_transforms(
    reference_mm: FloatArray, measured_mm: FloatArray
) -> FloatArray:
    """Return the least-squares rigid transform of each measured set of points.

    Parameters
    ----------
    reference_mm
        Known point layout in its own frame, shape (n, 3), mm.
    measured_mm
        The same points in the same order, measured any number of times in
        another frame, shape (..., n, 3), mm.

    Returns
    -------
    ``T_measured_reference`` of each measurement, shape (..., 4, 4), mm: the
    proper rigid transform that minimises the summed squared distance between
    the transformed reference points and the points of that measurement.

    Raises
    ------
    ValueError
        If ``reference_mm`` is not an (n, 3) array, ``measured_mm`` does not
        end in the same two axes, a value is NaN or infinite, there are fewer
        than three points, or the reference points all lie on one line.
    """
    reference_mm = frozen_array(reference_mm, (-1, 3), "reference_mm")
    measured_mm = _measured_sets(measured_mm, reference_mm.shape)
    if len(reference_mm) < MIN_POINT_COUNT:
        raise ValueError(
            f"registration needs at least {MIN_POINT_COUNT} points, "
            f"got {len(reference_mm)}"
        )
    if points_are_collinear(reference_mm):
        raise ValueError("reference points must not all lie on one line")
    reference_centre_mm = reference_mm.mean(axis=0)
    measured_centre_mm = measured_mm.mean(axis=-2)
    rotation = _proper_rotation(
        (reference_mm - reference_centre_mm).T
        @ (measured_mm - measured_centre_mm[..., None, :])
    )
    return make_transform(rotation, measured_centre_mm - rotation @ reference_centre_mm)


def _measured_sets(
    measured_mm: FloatArray, layout_shape: tuple[int, ...]
) -> FloatArray:
    """Return measured point sets in mm as floats, checked to end in ``layout_shape``.

    Raises
    ------
    ValueError
        If the last two axes are not ``layout_shape``, or a value is NaN or
        infinite.
    """
    measured_mm = np.asarray(measured_mm, dtype=np.float64)
    if measured_mm.shape[-2:] != layout_shape:
        raise ValueError(
            f"measured_mm: expected shape (..., {layout_shape[0]}, 3), "
            f"got {measured_mm.shape}"
        )
    if not np.all(np.isfinite(measured_mm)):
        raise ValueError("measured_mm: every value must be finite")
    return measured_mm


def _proper_rotation(covariance: FloatArray) -> FloatArray:
    """Return the rotation closest to each 3x3 cross-covariance, never a reflection.

    ``covariance``, shape (..., 3, 3), is the sum over points of the outer
    product of a centred reference point with its centred measured point, in
    mm squared.
    """
    left, _, right_transposed = np.linalg.svd(covariance)
    left_transposed = np.swapaxes(left, -1, -2)
    right = np.swapaxes(right_transposed, -1, -2)
    flip = np.zeros_like(covariance)
    flip[..., 0, 0] = flip[..., 1, 1] = 1.0
    flip[..., 2, 2] = np.sign(np.linalg.det(right @ left_transposed))
    rotation: FloatArray = right @ flip @ left_transposed
    return rotation
