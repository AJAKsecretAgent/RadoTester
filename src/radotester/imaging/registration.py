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
    if len(reference_mm) < MIN_POINT_COUNT:
        raise ValueError(
            f"registration needs at least {MIN_POINT_COUNT} points, "
            f"got {len(reference_mm)}"
        )
    if points_are_collinear(reference_mm):
        raise ValueError("reference points must not all lie on one line")
    reference_centre_mm = reference_mm.mean(axis=0)
    measured_centre_mm = measured_mm.mean(axis=0)
    rotation = _proper_rotation(
        (reference_mm - reference_centre_mm).T @ (measured_mm - measured_centre_mm)
    )
    return make_transform(rotation, measured_centre_mm - rotation @ reference_centre_mm)


def _proper_rotation(covariance: FloatArray) -> FloatArray:
    """Return the rotation closest to a 3x3 cross-covariance, never a reflection.

    ``covariance`` is the sum over points of the outer product of a centred
    reference point with its centred measured point, in mm squared.
    """
    left, _, right_transposed = np.linalg.svd(covariance)
    handedness = np.sign(np.linalg.det(right_transposed.T @ left.T))
    rotation: FloatArray = right_transposed.T @ np.diag([1.0, 1.0, handedness]) @ left.T
    return rotation
