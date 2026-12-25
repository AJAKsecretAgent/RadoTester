"""Triangulation of points seen by several pinhole cameras. Lengths in mm."""

from collections.abc import Sequence

import numpy as np

from radotester.imaging.model import MIN_CAMERA_COUNT, PinholeCamera
from radotester.imaging.projection import pixel_rays
from radotester.transforms import FloatArray, frozen_array


def triangulate(cameras: Sequence[PinholeCamera], pixels_px: FloatArray) -> FloatArray:
    """Return the room points closest, in least squares, to the rays of all cameras.

    Parameters
    ----------
    cameras
        At least two cameras.
    pixels_px
        Detector coordinates of each point in each camera, in px, shape
        (n_cameras, n_points, 2), in the order of ``cameras``.

    Returns
    -------
    Points in the room frame, shape (n_points, 3), mm. Each minimises the
    summed squared distance to its rays, one from every camera.

    Raises
    ------
    ValueError
        If there are fewer than two cameras, ``pixels_px`` does not hold one
        row of detector coordinates per camera, or the rays of a point are all
        parallel to machine precision and so do not determine it: cameras that
        share an X-ray source, or a point on the line through every source.
    """
    if len(cameras) < MIN_CAMERA_COUNT:
        raise ValueError(
            f"triangulation needs at least {MIN_CAMERA_COUNT} cameras, "
            f"got {len(cameras)}"
        )
    pixels_px = frozen_array(pixels_px, (len(cameras), -1, 2), "pixels_px")
    source_mm = np.stack([camera.T_room_camera[:3, 3] for camera in cameras])
    direction = np.stack(
        [
            pixel_rays(camera, pixels)
            for camera, pixels in zip(cameras, pixels_px, strict=True)
        ]
    )
    # Each ray constrains a point only across its direction: the projector
    # (identity minus the outer product of the direction) removes the rest.
    across = np.eye(3) - direction[..., :, None] * direction[..., None, :]
    normal_matrix = across.sum(axis=0)
    rank = np.linalg.matrix_rank(normal_matrix, hermitian=True)
    if np.any(rank < normal_matrix.shape[-1]):
        raise ValueError("the rays of a point are parallel and do not determine it")
    moment_mm = np.einsum("cpij,cj->pi", across, source_mm)
    points_mm: FloatArray = np.linalg.solve(normal_matrix, moment_mm[..., None])[..., 0]
    return points_mm
