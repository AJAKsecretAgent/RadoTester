"""Noise-free geometry of target localisation: fiducial images and the pose they fix."""

from collections.abc import Sequence

import numpy as np

from radotester.imaging.model import ImagingModel, PinholeCamera
from radotester.imaging.projection import project_points
from radotester.imaging.registration import fit_rigid_transforms
from radotester.imaging.triangulation import triangulate
from radotester.transforms import FloatArray


def image_points(
    cameras: Sequence[PinholeCamera], points_room_mm: FloatArray
) -> FloatArray:
    """Return the detector coordinates in px of room points in every camera.

    ``points_room_mm`` has shape (n_points, 3), mm; the result has shape
    (n_cameras, n_points, 2), in the order of ``cameras``. The coordinates are
    not clipped to the detector areas.
    """
    return np.stack([project_points(camera, points_room_mm) for camera in cameras])


def estimate_target_pose(model: ImagingModel, pixels_px: FloatArray) -> FloatArray:
    """Return the target pose that the images of the fiducials determine.

    The images are triangulated with the cameras of ``model`` and its fiducial
    layout is registered to the triangulated points, once per acquisition.

    Parameters
    ----------
    model
        The imaging system as the localisation software assumes it to be.
    pixels_px
        Detector coordinates of each fiducial in each camera, in px, shape
        (..., n_cameras, n_fiducials, 2), in the order of ``model``; leading
        axes count acquisitions.

    Returns
    -------
    The estimated ``T_room_target`` of each acquisition, shape (..., 4, 4), mm.
    """
    *batch_shape, camera_count, fiducial_count, _ = pixels_px.shape
    acquisitions_px = pixels_px.reshape(-1, camera_count, fiducial_count, 2)
    stacked_px = np.moveaxis(acquisitions_px, 0, 1).reshape(camera_count, -1, 2)
    points_mm = triangulate(model.cameras, stacked_px)
    return fit_rigid_transforms(
        model.fiducials_mm, points_mm.reshape(*batch_shape, fiducial_count, 3)
    )
