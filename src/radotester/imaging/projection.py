"""Pinhole projection between room points (mm) and detector coordinates (px).

Detector coordinates (u, v) are continuous, with pixel centres at integer
values; u runs along camera +x and v along camera +y.
"""

from collections.abc import Sequence

import numpy as np

from radotester.imaging.model import PinholeCamera
from radotester.transforms import (
    BoolArray,
    FloatArray,
    invert_transform,
    transform_points,
)

# Pixel centres sit at integer detector coordinates, so the outer edge of the
# first and of the last pixel of a row or column lies half a pixel beyond its
# centre.
PIXEL_CENTRE_TO_EDGE_PX = 0.5


def project_points(camera: PinholeCamera, points_room_mm: FloatArray) -> FloatArray:
    """Return the detector coordinates in px at which a camera sees room points.

    Parameters
    ----------
    camera
        The imager.
    points_room_mm
        Points in the room frame, shape (..., 3), mm.

    Returns
    -------
    Detector coordinates (u, v), shape (..., 2), px. They are not clipped to
    the detector area.

    Raises
    ------
    ValueError
        If a point does not lie in front of the X-ray source.
    """
    points_camera_mm = transform_points(
        invert_transform(camera.T_room_camera), points_room_mm
    )
    depth_mm = points_camera_mm[..., 2:]
    if np.any(depth_mm <= 0.0):
        raise ValueError("every point must lie in front of the X-ray source")
    focal_length_px = camera.source_to_detector_mm / camera.pixel_pitch_mm
    pixels_px: FloatArray = (
        camera.principal_point_px
        + focal_length_px * points_camera_mm[..., :2] / depth_mm
    )
    return pixels_px


def on_detector(camera: PinholeCamera, pixels_px: FloatArray) -> BoolArray:
    """Return which detector coordinates lie on the detector of a camera.

    Parameters
    ----------
    camera
        The imager.
    pixels_px
        Detector coordinates (u, v), shape (..., 2), px.

    Returns
    -------
    One flag per coordinate pair, shape (...). A detector of N columns and M
    rows spans u from -0.5 to N - 0.5 px and v from -0.5 to M - 0.5 px, its
    edges included.
    """
    last_px = np.array(camera.detector_size_px) - PIXEL_CENTRE_TO_EDGE_PX
    inside: BoolArray = np.all(
        (pixels_px >= -PIXEL_CENTRE_TO_EDGE_PX) & (pixels_px <= last_px), axis=-1
    )
    return inside


def pixel_rays(camera: PinholeCamera, pixels_px: FloatArray) -> FloatArray:
    """Return the room-frame directions of the rays through detector coordinates.

    Parameters
    ----------
    camera
        The imager.
    pixels_px
        Detector coordinates (u, v), shape (..., 2), px.

    Returns
    -------
    Unit vectors in the room frame, shape (..., 3), each pointing from the
    X-ray source to the given place on the detector.
    """
    on_detector_mm = (pixels_px - camera.principal_point_px) * camera.pixel_pitch_mm
    depth_mm = np.full((*on_detector_mm.shape[:-1], 1), camera.source_to_detector_mm)
    ray_camera_mm = np.concatenate([on_detector_mm, depth_mm], axis=-1)
    ray_room_mm = ray_camera_mm @ camera.T_room_camera[:3, :3].T
    direction: FloatArray = ray_room_mm / np.linalg.norm(
        ray_room_mm, axis=-1, keepdims=True
    )
    return direction


def source_directions(
    cameras: Sequence[PinholeCamera], point_mm: FloatArray
) -> FloatArray:
    """Return the unit vectors from a room point toward each X-ray source.

    Parameters
    ----------
    cameras
        The imagers.
    point_mm
        A point in the room frame, shape (3,), mm.

    Returns
    -------
    Unit vectors in the room frame, shape (n_cameras, 3), in the order of
    ``cameras``.

    Raises
    ------
    ValueError
        If an X-ray source coincides with the point.
    """
    source_mm = np.stack([camera.T_room_camera[:3, 3] for camera in cameras])
    offset_mm = source_mm - point_mm
    distance_mm = np.linalg.norm(offset_mm, axis=-1, keepdims=True)
    if np.any(distance_mm == 0.0):
        raise ValueError("an X-ray source coincides with the point")
    direction: FloatArray = offset_mm / distance_mm
    return direction
