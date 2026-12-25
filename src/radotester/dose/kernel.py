"""Dose of a set of beams at points in the phantom. Lengths in mm.

Each beam is given by ``T_target_source``, the pose of its source frame in the
target frame: origin at the radiation source, +z along the beam axis. The dose
is in the unit of the beam weights: a beam of weight one gives a dose of one
on its axis at the reference distance when nothing attenuates it.
"""

import numpy as np
from scipy.special import erfc

from radotester.dose.model import BeamModel
from radotester.transforms import FloatArray

X_AXIS, Y_AXIS, Z_AXIS = range(3)


def _source_coordinate(
    T_target_source: FloatArray, points_mm: FloatArray, axis: int
) -> FloatArray:
    """Return one source-frame coordinate of every point for every beam, mm.

    The result has shape (n_points, n_beams).
    """
    direction = T_target_source[:, :3, axis]
    coordinate: FloatArray = points_mm @ direction.T
    coordinate -= np.einsum("ni,ni->n", direction, T_target_source[:, :3, 3])
    return coordinate


def _require_geometry(
    beam: BeamModel, T_target_source: FloatArray, points_mm: FloatArray
) -> None:
    """Raise unless the phantom holds every point and lies ahead of every source.

    Raises
    ------
    ValueError
        If the arrays are not of shape (n, 4, 4) and (m, 3), a point lies
        outside the phantom, or part of the phantom lies behind a source.
    """
    if T_target_source.shape[1:] != (4, 4) or points_mm.shape[1:] != (3,):
        raise ValueError(
            "expected poses of shape (n, 4, 4) and points of shape (m, 3), got "
            f"{T_target_source.shape} and {points_mm.shape}"
        )
    radius_mm = beam.phantom_radius_mm
    if np.any(np.einsum("mi,mi->m", points_mm, points_mm) > radius_mm**2):
        raise ValueError(f"a point lies outside the phantom of radius {radius_mm} mm")
    centre_depth_mm = -np.einsum(
        "ni,ni->n", T_target_source[:, :3, Z_AXIS], T_target_source[:, :3, 3]
    )
    if np.any(centre_depth_mm <= radius_mm):
        raise ValueError("the whole phantom must lie ahead of every source")


def _attenuation(
    beam: BeamModel,
    source_mm: FloatArray,
    points_mm: FloatArray,
    path_mm: FloatArray,
) -> FloatArray:
    """Return the attenuation of every beam at every point, (n_points, n_beams).

    ``path_mm`` is the distance from each source to each point, same shape.
    The depth is the part of that straight path inside the phantom.
    """
    point_sq = np.einsum("mi,mi->m", points_mm, points_mm)[:, np.newaxis]
    along_mm = points_mm @ source_mm.T
    np.subtract(point_sq, along_mm, out=along_mm)
    along_mm /= path_mm
    depth_mm = along_mm * along_mm
    depth_mm += beam.phantom_radius_mm**2 - point_sq
    np.sqrt(depth_mm, out=depth_mm)
    depth_mm += along_mm
    depth_mm *= -beam.attenuation_per_mm
    return np.exp(depth_mm, out=depth_mm)


def _beam_doses(
    beam: BeamModel, T_target_source: FloatArray, points_mm: FloatArray
) -> FloatArray:
    """Return twice the dose of every beam of unit weight, (n_points, n_beams)."""
    axial_mm = _source_coordinate(T_target_source, points_mm, Z_AXIS)
    radial_sq = _source_coordinate(T_target_source, points_mm, X_AXIS)
    radial_sq *= radial_sq
    lateral_sq = _source_coordinate(T_target_source, points_mm, Y_AXIS)
    lateral_sq *= lateral_sq
    radial_sq += lateral_sq
    path_mm = np.multiply(axial_mm, axial_mm, out=lateral_sq)
    path_mm += radial_sq
    np.sqrt(path_mm, out=path_mm)
    attenuation = _attenuation(beam, T_target_source[:, :3, 3], points_mm, path_mm)
    scale = np.divide(beam.reference_distance_mm, axial_mm, out=axial_mm)
    edge = np.sqrt(radial_sq, out=radial_sq)
    edge *= scale
    edge -= beam.field_radius_mm
    edge /= np.sqrt(2.0) * beam.penumbra_sigma_mm
    doses: FloatArray = erfc(edge, out=edge)
    scale *= scale
    doses *= scale
    doses *= attenuation
    return doses


def dose_at_points(
    beam: BeamModel,
    T_target_source: FloatArray,
    weights: FloatArray,
    points_mm: FloatArray,
) -> FloatArray:
    """Return the dose of a set of beams at points in the phantom.

    A beam gives its weight, times a radial profile that is one on the axis
    and one half at the field radius, times the inverse square of the
    distance from the source along the axis relative to the reference
    distance, times the exponential attenuation over the depth of the point
    in the phantom. The field radius and the width of its edge grow in
    proportion to the distance from the source; the depth is the length
    inside the phantom of the straight line from the source to the point.

    Parameters
    ----------
    beam
        The beam and the phantom.
    T_target_source
        Pose of each beam's source frame in the target frame, shape
        (n, 4, 4), mm.
    weights
        Weight of each beam, shape (n,).
    points_mm
        Points in the target frame, shape (m, 3).

    Returns
    -------
    The dose at each point summed over the beams, shape (m,).

    Raises
    ------
    ValueError
        If a shape is wrong, a point lies outside the phantom, or part of the
        phantom lies behind the plane through a source at right angles to its
        beam axis.
    """
    _require_geometry(beam, T_target_source, points_mm)
    if weights.shape != T_target_source.shape[:1]:
        raise ValueError(
            f"expected one weight per beam, got {weights.shape} for "
            f"{T_target_source.shape[0]} beams"
        )
    dose: FloatArray = _beam_doses(beam, T_target_source, points_mm) @ (weights / 2.0)
    return dose
