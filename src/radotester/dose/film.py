"""Virtual films: dose on a plane through the target, its centre and its blur.

Lengths in mm. A film dose is an array of shape (rows, cols): the row index
runs along the film's v axis and the column index along its u axis, both
ascending, so ``dose[i, j]`` is the dose at film coordinates
``(u, v) = (centres[j], centres[i])`` with ``centres = film.pixel_centres_mm``.
"""

from typing import Final

import numpy as np
from scipy.ndimage import map_coordinates

from radotester.dose.kernel import dose_at_points
from radotester.dose.model import BeamModel, FilmPlane
from radotester.transforms import FloatArray

# Row and column step of the four half-lines along which the blur is measured:
# toward +u, -u, +v and -v.
HALF_LINE_STEPS = ((0, 1), (0, -1), (1, 0), (-1, 0))

# Order of the spline through the pixel values from which the dose between
# pixel centres is read for the blur: cubic. Straight lines between pixels
# flatten an edge that is two to three pixels wide, by an amount that depends
# on where the half-lines start inside a pixel.
PROFILE_SPLINE_ORDER: Final = 3


def film_points(film: FilmPlane) -> FloatArray:
    """Return the pixel centres of a film in the target frame, mm.

    The result has shape (rows, cols, 3); rows run along the film's v axis
    and columns along its u axis.
    """
    centres_mm = film.pixel_centres_mm
    points_mm: FloatArray = (
        centres_mm[:, np.newaxis, np.newaxis] * film.v_axis
        + centres_mm[np.newaxis, :, np.newaxis] * film.u_axis
    )
    return points_mm


def film_dose(
    beam: BeamModel,
    T_target_source: FloatArray,
    weights: FloatArray,
    film: FilmPlane,
) -> FloatArray:
    """Return the dose of a set of beams on a film, shape (rows, cols).

    ``T_target_source``, shape (n, 4, 4) in mm, is the pose of each beam's
    source frame in the target frame and ``weights``, shape (n,), the weight
    of each beam. Rows run along the film's v axis and columns along u.
    """
    points_mm = film_points(film)
    dose = dose_at_points(beam, T_target_source, weights, points_mm.reshape(-1, 3))
    return dose.reshape(points_mm.shape[:2])


def _require_film_shape(film: FilmPlane, dose: FloatArray) -> None:
    """Raise ``ValueError`` unless ``dose`` holds one positive maximum on ``film``."""
    count = film.pixel_centres_mm.size
    if dose.shape != (count, count):
        raise ValueError(
            f"film {film.name}: expected a dose of shape {(count, count)}, "
            f"got {dose.shape}"
        )
    if not np.max(dose) > 0.0:
        raise ValueError(f"film {film.name}: the film holds no dose")


def isodose_centroid_mm(film: FilmPlane, dose: FloatArray, level: float) -> FloatArray:
    """Return the centre of the dose above an isodose level, film (u, v) in mm.

    The centre is the centroid of the dose in excess of ``level`` times the
    film's maximum, over the region where the dose exceeds that threshold.
    The excess is the weight, and not a plain count of the pixels of the
    region, because it falls to zero continuously at the isodose line: a shift
    of the dose by a fraction of a pixel then moves the centroid by that
    fraction, where a count of pixels would move in steps. The threshold is a
    fraction of the maximum of the whole film, so that maximum must lie in
    the region being measured.

    Parameters
    ----------
    film
        The film the dose was taken on.
    dose
        Dose on the film, shape (rows, cols), rows along v and columns along u.
    level
        Isodose level as a fraction of the maximum of ``dose``.

    Returns
    -------
    The centroid ``(u, v)``, shape (2,).

    Raises
    ------
    ValueError
        If ``dose`` does not match the film, holds no dose, or the region
        above the level touches the edge of the film.
    """
    _require_film_shape(film, dose)
    excess = np.maximum(dose - level * np.max(dose), 0.0)
    edge = np.concatenate([excess[0], excess[-1], excess[:, 0], excess[:, -1]])
    if np.any(edge > 0.0):
        raise ValueError(
            f"film {film.name}: the region above the {level} level touches the "
            "edge of the film"
        )
    centres_mm = film.pixel_centres_mm
    moments = np.array(
        [excess.sum(axis=0) @ centres_mm, excess.sum(axis=1) @ centres_mm]
    )
    centroid_mm: FloatArray = moments / excess.sum()
    return centroid_mm


def _half_line_profile(
    film: FilmPlane,
    dose: FloatArray,
    centre_mm: FloatArray,
    direction: tuple[int, int],
    step_px: float,
) -> FloatArray:
    """Return the dose sampled along a half-line that leaves ``centre_mm``.

    ``direction`` is the row and column step of the half-line. The samples
    lie ``step_px`` pixels apart, from the centre to the last one still on
    the film, and are read from a cubic spline through the pixel values.
    """
    step = np.array(direction)
    start_px = (np.asarray(centre_mm)[::-1] + film.half_width_mm) / film.pixel_mm
    along_px = start_px @ np.abs(step)
    room_px = dose.shape[0] - 1 - along_px if step.sum() > 0 else along_px
    reach_px = step_px * np.arange(int(room_px / step_px) + 1)
    profile: FloatArray = map_coordinates(
        dose,
        start_px[:, np.newaxis] + step[:, np.newaxis] * reach_px,
        order=PROFILE_SPLINE_ORDER,
        mode="nearest",
    )
    return profile


def _level_span(profile: FloatArray, upper: float, lower: float) -> float:
    """Return the distance, in samples, between two dose levels of a profile.

    The distance runs from the outermost crossing of ``upper`` to the first
    crossing of ``lower`` beyond it, each located by linear interpolation
    between two neighbouring samples.

    Raises
    ------
    ValueError
        If either level is not crossed.
    """
    above = np.flatnonzero(profile >= upper)
    below = np.flatnonzero(profile < lower)
    if above.size == 0:
        raise ValueError("the upper level is not reached")
    outer = int(above[-1])
    below = below[below > outer]
    if below.size == 0:
        raise ValueError("the lower level is not crossed inside the film")
    first = int(below[0])
    upper_at = outer + (profile[outer] - upper) / (profile[outer] - profile[outer + 1])
    lower_at = first - (lower - profile[first]) / (profile[first - 1] - profile[first])
    return float(lower_at - upper_at)


def penumbra_width_mm(
    film: FilmPlane,
    dose: FloatArray,
    centre_mm: FloatArray,
    levels: tuple[float, float],
    step_px: float,
) -> float:
    """Return the blur of a film: the mean distance between two dose levels, mm.

    The distance is measured along the four half-lines that leave
    ``centre_mm`` toward +u, -u, +v and -v, from the outermost crossing of the
    upper level to the first crossing of the lower level beyond it, and
    averaged over the four. Along each half-line the dose is sampled every
    ``step_px`` pixels from a cubic spline through the pixel values, so the
    result does not depend on where ``centre_mm`` falls inside a pixel. The
    levels are fractions of the maximum of the whole film, so that maximum
    must lie in the region being measured.

    Parameters
    ----------
    film
        The film the dose was taken on.
    dose
        Dose on the film, shape (rows, cols), rows along v and columns along u.
    centre_mm
        Film coordinates (u, v) of the point the half-lines leave, shape (2,).
    levels
        Upper and lower level, as fractions of the maximum of ``dose``.
    step_px
        Distance between two samples of a half-line, in pixels of the film.

    Raises
    ------
    ValueError
        If ``dose`` does not match the film, holds no dose, ``centre_mm`` is
        off the film, or a level is not crossed inside the film along one of
        the half-lines.
    """
    _require_film_shape(film, dose)
    if np.any(np.abs(centre_mm) > film.half_width_mm):
        raise ValueError(f"film {film.name}: the centre {centre_mm} is off the film")
    upper, lower = (level * np.max(dose) for level in levels)
    try:
        spans = [
            _level_span(
                _half_line_profile(film, dose, centre_mm, direction, step_px),
                upper,
                lower,
            )
            for direction in HALF_LINE_STEPS
        ]
    except ValueError as error:
        raise ValueError(f"film {film.name}: {error}") from error
    return float(film.pixel_mm * step_px * np.mean(spans))
