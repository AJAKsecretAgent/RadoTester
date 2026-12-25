"""Gamma index of two dose distributions on the same film. Lengths in mm.

The reference dose is the planned one and the evaluated dose the delivered
one. Doses are in any one unit; only their ratio to the reference maximum
enters.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates

from radotester.transforms import FloatArray

# A point passes when its gamma is at most one: the definition of the index.
GAMMA_LIMIT = 1.0

PERCENT = 100.0

FILM_DIMENSIONS = 2


@dataclass(frozen=True)
class GammaCriteria:
    """Acceptance criteria and numerical settings of a gamma comparison.

    Attributes
    ----------
    dose_fraction
        Dose difference criterion as a fraction of the reference maximum
        (global normalisation).
    distance_mm
        Distance-to-agreement criterion, mm.
    low_dose_threshold
        Fraction of the reference maximum below which a reference point is
        not evaluated.
    search_step_mm
        Step of the grid on which the evaluated dose is interpolated and
        searched, mm; the pixel size must be a whole multiple of it.

    Raises
    ------
    ValueError
        If a criterion or the step is not finite and positive, or the
        threshold is not a fraction of at least zero and below one.
    """

    dose_fraction: float
    distance_mm: float
    low_dose_threshold: float
    search_step_mm: float

    def __post_init__(self) -> None:
        """Check every value."""
        for name in ("dose_fraction", "distance_mm", "search_step_mm"):
            value = getattr(self, name)
            if not (np.isfinite(value) and value > 0.0):
                raise ValueError(f"{name}: must be finite and positive, got {value}")
        if not 0.0 <= self.low_dose_threshold < 1.0:
            raise ValueError(
                "low_dose_threshold: must be at least 0 and below 1, got "
                f"{self.low_dose_threshold}"
            )


def _refinement(pixel_mm: float, search_step_mm: float) -> int:
    """Return how many search steps make one pixel of side ``pixel_mm``.

    Raises
    ------
    ValueError
        If the pixel size is not a whole multiple of the search step.
    """
    ratio = pixel_mm / search_step_mm
    factor = round(ratio)
    if factor < 1 or not math.isclose(ratio, factor):
        raise ValueError(
            f"a pixel of {pixel_mm} mm is not a whole multiple of the search "
            f"step of {search_step_mm} mm"
        )
    return factor


def _refined(dose: FloatArray, factor: int) -> FloatArray:
    """Return ``dose`` interpolated linearly with ``factor`` steps per pixel.

    Element ``[factor * i, factor * j]`` of the result is ``dose[i, j]``.
    """
    rows, cols = dose.shape
    fine_rows = np.arange((rows - 1) * factor + 1) / factor
    fine_cols = np.arange((cols - 1) * factor + 1) / factor
    grid = np.meshgrid(fine_rows, fine_cols, indexing="ij")
    fine: FloatArray = map_coordinates(dose, grid, order=1, mode="nearest")
    return fine


def _search_offsets(reach: int, radius_steps: float) -> list[tuple[int, int]]:
    """Return the grid offsets, in steps, that lie within ``radius_steps``."""
    span = range(-reach, reach + 1)
    return [
        (row, col) for row in span for col in span if np.hypot(row, col) <= radius_steps
    ]


def gamma_index(
    reference: FloatArray,
    evaluated: FloatArray,
    pixel_mm: float,
    criteria: GammaCriteria,
) -> FloatArray:
    """Return the gamma index at every pixel of the reference dose.

    For each reference point, gamma is the smallest value, over the points of
    the evaluated dose, of the root of the squared distance over the distance
    criterion plus the squared dose difference over the dose criterion. The
    dose criterion is ``criteria.dose_fraction`` of the reference maximum.
    The evaluated dose is interpolated linearly on a grid of
    ``criteria.search_step_mm`` and searched within ``criteria.distance_mm``
    of the reference point, and not beyond the edge of the film.

    Parameters
    ----------
    reference, evaluated
        Planned and delivered dose on the same film, the same shape
        (rows, cols), pixels of side ``pixel_mm`` in mm.
    pixel_mm
        Side of one pixel, mm.
    criteria
        Acceptance criteria and the search step.

    Returns
    -------
    Gamma, shape (rows, cols), without unit; NaN where the reference dose is
    below the low-dose threshold. The search stops at the distance criterion
    and tries only the points of the search grid, so a value above one says
    that no point tried agrees, not how far the true gamma lies above one.
    Nor is the true gamma always above one where the value is: between two
    points of the grid, in a steep dose gradient, a point that agrees can be
    missed. Near the distance criterion the passing rate is therefore
    biased low: a smooth film shifted rigidly by a little less than the
    distance criterion, where every point truly passes, does not pass at
    every point here.

    Raises
    ------
    ValueError
        If the doses are not two-dimensional and of one shape, the reference
        maximum is not positive, or the pixel size is not a whole multiple of
        the search step.
    """
    if reference.ndim != FILM_DIMENSIONS or reference.shape != evaluated.shape:
        raise ValueError(
            "expected two films of one shape (rows, cols), got "
            f"{reference.shape} and {evaluated.shape}"
        )
    reference_max = float(np.max(reference))
    if not reference_max > 0.0:
        raise ValueError("the reference dose has no positive maximum")
    factor = _refinement(pixel_mm, criteria.search_step_mm)
    radius_steps = criteria.distance_mm / criteria.search_step_mm
    reach = math.ceil(radius_steps)
    fine = np.pad(_refined(evaluated, factor), reach, constant_values=np.inf)
    rows, cols = (factor * (count - 1) + 1 for count in reference.shape)
    dose_criterion = criteria.dose_fraction * reference_max
    squared = np.full(reference.shape, np.inf)
    for row, col in _search_offsets(reach, radius_steps):
        start_row, start_col = reach + row, reach + col
        found = fine[
            start_row : start_row + rows : factor, start_col : start_col + cols : factor
        ]
        distance = np.hypot(row, col) / radius_steps
        candidate = distance**2 + ((found - reference) / dose_criterion) ** 2
        squared = np.minimum(squared, candidate)
    gamma: FloatArray = np.sqrt(squared)
    gamma[reference < criteria.low_dose_threshold * reference_max] = np.nan
    return gamma


def gamma_pass_percent(gammas: Sequence[FloatArray]) -> float:
    """Return the percentage of evaluated points with gamma at most one.

    Parameters
    ----------
    gammas
        Gamma of one or more films, as ``gamma_index`` returns them; NaN marks
        a point that is not evaluated. The films are pooled: every evaluated
        point counts once.

    Raises
    ------
    ValueError
        If no point is evaluated.
    """
    pooled = np.concatenate([np.ravel(gamma) for gamma in gammas])
    evaluated = pooled[~np.isnan(pooled)]
    if evaluated.size == 0:
        raise ValueError("no point lies above the low-dose threshold")
    return float(PERCENT * np.mean(evaluated <= GAMMA_LIMIT))
