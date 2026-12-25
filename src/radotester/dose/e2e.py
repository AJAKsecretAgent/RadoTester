"""End-to-end targeting metric: where the delivered dose lies and how blurred it is.

Lengths in mm, in the ``target`` frame, which is fixed in the phantom.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from radotester.dose.film import isodose_centroid_mm, penumbra_width_mm
from radotester.dose.model import E2EMetric, FilmPlane
from radotester.transforms import FloatArray, freeze_fields

SPACE_DIMENSIONS = 3


@dataclass(frozen=True, eq=False)
class E2EResult:
    """Result of one end-to-end test.

    Attributes
    ----------
    offset_mm
        Displacement of the delivered dose from the planned dose in the
        target frame, shape (3,).
    penumbra_mm
        Blur of the delivered films: the distance between the two penumbra
        levels, averaged over the films.
    """

    offset_mm: FloatArray
    penumbra_mm: float

    def __post_init__(self) -> None:
        """Freeze the offset and check its shape."""
        freeze_fields(self, {"offset_mm": (SPACE_DIMENSIONS,)})

    @property
    def total_mm(self) -> float:
        """Length of the offset vector, mm."""
        return float(np.linalg.norm(self.offset_mm))


def measure_e2e(
    films: Sequence[FilmPlane],
    planned: Sequence[FloatArray],
    delivered: Sequence[FloatArray],
    metric: E2EMetric,
) -> E2EResult:
    """Return the offset and the blur of a delivered dose, read from its films.

    On each film the offset is the centroid of the delivered dose above the
    isodose level minus the centroid of the planned dose, both computed the
    same way. The offset in three dimensions is the least-squares fit to the
    film offsets through the film axes: for films along the axes of the
    target frame, an axis seen by one film is taken from that film and an
    axis seen by several is their mean.

    The reference is the centroid of the planned dose and not the geometric
    target centre, because the beams come from one side of the target only
    and are attenuated on their way in: the planned dose is therefore not
    exactly centred on the target centre, and the plan's own centroid on each
    film is where a delivery free of error lands.

    Parameters
    ----------
    films
        The films, which together must span all three axes.
    planned, delivered
        Planned and delivered dose on each film, shape (rows, cols) each, in
        the order of ``films``.
    metric
        Isodose level of the centroid, the two penumbra levels and the step
        of the profiles on which they are located.

    Raises
    ------
    ValueError
        If the sequences differ in length, the films do not span three
        dimensions, an isodose region touches the edge of its film, or a
        penumbra level is not crossed inside a film.
    """
    offsets_mm = []
    widths_mm = []
    for film, plan, dose in zip(films, planned, delivered, strict=True):
        centre_mm = isodose_centroid_mm(film, dose, metric.isodose_level)
        offsets_mm.append(
            centre_mm - isodose_centroid_mm(film, plan, metric.isodose_level)
        )
        widths_mm.append(
            penumbra_width_mm(
                film, dose, centre_mm, metric.penumbra_levels, metric.profile_step_px
            )
        )
    axes = np.concatenate([[film.u_axis, film.v_axis] for film in films])
    offset_mm, _, rank, _ = np.linalg.lstsq(axes, np.concatenate(offsets_mm))
    if rank < SPACE_DIMENSIONS:
        raise ValueError("the films do not span three dimensions")
    return E2EResult(offset_mm, float(np.mean(widths_mm)))
