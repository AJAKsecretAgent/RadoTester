"""Result of one QA test: what was measured, the limit applied and the verdict."""

from dataclasses import dataclass
from enum import StrEnum


class QATest(StrEnum):
    """The QA tests modelled, in the order in which the suite runs them."""

    BALL_TARGET = "ball_target"
    END_TO_END = "end_to_end"
    LASER_COINCIDENCE = "laser_coincidence"
    PATH_VERIFICATION = "path_verification"
    DELIVERY_QA = "delivery_qa"


@dataclass(frozen=True)
class QAResult:
    """Outcome of one QA test on one state of the machine.

    Attributes
    ----------
    test
        Which test was run.
    value
        The measured value, in ``unit``. For the path verification it is the
        largest miss of a node.
    unit
        Unit of ``value`` and of ``tolerance``: ``"mm"``, or ``"%"`` for the
        passing rate of the delivery QA.
    tolerance
        The acceptable limit applied to ``value``, in ``unit``. A length
        passes strictly below its limit; the passing rate passes strictly
        above its limit.
    passed
        Whether the test is within its acceptable level.
    within_preferred
        Whether the test is also within its preferred level; ``None`` for a
        test that has one level only.
    rms_mm
        Root mean square of the node misses, mm; path verification only,
        otherwise ``None``.
    rms_tolerance_mm
        The acceptable limit applied to ``rms_mm``, mm; path verification
        only, otherwise ``None``.
    """

    test: QATest
    value: float
    unit: str
    tolerance: float
    passed: bool
    within_preferred: bool | None = None
    rms_mm: float | None = None
    rms_tolerance_mm: float | None = None
