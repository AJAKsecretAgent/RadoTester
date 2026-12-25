"""State of the machine: every deviation from the nominal installation at once."""

from dataclasses import dataclass
from typing import Self

from radotester.errors.imaging import ImagingError
from radotester.errors.kinematic import KinematicError


@dataclass(frozen=True, eq=False)
class MachineState:
    """How the real machine differs from the nominal one (mm, rad, px).

    Attributes
    ----------
    arm
        Deviation of the arm from its nominal parameter table as it is now.
    arm_at_calibration
        Deviation of the arm when the path was last calibrated, or ``None``
        when the path was never calibrated. Path calibration is done with the
        alignment laser, which lies along the nominal tool z axis of the real
        arm: the tool offset and the tool tilt of this error are not seen by
        it and leave no trace in the calibration.
    imaging
        Deviation of the imaging and registration chain from the assumed one.
    """

    arm: KinematicError
    arm_at_calibration: KinematicError | None
    imaging: ImagingError

    @classmethod
    def nominal(cls, camera_count: int) -> Self:
        """Return the error-free state of a machine with ``camera_count`` cameras.

        The path counts as calibrated on a perfect arm.
        """
        perfect_arm = KinematicError.none()
        return cls(perfect_arm, perfect_arm, ImagingError.none(camera_count))
