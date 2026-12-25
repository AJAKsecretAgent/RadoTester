"""Path calibration: a per-node correction that removes the calibrated error."""

from dataclasses import dataclass

from radotester.errors.kinematic import KinematicError, kinematic_pose_error
from radotester.kinematics.model import RobotModel
from radotester.kinematics.pose_error import BeamPoseError, pose_error_difference
from radotester.transforms import FloatArray


@dataclass(frozen=True, eq=False)
class PathCalibration:
    """Per-node pose correction recorded when the path was calibrated.

    Attributes
    ----------
    measured
        Beam-axis pose error observed at each node at calibration time
        (mm, rad). The controller offsets each node by its negative.
    """

    measured: BeamPoseError


def calibrate_path(
    model: RobotModel, error_at_calibration: KinematicError, joints_rad: FloatArray
) -> PathCalibration:
    """Record the pose error of each node for an arm in the given state.

    Parameters
    ----------
    model
        Nominal arm.
    error_at_calibration
        Deviation of the real arm from ``model`` when calibration was run.
    joints_rad
        Commanded joint angles of the nodes in rad, shape (n, 6).
    """
    return PathCalibration(
        kinematic_pose_error(model, error_at_calibration, joints_rad)
    )


def residual_pose_error(
    current: BeamPoseError, calibration: PathCalibration | None
) -> BeamPoseError:
    """Return the pose error left at each node after path calibration.

    The correction is applied to first order in the error size. That holds for
    millimetre and milliradian deviations at well-conditioned postures; it
    degrades where a node is planned at full extension of the arm or on a joint
    limit. Without a calibration the current error is returned unchanged.
    """
    if calibration is None:
        return current
    return pose_error_difference(current, calibration.measured)
