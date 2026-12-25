"""Dose in the volume of the ball target. Lengths in mm, target frame."""

import numpy as np

from radotester.dose.kernel import dose_at_points
from radotester.dose.model import BeamModel, TargetBall
from radotester.transforms import FloatArray


def ball_points(ball: TargetBall) -> FloatArray:
    """Return the voxel centres of the ball target in the target frame, mm.

    The centres lie at whole multiples of the voxel size from the target
    centre; those within the ball radius are returned, shape (n, 3).
    """
    half_count = int(ball.radius_mm / ball.voxel_mm)
    centres_mm = ball.voxel_mm * np.arange(-half_count, half_count + 1)
    grid_mm = np.stack(
        np.meshgrid(centres_mm, centres_mm, centres_mm, indexing="ij"), axis=-1
    )
    grid_mm = grid_mm.reshape(-1, 3)
    points_mm: FloatArray = grid_mm[np.linalg.norm(grid_mm, axis=1) <= ball.radius_mm]
    return points_mm


def target_coverage(
    beam: BeamModel,
    T_target_source: FloatArray,
    weights: FloatArray,
    ball: TargetBall,
    threshold: float,
) -> float:
    """Return the fraction of the ball target that receives a dose.

    Parameters
    ----------
    beam
        The beam and the phantom.
    T_target_source
        Pose of each beam's source frame in the target frame, shape
        (n, 4, 4), mm.
    weights
        Weight of each beam, shape (n,).
    ball
        The ball target and its voxel size.
    threshold
        Absolute dose, in the unit of the weights, that a voxel must reach.

    Returns
    -------
    The fraction, between 0 and 1, of the voxels of the ball whose dose is at
    least ``threshold``.
    """
    dose = dose_at_points(beam, T_target_source, weights, ball_points(ball))
    return float(np.mean(dose >= threshold))
