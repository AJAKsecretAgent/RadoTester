"""Beam-axis pose error: displacement of tool poses from their nominal values."""

from dataclasses import dataclass

import numpy as np

from radotester.transforms import (
    FloatArray,
    freeze_fields,
    make_transform,
    rotation_from_vector,
    rotation_vector,
)


@dataclass(frozen=True, eq=False)
class BeamPoseError:
    """Rigid displacement of each tool pose away from its nominal pose.

    Attributes
    ----------
    translation_mm
        Actual minus nominal source position in the room frame, shape (..., 3).
    rotation_rad
        Axis-angle vector in the room frame of the rotation that takes the
        nominal tool orientation to the actual one, shape (..., 3).
    """

    translation_mm: FloatArray
    rotation_rad: FloatArray

    def __post_init__(self) -> None:
        """Freeze both arrays and check that they are matching 3-vectors."""
        batch = np.shape(self.translation_mm)[:-1]
        freeze_fields(
            self, dict.fromkeys(("translation_mm", "rotation_rad"), (*batch, 3))
        )


def beam_pose_error(
    T_room_tool_nominal: FloatArray, T_room_tool_actual: FloatArray
) -> BeamPoseError:
    """Return the displacement from nominal to actual tool poses, (..., 4, 4) in mm."""
    translation_mm = T_room_tool_actual[..., :3, 3] - T_room_tool_nominal[..., :3, 3]
    rotation = T_room_tool_actual[..., :3, :3] @ np.swapaxes(
        T_room_tool_nominal[..., :3, :3], -1, -2
    )
    return BeamPoseError(translation_mm, rotation_vector(rotation))


def apply_pose_error(
    T_room_tool_nominal: FloatArray, error: BeamPoseError
) -> FloatArray:
    """Return the tool poses, (..., 4, 4) in mm, displaced from nominal by ``error``."""
    rotation = (
        rotation_from_vector(error.rotation_rad) @ T_room_tool_nominal[..., :3, :3]
    )
    return make_transform(
        rotation, T_room_tool_nominal[..., :3, 3] + error.translation_mm
    )


def pose_error_difference(
    minuend: BeamPoseError, subtrahend: BeamPoseError
) -> BeamPoseError:
    """Return ``minuend - subtrahend`` component-wise (mm, rad).

    To first order in the error size this is the displacement left after
    ``subtrahend`` has been corrected out of ``minuend``.
    """
    return BeamPoseError(
        minuend.translation_mm - subtrahend.translation_mm,
        minuend.rotation_rad - subtrahend.rotation_rad,
    )
