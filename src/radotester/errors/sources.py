"""The error sources of the targeting chain, named once for the whole project.

The names are plain data: they belong to no error model and to no figure, so
that the computations can name a source without loading any drawing code.
"""

from enum import StrEnum


class ErrorSource(StrEnum):
    """The error sources of the targeting chain that a figure can show.

    Every quantity of the kinematic and of the imaging error model belongs to
    exactly one source. The link lengths, twists and offsets are one source,
    the geometry of the links. The tool offset and the tool tilt are one
    source, the pose of the real radiation source in the tool frame. The two
    registration noises, on position and on orientation, and the constant
    registration bias are one source.
    """

    ENCODER_OFFSET = "encoder_offset"
    LINK_GEOMETRY = "link_geometry"
    TOOL_POSE = "tool_pose"
    CAMERA_TILT = "camera_tilt"
    CAMERA_SHIFT = "camera_shift"
    DETECTOR_NOISE = "detector_noise"
    REGISTRATION_NOISE = "registration_noise"
