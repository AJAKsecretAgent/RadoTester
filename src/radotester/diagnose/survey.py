"""The node survey: the simulated QA measurement that the fault classifier reads.

Lengths in mm. At every node of the plan two beam axes are measured against a
point, each as the two components of ``radotester.delivery.axis_miss_mm``:

* the image-guided radiation beam on a ball target, which carries the errors
  of the arm, of the tool, of the imagers and of the registration;
* the alignment laser on a fixed point, without imaging, which carries the
  errors of the arm only. This is the raw data of path verification.

A third block does not belong to a node: the stereo gap of every fiducial,
which is how far the two back-projected X-ray lines of sight of that fiducial
pass from each other, averaged over the acquisitions of the survey. A fault of
one camera opens the gap; a registration bias, applied after triangulation,
does not.

The feature vector of a survey holds, node after node in plan order, the four
numbers (beam x, beam y, laser x, laser y), and after the last node the stereo
gap of each fiducial in the order of the imaging model.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from radotester.delivery import BeamAxis, axis_miss_mm, fixed_beams, tracked_beams
from radotester.errors.imaging import ImagingError, LocalizationNoise, perturbed_cameras
from radotester.errors.state import MachineState
from radotester.imaging.localization import image_points
from radotester.imaging.model import ImagingModel
from radotester.imaging.projection import pixel_rays
from radotester.room import Room
from radotester.simulation import planned_target_pose
from radotester.transforms import FloatArray, freeze_fields, transform_points

IntArray = NDArray[np.int64]

# Components of the miss of one beam axis, and numbers measured at one node:
# the radiation beam and the laser.
MISS_COMPONENTS = 2
NODE_FEATURES = 2 * MISS_COMPONENTS

# The stereo gap is the distance between the lines of sight of two cameras.
STEREO_CAMERA_COUNT = 2


@dataclass(frozen=True, eq=False)
class NodeSurvey:
    """One survey of every node of the plan, in mm.

    Attributes
    ----------
    beam_miss_mm
        Miss of the image-guided radiation beam of each node from the centre
        of the ball target, along the x and the y axis of that beam's own
        source frame, shape (n, 2).
    laser_miss_mm
        Miss of the alignment laser of each node from the fixed point, along
        the x and the y axis of the laser's own frame, shape (n, 2).
    stereo_gap_mm
        Signed distance between the two lines of sight of each fiducial, mean
        over the acquisitions, shape (n_fiducials,).
    """

    beam_miss_mm: FloatArray
    laser_miss_mm: FloatArray
    stereo_gap_mm: FloatArray

    def __post_init__(self) -> None:
        """Freeze the arrays and check that both misses cover the same nodes."""
        freeze_fields(self, {"beam_miss_mm": (-1, MISS_COMPONENTS)})
        freeze_fields(self, {"laser_miss_mm": self.beam_miss_mm.shape})
        freeze_fields(self, {"stereo_gap_mm": (-1,)})

    def __len__(self) -> int:
        """Return the number of nodes surveyed."""
        return len(self.beam_miss_mm)


@dataclass(frozen=True)
class FeatureLayout:
    """Where the numbers of a survey sit in its feature vector.

    Attributes
    ----------
    node_count
        Number of nodes surveyed.
    stereo_count
        Number of stereo gaps, one per fiducial.
    """

    node_count: int
    stereo_count: int

    @property
    def size(self) -> int:
        """Length of the feature vector of a whole survey."""
        return NODE_FEATURES * self.node_count + self.stereo_count

    def node_columns(self, nodes: IntArray) -> IntArray:
        """Return the columns of the four numbers of each of ``nodes``, in their order.

        Raises
        ------
        ValueError
            If an index is not that of a node of the survey.
        """
        nodes = np.asarray(nodes, dtype=np.int64)
        if np.any((nodes < 0) | (nodes >= self.node_count)):
            raise ValueError(f"nodes must lie in 0..{self.node_count - 1}")
        columns: IntArray = (
            NODE_FEATURES * nodes[:, None] + np.arange(NODE_FEATURES)
        ).reshape(-1)
        return columns

    def columns(self, nodes: IntArray, include_stereo: bool) -> IntArray:
        """Return the columns of ``nodes``, followed by the stereo gaps if asked."""
        stereo = np.arange(NODE_FEATURES * self.node_count, self.size)
        chosen: IntArray = np.concatenate(
            [self.node_columns(nodes), stereo[: self.stereo_count * include_stereo]]
        )
        return chosen


def survey_layout(room: Room) -> FeatureLayout:
    """Return the layout of the feature vector of a survey of ``room``."""
    return FeatureLayout(len(room.nodes), len(room.imaging.fiducials_mm))


def stereo_gap_mm(
    model: ImagingModel, error: ImagingError, noise: LocalizationNoise
) -> FloatArray:
    """Return the mean signed gap between the two lines of sight of each fiducial, mm.

    The fiducials of a target at its planned pose are imaged by the real
    cameras, with the detector noise of every acquisition of ``noise``. Each
    image is back-projected with the assumed cameras of ``model``. The gap of
    a fiducial is the component of the vector from the first X-ray source to
    the second along the common perpendicular of its two lines of sight, the
    cross product of the first direction with the second.

    Returns
    -------
    Shape (n_fiducials,), mm: zero for a perfect system without noise.

    Raises
    ------
    ValueError
        If ``model`` does not hold exactly two cameras, or as
        ``perturbed_cameras`` and ``image_points`` state.
    """
    if len(model.cameras) != STEREO_CAMERA_COUNT:
        raise ValueError(
            f"the stereo gap needs {STEREO_CAMERA_COUNT} cameras, "
            f"got {len(model.cameras)}"
        )
    fiducials_room_mm = transform_points(planned_target_pose(), model.fiducials_mm)
    true_px = image_points(perturbed_cameras(model.cameras, error), fiducials_room_mm)
    seen_px = true_px + noise.detector * error.pixel_noise_px
    first, second = model.cameras
    across = np.cross(
        pixel_rays(first, seen_px[:, 0]), pixel_rays(second, seen_px[:, 1])
    )
    across /= np.linalg.norm(across, axis=-1, keepdims=True)
    baseline_mm = second.T_room_camera[:3, 3] - first.T_room_camera[:3, 3]
    gap_mm: FloatArray = (across @ baseline_mm).mean(axis=0)
    return gap_mm


def exact_survey(
    room: Room, state: MachineState, noise: LocalizationNoise
) -> NodeSurvey:
    """Return the survey of every node as a perfect instrument would read it, mm.

    The ball target and the fixed point are at the planned target position.
    ``noise`` holds one acquisition per node: the localisation that precedes
    the radiation beam of that node.

    Raises
    ------
    ValueError
        As ``radotester.delivery.tracked_beams`` and ``stereo_gap_mm`` state.
    """
    beams = tracked_beams(room, state, planned_target_pose(), noise)
    laser = fixed_beams(room, state, BeamAxis.LASER)
    gap_mm = stereo_gap_mm(room.imaging, state.imaging, noise)
    return NodeSurvey(axis_miss_mm(beams), axis_miss_mm(laser), gap_mm)


def node_survey(
    room: Room,
    state: MachineState,
    noise: LocalizationNoise,
    measurement_noise_mm: float,
    rng: np.random.Generator,
) -> NodeSurvey:
    """Return the survey of every node of the plan with its measurement noise, mm.

    Parameters
    ----------
    room
        The nominal installation and its node plan.
    state
        How the real machine differs from the nominal one.
    noise
        Unit-variance draws of the localisations, one acquisition per node.
    measurement_noise_mm
        Standard deviation in mm of the noise on every component of a miss.
        The stereo gaps carry the detector noise of ``state`` and no more.
    rng
        Source of the measurement noise: one array of standard normal numbers
        of shape (n, 4), a row per node in the order beam x, beam y, laser x,
        laser y.

    Returns
    -------
    The survey; a subset of nodes is a selection of the rows of its misses.

    Raises
    ------
    ValueError
        As ``exact_survey`` states.
    """
    exact = exact_survey(room, state, noise)
    added_mm = measurement_noise_mm * rng.standard_normal((len(exact), NODE_FEATURES))
    return NodeSurvey(
        exact.beam_miss_mm + added_mm[:, :MISS_COMPONENTS],
        exact.laser_miss_mm + added_mm[:, MISS_COMPONENTS:],
        exact.stereo_gap_mm,
    )


def survey_features(survey: NodeSurvey) -> FloatArray:
    """Return the feature vector of ``survey``, shape (4 n + n_fiducials,), mm.

    Node after node the four numbers beam x, beam y, laser x, laser y, then
    the stereo gap of each fiducial: the order of ``FeatureLayout``.
    """
    per_node = np.concatenate([survey.beam_miss_mm, survey.laser_miss_mm], axis=1)
    features: FloatArray = np.concatenate([per_node.reshape(-1), survey.stereo_gap_mm])
    return features
