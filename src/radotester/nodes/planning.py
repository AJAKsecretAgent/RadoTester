"""Joint configurations that place the beam source at each node."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from radotester.kinematics.inverse import IKResult, inverse_kinematics
from radotester.kinematics.model import JOINT_COUNT, IKSettings, RobotModel
from radotester.nodes.nodeset import NodeSet, node_tool_poses
from radotester.transforms import BoolArray, FloatArray, freeze_fields

PostureCheck = Callable[[FloatArray], bool]


@dataclass(frozen=True, eq=False)
class NodePlan:
    """Joint angles for every node of a node set.

    Attributes
    ----------
    joints_rad
        Joint angles in rad that aim the beam from each node, shape (n, 6).
        The row of an unreachable node holds the first posture that put the
        beam on the node but was not clear of the room or, when no attempt
        put it there, the attempt that came closest in position.
    reachable
        Whether a posture within the joint limits and clear of the room was
        found for each node among those tried, shape (n,).
    """

    joints_rad: FloatArray
    reachable: BoolArray

    def __post_init__(self) -> None:
        """Freeze the arrays and check their shapes."""
        freeze_fields(self, {"joints_rad": (-1, JOINT_COUNT)})
        reachable = np.array(self.reachable, dtype=np.bool_)
        if reachable.shape != self.joints_rad.shape[:1]:
            raise ValueError("one reachability flag is required per node")
        reachable.setflags(write=False)
        object.__setattr__(self, "reachable", reachable)


def _fallback(attempts: Sequence[IKResult]) -> IKResult:
    """Return the attempt kept for a node that has no clear posture.

    This is the first converged attempt or, when none converged, the first of
    those with the smallest position error.
    """
    converged = [attempt for attempt in attempts if attempt.converged]
    if converged:
        return converged[0]
    return min(attempts, key=lambda attempt: attempt.position_error_mm)


def _plan_node(
    model: RobotModel,
    T_room_tool: FloatArray,
    settings: IKSettings,
    is_clear: PostureCheck,
) -> tuple[FloatArray, bool]:
    """Return the joint angles in rad for one tool pose and whether it is reachable.

    ``T_room_tool`` has shape (4, 4), in mm; the roll about its beam axis is
    left free.
    """
    attempts = []
    for seed_rad in settings.seeds_rad:
        attempt = inverse_kinematics(
            model, T_room_tool, seed_rad, settings, free_roll=True
        )
        if attempt.converged and is_clear(attempt.joints_rad):
            return attempt.joints_rad, True
        attempts.append(attempt)
    return _fallback(attempts).joints_rad, False


def plan_nodes(
    model: RobotModel, nodes: NodeSet, settings: IKSettings, is_clear: PostureCheck
) -> NodePlan:
    """Solve the joint angles for each node, leaving the roll about the beam free.

    Parameters
    ----------
    model
        Arm geometry.
    nodes
        Source positions and aim points, room frame, mm.
    settings
        Solver tolerances and the seed postures, in rad, tried in order.
    is_clear
        Tells whether a posture, joint angles in rad of shape (6,), keeps the
        arm clear of the room. It is asked only about postures that put the
        beam on the node.

    Returns
    -------
    For each node the first posture, in seed order, that the solver converges
    to within the joint limits and that ``is_clear`` accepts; the node is then
    reachable. A node without such a posture is flagged not reachable and
    keeps the attempt described under ``NodePlan``.

    Nothing beyond ``is_clear`` is checked. The check built from the 3D scene
    keeps the moving arm clear of the solids of the room; it does not look for
    collisions of the arm with itself. A kept posture may also lie close to a
    joint limit, or on one.

    Raises
    ------
    ValueError
        If ``settings`` holds no seed.

    Notes
    -----
    Because the roll about the beam is free, a node is reached by a
    one-parameter family of postures, and round-off decides where along it
    the solver stops. The kept joint angles are therefore reproducible bit
    for bit on one platform, but can be expected to agree only to about
    1e-4 rad across platforms, which is how far they move under a change of
    the seeds at round-off level. The beam pose they give, source position
    and beam axis, is fixed to the solver tolerances.
    """
    if len(settings.seeds_rad) == 0:
        raise ValueError("at least one seed is required")
    joints_rad = np.empty((len(nodes), JOINT_COUNT))
    reachable = np.zeros(len(nodes), dtype=np.bool_)
    for index, T_room_tool in enumerate(node_tool_poses(nodes)):
        joints_rad[index], reachable[index] = _plan_node(
            model, T_room_tool, settings, is_clear
        )
    return NodePlan(joints_rad, reachable)
