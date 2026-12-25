"""Node set geometry, exclusions, aim offsets and joint planning.

Lengths in mm, angles in rad unless a name says degrees. Every comparison
states its absolute tolerance and switches the relative one off.
"""

import ast
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError
from scipy.spatial.distance import pdist

import radotester.nodes
from radotester.imaging.model import ImagingModel
from radotester.kinematics.forward import forward_kinematics, link_transforms
from radotester.kinematics.inverse import IKResult, inverse_kinematics
from radotester.kinematics.model import JOINT_COUNT, IKSettings, RobotModel
from radotester.nodes.nodeset import (
    CouchConfig,
    NodeConfig,
    NodeSet,
    above_couch,
    clear_of_sightline,
    generate_nodes,
    node_tool_poses,
    sphere_lattice,
    with_aim_offsets,
)
from radotester.nodes.planning import NodePlan, PostureCheck, plan_nodes
from radotester.room import Room
from radotester.transforms import FloatArray
from radotester.viz.clearance import arm_clearance_mm, clearance_check

# Round-off allowed between two float64 routes to the same quantity: positions
# within a few metres of the target carry about 1e-12 mm, unit vectors and
# rotation-matrix entries about 1e-15.
ROUND_OFF_MM = 1e-9
ROUND_OFF = 1e-12

# The planned target centre, typed by hand from the definition of the room
# frame: its origin.
ROOM_ORIGIN_MM = np.zeros(3)

# Nearest-neighbour distance of n points packed hexagonally on the unit sphere,
# times sqrt(n): each point owns an area of 4 pi / n, and a hexagonal cell whose
# neighbours are d away has an area of sqrt(3) / 2 * d^2.
HEXAGONAL_SPACING = float(np.sqrt(8.0 * np.pi / np.sqrt(3.0)))

# Share of that ideal spacing every lattice must keep. The spiral reaches about
# 0.81 of it and 0.70 at worst (two points); points bunched along a meridian or
# towards a pole fall below it by orders of magnitude.
MIN_SPACING_SHARE = 0.5

# Link frames, numbered as in the parameter table, that carry the three points
# of the arm triangle: frame i sits on the axis of joint i, so frame 2 is the
# shoulder, frame 3 the elbow and frame 4 the wrist centre.
SHOULDER_LINK = 2
ELBOW_LINK = 3
WRIST_LINK = 4

# Least distance by which every planned posture must stay short of a straight
# arm. With the elbow straight the arm cannot move its wrist outwards at all,
# so the per-node correction assumed by the path-calibration model stops being
# realisable there. A margin m leaves the elbow bent by about sqrt(2 m / L)
# with L = u f / (u + f) for an upper arm u and forearm f, which is 588 mm on
# the shipped arm: 10 mm keeps it about 10 degrees away from straight, and is
# ten times a link-length deviation of 1 mm. The shipped plan keeps 30 mm at
# its tightest node; with the base 100 mm further from the target, and before
# postures were checked for clearance, it kept less than 0.01 mm.
MIN_EXTENSION_MARGIN_MM = 10.0

# Fraction of every joint range used for a fixed posture inside all limits.
MID_RANGE = 0.4

# Nodes planned by the tests that try every seed at every node: the first few
# of the shipped set are enough, and keep those tests short.
FEW_NODES = 8

# Seeds the node plan was first made with, and the number of shipped nodes for
# which none of them leads to a posture clear of the room. The seed added after
# them is there for those nodes, as the comment on it in robot.yaml says.
ORIGINAL_SEED_COUNT = 5
NODES_LEFT_BLOCKED_BY_THE_ORIGINAL_SEEDS = 10

# Shipped nodes at which the arm, planned without looking at the room, went
# through the couch or the phantom: the count found by the review that led to
# the clearance check. Two more postures came closer than the clearance asked
# for without touching anything.
NODES_THAT_COLLIDED = 16
NODES_THAT_CAME_TOO_CLOSE = 2

# Two joint vectors are the same posture when they agree to this many rad.
SAME_POSTURE_RAD = 1e-6

# Sightline axes of a room without imagers, shape (0, 3).
NO_SIGHTLINES = np.empty((0, 3))

# The lines of sight of the shipped imagers, typed by hand from the layout the
# project describes: 45 degrees either side of the vertical in the lateral
# (x-z) plane. Only their directions matter, so they are left unnormalised.
LATERAL_45_DEG_AXES = np.array([[1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]])


def no_couch(config: NodeConfig) -> NodeConfig:
    """Return ``config`` with the couch far below every candidate source."""
    far_below = -10.0 * config.source_to_target_mm
    couch = CouchConfig(top_z_mm=far_below, clearance_mm=config.couch.clearance_mm)
    return config.model_copy(update={"couch": couch})


def with_half_angle(config: NodeConfig, half_angle_deg: float) -> NodeConfig:
    """Return ``config`` with another keep-out half angle, in degrees."""
    return config.model_copy(update={"imager_keep_out_half_angle_deg": half_angle_deg})


def angle_to_line_deg(direction: FloatArray, axis: FloatArray) -> FloatArray:
    """Return the angle in degrees between unit directions (n, 3) and a line.

    The line runs both ways along ``axis``, so the angle is at most 90. It is
    taken from the cross and the dot product together, a different route from
    the cosine comparison in the code under test.
    """
    across = np.linalg.norm(np.cross(direction, axis), axis=1)
    angle: FloatArray = np.rad2deg(np.arctan2(across, np.abs(direction @ axis)))
    return angle


def reference_sources_mm(config: NodeConfig, axes: FloatArray) -> FloatArray:
    """Return the allowed sources, (n, 3) in mm, by testing each candidate in turn."""
    kept = []
    for direction in sphere_lattice(config.candidate_count):
        source_mm = config.source_to_target_mm * direction
        clears_couch = source_mm[2] >= config.couch.top_z_mm + config.couch.clearance_mm
        angles_deg = [
            angle_to_line_deg(direction[np.newaxis], axis)[0] for axis in axes
        ]
        if clears_couch and all(
            angle_deg > config.imager_keep_out_half_angle_deg
            for angle_deg in angles_deg
        ):
            kept.append(source_mm)
    return np.array(kept)


def always_clear(_joints_rad: FloatArray) -> bool:
    """Accept every posture: a room with nothing in it."""
    return True


def never_clear(_joints_rad: FloatArray) -> bool:
    """Reject every posture."""
    return False


def only(joints_rad: FloatArray) -> PostureCheck:
    """Return a check that accepts the one posture ``joints_rad`` and no other."""

    def is_clear(candidate_rad: FloatArray) -> bool:
        return bool(np.abs(candidate_rad - joints_rad).max() < SAME_POSTURE_RAD)

    return is_clear


def first_nodes(nodes: NodeSet, count: int) -> NodeSet:
    """Return the first ``count`` nodes of a node set."""
    return NodeSet(nodes.source_mm[:count], nodes.aim_mm[:count])


def node_at(arm: RobotModel, joints_rad: FloatArray, reach_mm: float) -> NodeSet:
    """Return the one node whose source and beam a given posture already has.

    The beam is aimed at the point ``reach_mm`` along it from the source.
    """
    T_room_tool = forward_kinematics(arm, joints_rad)
    source_mm = T_room_tool[:3, 3]
    aim_mm = source_mm + reach_mm * T_room_tool[:3, 2]
    return NodeSet(source_mm[np.newaxis], aim_mm[np.newaxis])


def attempts_from_every_seed(
    arm: RobotModel, ik: IKSettings, T_room_tool: FloatArray
) -> list[IKResult]:
    """Return the solve from each seed in turn for one tool pose, roll left free."""
    return [
        inverse_kinematics(arm, T_room_tool, seed_rad, ik, free_roll=True)
        for seed_rad in ik.seeds_rad
    ]


def first_converged(
    arm: RobotModel, ik: IKSettings, T_room_tool: FloatArray
) -> IKResult:
    """Return the first solve, in seed order, that converges for one tool pose."""
    for seed_rad in ik.seeds_rad:
        attempt = inverse_kinematics(arm, T_room_tool, seed_rad, ik, free_roll=True)
        if attempt.converged:
            return attempt
    raise AssertionError("no seed converges for this tool pose")


def wrist_flipped(joints_rad: FloatArray) -> FloatArray:
    """Return the other wrist posture, in rad, that reaches the same tool pose.

    Joints 4, 5 and 6 of the shipped arm meet in one point, so turning joints
    4 and 6 by half a turn and negating joint 5 leaves the flange where it was.
    """
    flipped = joints_rad.copy()
    flipped[3] += np.pi
    flipped[4] = -joints_rad[4]
    flipped[5] += np.pi
    return flipped


def assert_orthonormal(rotation: FloatArray) -> None:
    """Assert that every matrix of a stack, (n, 3, 3), is a proper rotation."""
    np.testing.assert_allclose(
        rotation @ rotation.transpose(0, 2, 1),
        np.broadcast_to(np.eye(3), rotation.shape),
        rtol=0.0,
        atol=ROUND_OFF,
    )
    np.testing.assert_allclose(np.linalg.det(rotation), 1.0, rtol=0.0, atol=ROUND_OFF)


# --- Lattice ----------------------------------------------------------------------


@given(count=st.integers(1, 500))
def test_lattice_points_are_unit_distinct_and_balanced(count: int) -> None:
    lattice = sphere_lattice(count)

    assert lattice.shape == (count, 3)
    np.testing.assert_allclose(
        np.linalg.norm(lattice, axis=1), 1.0, rtol=0.0, atol=ROUND_OFF
    )
    assert len(np.unique(lattice.round(12), axis=0)) == count
    assert lattice[:, 2].mean() == pytest.approx(0.0, abs=ROUND_OFF)


@given(count=st.integers(2, 500))
def test_lattice_points_are_spread_evenly(count: int) -> None:
    nearest = pdist(sphere_lattice(count)).min()

    assert nearest >= MIN_SPACING_SHARE * HEXAGONAL_SPACING / np.sqrt(count)


# --- Node generation --------------------------------------------------------------


def test_shipped_node_set_has_more_than_a_hundred_nodes(nodes: NodeSet) -> None:
    assert len(nodes) > 100


def test_every_source_is_at_the_source_to_target_distance_from_the_room_origin(
    nodes: NodeSet, node_config: NodeConfig
) -> None:
    distance_mm = np.linalg.norm(nodes.source_mm - ROOM_ORIGIN_MM, axis=1)

    np.testing.assert_allclose(
        distance_mm, node_config.source_to_target_mm, rtol=0.0, atol=ROUND_OFF_MM
    )


def test_every_beam_is_a_unit_vector_through_the_room_origin(
    nodes: NodeSet, node_config: NodeConfig
) -> None:
    reached_mm = nodes.source_mm + node_config.source_to_target_mm * nodes.direction

    np.testing.assert_allclose(
        np.linalg.norm(nodes.direction, axis=1), 1.0, rtol=0.0, atol=ROUND_OFF
    )
    np.testing.assert_allclose(
        reached_mm,
        np.broadcast_to(ROOM_ORIGIN_MM, reached_mm.shape),
        rtol=0.0,
        atol=ROUND_OFF_MM,
    )


def test_no_source_is_below_the_couch_clearance(
    nodes: NodeSet, node_config: NodeConfig
) -> None:
    lowest_allowed_mm = node_config.couch.top_z_mm + node_config.couch.clearance_mm

    assert np.all(nodes.source_mm[:, 2] >= lowest_allowed_mm)


def test_no_source_blocks_the_line_from_the_target_to_an_x_ray_source(
    nodes: NodeSet, node_config: NodeConfig, imaging: ImagingModel
) -> None:
    from_target = -nodes.direction
    assert len(imaging.cameras) > 1
    for camera in imaging.cameras:
        to_x_ray_source_mm = camera.T_room_camera[:3, 3] - ROOM_ORIGIN_MM
        angle_deg = angle_to_line_deg(from_target, to_x_ray_source_mm)
        assert np.all(angle_deg > node_config.imager_keep_out_half_angle_deg)


def test_shipped_nodes_keep_clear_of_the_lines_at_45_degrees_in_the_lateral_plane(
    nodes: NodeSet, node_config: NodeConfig
) -> None:
    from_target = -nodes.direction
    for axis in LATERAL_45_DEG_AXES:
        angle_deg = angle_to_line_deg(from_target, axis)
        assert np.all(angle_deg > node_config.imager_keep_out_half_angle_deg)
    # The same node set follows from the hand-typed lines: the shipped
    # sightlines are those lines and nothing else.
    by_hand = generate_nodes(node_config, LATERAL_45_DEG_AXES)
    assert np.array_equal(by_hand.source_mm, nodes.source_mm)


def test_shipped_node_set_is_what_checking_each_candidate_in_turn_allows(
    nodes: NodeSet, node_config: NodeConfig
) -> None:
    expected_mm = reference_sources_mm(node_config, LATERAL_45_DEG_AXES)

    assert nodes.source_mm.shape == expected_mm.shape
    np.testing.assert_allclose(
        nodes.source_mm, expected_mm, rtol=0.0, atol=ROUND_OFF_MM
    )


def test_exclusions_remove_candidates(
    node_config: NodeConfig, sightline_axes: FloatArray
) -> None:
    everything = generate_nodes(no_couch(node_config), NO_SIGHTLINES)
    no_imagers = generate_nodes(node_config, NO_SIGHTLINES)
    shipped = generate_nodes(node_config, sightline_axes)

    assert len(everything) == node_config.candidate_count
    assert len(shipped) < len(no_imagers) < len(everything)


def test_sightline_blocks_both_ends_of_the_line(node_config: NodeConfig) -> None:
    config = with_half_angle(no_couch(node_config), 30.0)
    vertical = np.array([[0.0, 0.0, 1.0]])

    height = -generate_nodes(config, vertical).direction[:, 2]

    # A zone of the unit sphere has an area proportional to its height, so the
    # band between the two cones keeps a share cos(30 deg) of the candidates.
    assert np.all(np.abs(height) < np.cos(np.deg2rad(30.0)))
    assert height.min() < 0.0 < height.max()
    assert len(height) == pytest.approx(
        np.cos(np.deg2rad(30.0)) * config.candidate_count, abs=1.0
    )


@pytest.mark.parametrize("half_angle_deg", [5.0, 15.0, 40.0, 75.0])
def test_keep_out_cone_has_the_configured_half_angle(
    node_config: NodeConfig, half_angle_deg: float
) -> None:
    config = with_half_angle(no_couch(node_config), half_angle_deg)
    axis = np.array([[2.0, -1.0, 0.5]])

    kept = generate_nodes(config, axis)

    # Every candidate outside the cone is kept and no other: 1 - cos(angle) of
    # the sphere lies inside the two ends of a cone.
    angle_deg = angle_to_line_deg(-kept.direction, axis[0])
    blocked_share = 1.0 - len(kept) / config.candidate_count
    assert np.all(angle_deg > half_angle_deg)
    np.testing.assert_allclose(
        kept.source_mm, reference_sources_mm(config, axis), rtol=0.0, atol=ROUND_OFF_MM
    )
    assert blocked_share == pytest.approx(
        1.0 - np.cos(np.deg2rad(half_angle_deg)), abs=0.02
    )


def test_every_sightline_blocks_its_own_cone(node_config: NodeConfig) -> None:
    # Three lines at right angles, so no candidate lies in two cones: together
    # they must block what each blocks alone, whatever their order.
    config = no_couch(node_config)
    axes = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    alone = [
        config.candidate_count - len(generate_nodes(config, axes[[row]]))
        for row in range(3)
    ]

    together = generate_nodes(config, axes)
    reordered = generate_nodes(config, axes[::-1])

    assert min(alone) > 0
    assert config.candidate_count - len(together) == sum(alone)
    assert np.array_equal(together.source_mm, reordered.source_mm)
    for axis in axes:
        angle_deg = angle_to_line_deg(-together.direction, axis)
        assert np.all(angle_deg > config.imager_keep_out_half_angle_deg)


@pytest.mark.parametrize("scale", [1.0, -1.0, 1e-3, 2500.0])
def test_only_the_direction_of_a_sightline_axis_matters(
    nodes: NodeSet, node_config: NodeConfig, sightline_axes: FloatArray, scale: float
) -> None:
    rescaled = generate_nodes(node_config, scale * sightline_axes)

    assert np.array_equal(rescaled.source_mm, nodes.source_mm)


def test_nodes_keep_the_order_of_the_lattice(
    nodes: NodeSet, node_config: NodeConfig
) -> None:
    candidates_mm = node_config.source_to_target_mm * sphere_lattice(
        node_config.candidate_count
    )
    spacing_mm = pdist(candidates_mm).min()

    distance_mm = np.linalg.norm(
        nodes.source_mm[:, np.newaxis] - candidates_mm[np.newaxis], axis=2
    )
    candidate = distance_mm.argmin(axis=1)

    assert np.all(distance_mm.min(axis=1) < ROUND_OFF_MM)
    assert spacing_mm > 1.0
    assert np.all(np.diff(candidate) > 0)


@pytest.mark.parametrize(
    ("shape", "message"),
    [
        ((3,), "sightline_axes: expected shape (-1, 3), got (3,)"),
        ((2, 2), "sightline_axes: expected shape (-1, 3), got (2, 2)"),
        ((1, 2, 3), "sightline_axes: expected shape (-1, 3), got (1, 2, 3)"),
    ],
)
def test_sightline_axes_of_the_wrong_shape_are_rejected(
    node_config: NodeConfig, shape: tuple[int, ...], message: str
) -> None:
    with pytest.raises(ValueError, match="expected shape") as raised:
        generate_nodes(node_config, np.ones(shape))
    assert str(raised.value) == message


@pytest.mark.parametrize(
    ("bad_axis", "message"),
    [
        ([0.0, 0.0, 0.0], "every sightline axis must be a finite, non-zero vector"),
        # Finite components whose length overflows: no direction is left.
        ([1e200, 1e200, 0.0], "every sightline axis must be a finite, non-zero vector"),
        ([np.nan, 0.0, 1.0], "sightline_axes: every value must be finite"),
        ([np.inf, 0.0, 1.0], "sightline_axes: every value must be finite"),
    ],
)
def test_sightline_axis_without_a_direction_is_rejected(
    node_config: NodeConfig, bad_axis: list[float], message: str
) -> None:
    axes = np.array([[1.0, 0.0, 1.0], bad_axis])

    with (
        np.errstate(over="ignore"),
        pytest.raises(ValueError, match="finite") as raised,
    ):
        generate_nodes(node_config, axes)
    assert str(raised.value) == message


def test_generation_leaves_the_given_axes_unchanged(node_config: NodeConfig) -> None:
    axes = np.array([[3.0, 0.0, 4.0], [0.0, -2.0, 0.0]])
    given = axes.copy()

    generate_nodes(node_config, axes)

    assert np.array_equal(axes, given)


def test_generation_is_deterministic(
    node_config: NodeConfig, sightline_axes: FloatArray
) -> None:
    first = generate_nodes(node_config, sightline_axes)
    second = generate_nodes(node_config, sightline_axes)

    assert np.array_equal(first.source_mm, second.source_mm)
    assert np.array_equal(first.aim_mm, second.aim_mm)


def test_default_node_set_is_aimed_at_the_room_origin(nodes: NodeSet) -> None:
    assert np.array_equal(nodes.aim_mm, np.zeros((len(nodes), 3)))


# --- Exclusion rules --------------------------------------------------------------


def test_source_exactly_at_the_couch_clearance_is_allowed(
    node_config: NodeConfig,
) -> None:
    couch = node_config.couch
    lowest_allowed_mm = couch.top_z_mm + couch.clearance_mm
    heights_mm = [
        np.nextafter(lowest_allowed_mm, -np.inf),
        lowest_allowed_mm,
        np.nextafter(lowest_allowed_mm, np.inf),
    ]
    source_mm = np.array([[300.0, -200.0, height_mm] for height_mm in heights_mm])

    assert above_couch(source_mm, couch).tolist() == [False, True, True]


def test_direction_exactly_on_the_sightline_cone_is_blocked() -> None:
    # About the z axis the cosine of a direction's angle is its z component, so
    # a direction built from the same half angle lies exactly on the cone.
    half_angle_rad = float(np.deg2rad(30.0))
    sine, cosine = np.sin(half_angle_rad), np.cos(half_angle_rad)
    inside = float(np.nextafter(cosine, 1.0))
    outside = float(np.nextafter(cosine, 0.0))
    direction = np.array(
        [
            [np.sqrt(1.0 - inside**2), 0.0, inside],
            [sine, 0.0, cosine],
            [np.sqrt(1.0 - outside**2), 0.0, outside],
        ]
    )

    clear = clear_of_sightline(direction, np.array([0.0, 0.0, 1.0]), half_angle_rad)

    assert clear.tolist() == [False, False, True]


@pytest.mark.parametrize("axis_length", [1.0, 0.25, 40.0])
def test_sightline_cone_is_two_sided_whatever_the_length_of_its_axis(
    axis_length: float,
) -> None:
    # Directions tilted away from either end of the line by less and by more
    # than the half angle of 0.3 rad.
    half_angle_rad = 0.3
    along = np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0)
    across = np.array([1.0, 0.0, -1.0]) / np.sqrt(2.0)

    def tilted(angles_rad: tuple[float, float]) -> FloatArray:
        return np.array(
            [
                end * np.cos(angle_rad) * along + np.sin(angle_rad) * across
                for angle_rad in angles_rad
                for end in (1.0, -1.0)
            ]
        )

    axis = axis_length * along

    assert not clear_of_sightline(tilted((0.0, 0.2)), axis, half_angle_rad).any()
    assert clear_of_sightline(tilted((0.4, 1.5)), axis, half_angle_rad).all()


# --- Aim offsets ------------------------------------------------------------------


def test_aim_offsets_re_aim_beams_without_moving_sources(nodes: NodeSet) -> None:
    offset_mm = np.tile([5.0, -3.0, 2.0], (len(nodes), 1))

    shifted = with_aim_offsets(nodes, offset_mm)

    to_aim_mm = ROOM_ORIGIN_MM + offset_mm - nodes.source_mm
    assert np.array_equal(shifted.source_mm, nodes.source_mm)
    np.testing.assert_allclose(
        np.cross(shifted.direction, to_aim_mm), 0.0, rtol=0.0, atol=ROUND_OFF_MM
    )
    assert np.all(np.einsum("ij,ij->i", shifted.direction, to_aim_mm) > 0.0)
    assert not np.allclose(shifted.direction, nodes.direction, rtol=0.0, atol=ROUND_OFF)


def test_aim_offsets_are_measured_from_the_room_origin_for_each_row(
    nodes: NodeSet,
) -> None:
    # A different offset per row, applied twice: the second application must
    # replace the first, not add to it, and rows must keep their own offset.
    scale = np.linspace(-10.0, 10.0, len(nodes))[:, np.newaxis]
    offset_mm = scale * np.array([1.0, -0.5, 0.25])

    aimed = with_aim_offsets(nodes, offset_mm)
    again = with_aim_offsets(aimed, offset_mm)

    assert np.array_equal(aimed.aim_mm, offset_mm)
    assert np.array_equal(again.aim_mm, aimed.aim_mm)
    assert np.array_equal(again.source_mm, nodes.source_mm)


def test_zero_aim_offsets_change_nothing(nodes: NodeSet) -> None:
    same = with_aim_offsets(nodes, np.zeros((len(nodes), 3)))

    assert np.array_equal(same.aim_mm, nodes.aim_mm)
    assert np.array_equal(same.direction, nodes.direction)


# --- NodeSet ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("shapes", "message"),
    [
        (((4, 3), (5, 3)), "aim_mm: expected shape (4, 3), got (5, 3)"),
        (((4, 3), (3,)), "aim_mm: expected shape (4, 3), got (3,)"),
        (((4, 2), (4, 2)), "source_mm: expected shape (-1, 3), got (4, 2)"),
        (((3,), (3,)), "source_mm: expected shape (-1, 3), got (3,)"),
    ],
)
def test_node_set_rejects_mismatched_shapes(
    shapes: tuple[tuple[int, ...], ...], message: str
) -> None:
    with pytest.raises(ValueError, match="expected shape") as raised:
        NodeSet(*(np.zeros(shape) for shape in shapes))
    assert str(raised.value) == message


@pytest.mark.parametrize("name", ["source_mm", "aim_mm"])
def test_node_set_arrays_are_read_only(nodes: NodeSet, name: str) -> None:
    with pytest.raises(ValueError, match="read-only"):
        getattr(nodes, name)[...] = 1.0


def test_node_set_keeps_its_own_copy_of_the_arrays() -> None:
    source_mm = np.ones((2, 3))

    node_set = NodeSet(source_mm, np.zeros((2, 3)))
    source_mm += 1.0

    assert np.array_equal(node_set.source_mm, np.ones((2, 3)))
    assert len(node_set) == len(source_mm)


# --- Tool poses -------------------------------------------------------------------


def test_tool_poses_sit_at_the_source_and_point_along_the_beam(nodes: NodeSet) -> None:
    poses = node_tool_poses(nodes)
    rotation = poses[:, :3, :3]

    assert np.array_equal(poses[:, :3, 3], nodes.source_mm)
    assert np.array_equal(
        poses[:, 3, :], np.broadcast_to([0.0, 0.0, 0.0, 1.0], (len(nodes), 4))
    )
    np.testing.assert_allclose(
        rotation[:, :, 2], nodes.direction, rtol=0.0, atol=ROUND_OFF
    )
    assert_orthonormal(rotation)


def test_tool_x_axis_is_square_to_the_room_axis_least_aligned_with_the_beam(
    nodes: NodeSet,
) -> None:
    x_axis = node_tool_poses(nodes)[:, :3, 0]
    least_aligned = np.argmin(np.abs(nodes.direction), axis=1)

    along_reference = x_axis[np.arange(len(nodes)), least_aligned]

    np.testing.assert_allclose(along_reference, 0.0, rtol=0.0, atol=ROUND_OFF)


def test_tool_poses_are_defined_for_beams_along_room_axes() -> None:
    source_mm = 800.0 * np.vstack([np.eye(3), -np.eye(3)])
    axis_nodes = NodeSet(source_mm, np.zeros_like(source_mm))

    rotation = node_tool_poses(axis_nodes)[:, :3, :3]

    assert np.all(np.isfinite(rotation))
    assert_orthonormal(rotation)
    np.testing.assert_allclose(
        rotation[:, :, 2], axis_nodes.direction, rtol=0.0, atol=ROUND_OFF
    )


# --- Planning ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def mid_range_rad(arm: RobotModel) -> FloatArray:
    """Return a posture well inside every joint limit, in rad."""
    span_rad = arm.joint_upper_rad - arm.joint_lower_rad
    posture: FloatArray = arm.joint_lower_rad + MID_RANGE * span_rad
    return posture


@pytest.fixture(scope="module")
def unchecked_plan(arm: RobotModel, nodes: NodeSet, ik: IKSettings) -> NodePlan:
    """Return the shipped nodes planned without looking at the room."""
    return plan_nodes(arm, nodes, ik, always_clear)


@pytest.fixture(scope="module")
def unchecked_clearance_mm(
    solids: mujoco.MjModel, unchecked_plan: NodePlan
) -> FloatArray:
    """Return the clearance in mm of every posture of the unchecked plan."""
    return np.array(
        [arm_clearance_mm(solids, joints) for joints in unchecked_plan.joints_rad]
    )


def test_every_shipped_node_is_reachable(node_plan: NodePlan, nodes: NodeSet) -> None:
    assert node_plan.reachable.shape == (len(nodes),)
    assert node_plan.joints_rad.shape == (len(nodes), JOINT_COUNT)
    assert node_plan.reachable.all()


def test_every_reachable_shipped_node_keeps_the_posture_clearance(
    solids: mujoco.MjModel, node_plan: NodePlan, node_config: NodeConfig
) -> None:
    reachable_rad = node_plan.joints_rad[node_plan.reachable]

    clearance_mm = np.array(
        [arm_clearance_mm(solids, joints_rad) for joints_rad in reachable_rad]
    )

    assert len(clearance_mm) > 0
    assert clearance_mm.min() >= node_config.posture_clearance_mm


def test_planned_joints_put_the_beam_on_each_node(
    arm: RobotModel, nodes: NodeSet, node_plan: NodePlan, ik: IKSettings
) -> None:
    poses = forward_kinematics(arm, node_plan.joints_rad)
    source_error_mm = np.linalg.norm(poses[:, :3, 3] - nodes.source_mm, axis=1)

    assert np.all(source_error_mm <= ik.position_tolerance_mm)
    # A beam axis is a unit vector, so no component moves by more than the
    # angle between the planned and the nominal axis.
    np.testing.assert_allclose(
        poses[:, :3, 2], nodes.direction, rtol=0.0, atol=ik.rotation_tolerance_rad
    )
    assert np.all(node_plan.joints_rad >= arm.joint_lower_rad)
    assert np.all(node_plan.joints_rad <= arm.joint_upper_rad)


def test_no_node_is_planned_at_full_extension(
    arm: RobotModel, node_plan: NodePlan
) -> None:
    # Frame i is set off from frame i-1 by the a and d of its table row, at
    # right angles to each other, so consecutive origins are hypot(a, d) apart.
    # The shoulder-to-wrist distance can therefore never exceed the two segment
    # lengths added up, and equals that sum when the arm is straight.
    segment_mm = np.hypot(arm.a_mm, arm.d_mm)
    full_extension_mm = segment_mm[ELBOW_LINK - 1] + segment_mm[WRIST_LINK - 1]
    origins_mm = link_transforms(arm, node_plan.joints_rad)[:, :, :3, 3]

    stretch_mm = np.linalg.norm(
        origins_mm[:, WRIST_LINK - 1] - origins_mm[:, SHOULDER_LINK - 1], axis=1
    )

    assert np.all(stretch_mm <= full_extension_mm - MIN_EXTENSION_MARGIN_MM)


def test_plan_in_an_empty_room_keeps_the_first_solve_that_converges(
    arm: RobotModel, nodes: NodeSet, ik: IKSettings, unchecked_plan: NodePlan
) -> None:
    expected_rad = [
        first_converged(arm, ik, T_room_tool).joints_rad
        for T_room_tool in node_tool_poses(nodes)
    ]

    assert unchecked_plan.reachable.all()
    np.testing.assert_array_equal(unchecked_plan.joints_rad, expected_rad)


def test_review_count_of_colliding_postures_is_what_the_unchecked_plan_shows(
    unchecked_clearance_mm: FloatArray, node_config: NodeConfig
) -> None:
    collided = unchecked_clearance_mm < 0.0
    too_close = ~collided & (unchecked_clearance_mm < node_config.posture_clearance_mm)

    assert np.count_nonzero(collided) == NODES_THAT_COLLIDED
    assert np.count_nonzero(too_close) == NODES_THAT_CAME_TOO_CLOSE


def test_postures_that_were_already_clear_are_kept_and_the_others_replaced(
    node_plan: NodePlan,
    unchecked_plan: NodePlan,
    unchecked_clearance_mm: FloatArray,
    node_config: NodeConfig,
) -> None:
    was_clear = unchecked_clearance_mm >= node_config.posture_clearance_mm
    moved_rad = np.abs(node_plan.joints_rad - unchecked_plan.joints_rad).max(axis=1)

    assert np.count_nonzero(~was_clear) > 0
    np.testing.assert_array_equal(
        node_plan.joints_rad[was_clear], unchecked_plan.joints_rad[was_clear]
    )
    assert np.all(moved_rad[~was_clear] > SAME_POSTURE_RAD)


def test_plan_tries_the_seeds_in_order_and_leaves_the_roll_free(
    arm: RobotModel, ik: IKSettings, node_config: NodeConfig, mid_range_rad: FloatArray
) -> None:
    # One node placed where a known posture already has its source and beam.
    # Seeded on that posture, a solve that ignores the roll has nothing to do
    # and returns it; any other seed tried first lands somewhere else.
    node = node_at(arm, mid_range_rad, node_config.source_to_target_mm)
    other_rad = ik.seeds_rad[0]
    known_then_other = replace(ik, seeds_rad=np.array([mid_range_rad, other_rad]))
    other_then_known = replace(ik, seeds_rad=np.array([other_rad, mid_range_rad]))

    known_first = plan_nodes(arm, node, known_then_other, always_clear)
    other_first = plan_nodes(arm, node, other_then_known, always_clear)

    assert known_first.reachable.all()
    assert other_first.reachable.all()
    np.testing.assert_allclose(
        known_first.joints_rad[0], mid_range_rad, rtol=0.0, atol=ROUND_OFF
    )
    assert not np.allclose(
        other_first.joints_rad[0], mid_range_rad, rtol=0.0, atol=SAME_POSTURE_RAD
    )


def test_plan_passes_over_a_blocked_posture_to_the_next_seed(
    arm: RobotModel, ik: IKSettings, node_config: NodeConfig, mid_range_rad: FloatArray
) -> None:
    # The same node as above, with the room clear for one posture only: the
    # one reached from the second seed.
    node = node_at(arm, mid_range_rad, node_config.source_to_target_mm)
    other_rad = ik.seeds_rad[0]
    other_then_known = replace(ik, seeds_rad=np.array([other_rad, mid_range_rad]))
    known_then_other = replace(ik, seeds_rad=np.array([mid_range_rad, other_rad]))
    from_other_rad = plan_nodes(arm, node, other_then_known, always_clear).joints_rad[0]

    second_kept = plan_nodes(arm, node, other_then_known, only(mid_range_rad))
    other_kept = plan_nodes(arm, node, known_then_other, only(from_other_rad))

    assert second_kept.reachable.all()
    assert other_kept.reachable.all()
    np.testing.assert_allclose(
        second_kept.joints_rad[0], mid_range_rad, rtol=0.0, atol=ROUND_OFF
    )
    np.testing.assert_array_equal(other_kept.joints_rad[0], from_other_rad)


def test_plan_asks_about_each_converged_posture_in_seed_order_until_one_is_clear(
    arm: RobotModel, ik: IKSettings, nodes: NodeSet
) -> None:
    node = first_nodes(nodes, 1)
    T_room_tool = node_tool_poses(node)[0]
    converged_rad = [
        attempt.joints_rad
        for attempt in (
            inverse_kinematics(arm, T_room_tool, seed_rad, ik, free_roll=True)
            for seed_rad in ik.seeds_rad
        )
        if attempt.converged
    ]
    asked_rad: list[FloatArray] = []

    def third_is_clear(joints_rad: FloatArray) -> bool:
        asked_rad.append(np.array(joints_rad))
        return len(asked_rad) == 3

    plan = plan_nodes(arm, node, ik, third_is_clear)

    assert len(converged_rad) > 3
    assert plan.reachable.all()
    assert [joints_rad.shape for joints_rad in asked_rad] == [(JOINT_COUNT,)] * 3
    np.testing.assert_array_equal(asked_rad, converged_rad[:3])
    np.testing.assert_array_equal(plan.joints_rad[0], converged_rad[2])


def test_nodes_without_a_clear_posture_are_flagged_and_hold_the_first_converged_one(
    arm: RobotModel, ik: IKSettings, nodes: NodeSet, unchecked_plan: NodePlan
) -> None:
    few = first_nodes(nodes, FEW_NODES)

    blocked = plan_nodes(arm, few, ik, never_clear)

    assert blocked.reachable.shape == (FEW_NODES,)
    assert not blocked.reachable.any()
    np.testing.assert_array_equal(
        blocked.joints_rad, unchecked_plan.joints_rad[:FEW_NODES]
    )


def test_blocked_node_holds_the_first_converged_posture_not_the_most_accurate_one(
    arm: RobotModel, ik: IKSettings, node_config: NodeConfig, mid_range_rad: FloatArray
) -> None:
    # Seeded on the posture the node was made from, the solver returns it with
    # no error at all, so it is the most accurate attempt, but it comes second.
    node = node_at(arm, mid_range_rad, node_config.source_to_target_mm)
    T_room_tool = node_tool_poses(node)[0]
    seeds_rad = np.array([ik.seeds_rad[0], mid_range_rad])
    first, second = (
        inverse_kinematics(arm, T_room_tool, seed_rad, ik, free_roll=True)
        for seed_rad in seeds_rad
    )

    blocked = plan_nodes(arm, node, replace(ik, seeds_rad=seeds_rad), never_clear)

    assert first.converged
    assert second.converged
    assert second.position_error_mm < first.position_error_mm
    assert not blocked.reachable.any()
    np.testing.assert_array_equal(blocked.joints_rad[0], first.joints_rad)


def test_unreachable_nodes_are_flagged_and_hold_the_closest_attempt(
    arm: RobotModel, ik: IKSettings
) -> None:
    aim_mm = np.array([[0.0, -20_000.0, 0.0]])
    distant = NodeSet(aim_mm + np.array([0.0, 0.0, 800.0]), aim_mm)
    attempts = attempts_from_every_seed(arm, ik, node_tool_poses(distant)[0])
    errors_mm = [attempt.position_error_mm for attempt in attempts]
    closest = attempts[int(np.argmin(errors_mm))]
    asked_rad: list[FloatArray] = []

    def record(joints_rad: FloatArray) -> bool:
        asked_rad.append(joints_rad)
        return True

    plan = plan_nodes(arm, distant, ik, record)

    # The attempts must differ for the choice between them to be visible.
    assert not any(attempt.converged for attempt in attempts)
    assert min(errors_mm) > ik.position_tolerance_mm
    assert max(errors_mm) > min(errors_mm)
    assert not plan.reachable.any()
    assert asked_rad == []
    assert plan.joints_rad.shape == (1, JOINT_COUNT)
    assert np.array_equal(plan.joints_rad[0], closest.joints_rad)
    assert np.all(plan.joints_rad >= arm.joint_lower_rad)
    assert np.all(plan.joints_rad <= arm.joint_upper_rad)


def test_plan_moves_past_a_seed_that_does_not_converge(
    arm: RobotModel, ik: IKSettings, node_config: NodeConfig, mid_range_rad: FloatArray
) -> None:
    # Allowed a single evaluation, the solver stays on its seed: it fails from
    # any seed but the posture the node was made from.
    node = node_at(arm, mid_range_rad, node_config.source_to_target_mm)
    starved = replace(
        ik, max_evaluations=1, seeds_rad=np.array([ik.seeds_rad[0], mid_range_rad])
    )
    failing, exact = attempts_from_every_seed(arm, starved, node_tool_poses(node)[0])
    asked_rad: list[FloatArray] = []

    def record(joints_rad: FloatArray) -> bool:
        asked_rad.append(np.array(joints_rad))
        return True

    plan = plan_nodes(arm, node, starved, record)

    assert not failing.converged
    assert exact.converged
    assert plan.reachable.all()
    np.testing.assert_array_equal(plan.joints_rad[0], mid_range_rad)
    np.testing.assert_array_equal(asked_rad, [mid_range_rad])


@pytest.mark.parametrize("flipped_first", [False, True])
def test_plan_keeps_the_first_of_two_seeds_that_both_reach_the_node(
    arm: RobotModel,
    ik: IKSettings,
    node_config: NodeConfig,
    mid_range_rad: FloatArray,
    flipped_first: bool,
) -> None:
    # Two postures put the beam on the node, each seed sits exactly on one of
    # them, so only the order of the seeds decides which one is kept.
    node = node_at(arm, mid_range_rad, node_config.source_to_target_mm)
    seeds_rad = np.array([mid_range_rad, wrist_flipped(mid_range_rad)])
    np.testing.assert_allclose(
        forward_kinematics(arm, seeds_rad[1])[:3],
        forward_kinematics(arm, seeds_rad[0])[:3],
        rtol=0.0,
        atol=ROUND_OFF_MM,
    )
    assert np.all(seeds_rad >= arm.joint_lower_rad)
    assert np.all(seeds_rad <= arm.joint_upper_rad)
    if flipped_first:
        seeds_rad = seeds_rad[::-1]

    plan = plan_nodes(arm, node, replace(ik, seeds_rad=seeds_rad), always_clear)

    assert plan.reachable.all()
    np.testing.assert_allclose(
        plan.joints_rad[0], seeds_rad[0], rtol=0.0, atol=ROUND_OFF
    )
    assert np.abs(seeds_rad[1] - seeds_rad[0]).max() > SAME_POSTURE_RAD


def test_last_seed_is_there_for_the_nodes_the_original_seeds_leave_blocked(
    room: Room, solids: mujoco.MjModel
) -> None:
    arm, ik, nodes, node_plan = room.arm, room.ik, room.nodes, room.plan
    is_clear = clearance_check(solids, room.node_config.posture_clearance_mm)
    original = replace(ik, seeds_rad=ik.seeds_rad[:ORIGINAL_SEED_COUNT])
    last_rad = ik.seeds_rad[ORIGINAL_SEED_COUNT]

    without_last = plan_nodes(arm, nodes, original, is_clear)

    blocked = np.flatnonzero(~without_last.reachable)
    from_last_rad = [
        inverse_kinematics(arm, T_room_tool, last_rad, ik, free_roll=True).joints_rad
        for T_room_tool in node_tool_poses(nodes)[blocked]
    ]
    assert len(ik.seeds_rad) == ORIGINAL_SEED_COUNT + 1
    assert len(blocked) == NODES_LEFT_BLOCKED_BY_THE_ORIGINAL_SEEDS
    assert node_plan.reachable[blocked].all()
    np.testing.assert_array_equal(node_plan.joints_rad[blocked], from_last_rad)
    np.testing.assert_array_equal(
        node_plan.joints_rad[without_last.reachable],
        without_last.joints_rad[without_last.reachable],
    )


def test_plan_needs_a_seed(arm: RobotModel, ik: IKSettings, nodes: NodeSet) -> None:
    seedless = replace(ik, seeds_rad=np.empty((0, JOINT_COUNT)))

    with pytest.raises(ValueError, match="at least one seed"):
        plan_nodes(arm, first_nodes(nodes, 1), seedless, always_clear)


def test_plan_of_no_nodes_is_empty(arm: RobotModel, ik: IKSettings) -> None:
    nobody = NodeSet(np.empty((0, 3)), np.empty((0, 3)))

    plan = plan_nodes(arm, nobody, ik, never_clear)

    assert plan.joints_rad.shape == (0, JOINT_COUNT)
    assert plan.reachable.shape == (0,)


def test_plan_rejects_a_flag_count_that_does_not_match() -> None:
    with pytest.raises(ValueError, match="per node"):
        NodePlan(np.zeros((2, JOINT_COUNT)), np.array([True]))


def test_plan_rejects_joints_of_the_wrong_width() -> None:
    with pytest.raises(ValueError, match="expected shape") as raised:
        NodePlan(np.zeros((2, 5)), np.array([True, True]))
    assert str(raised.value) == "joints_rad: expected shape (-1, 6), got (2, 5)"


def test_plan_arrays_are_read_only_copies() -> None:
    joints_rad = np.zeros((2, JOINT_COUNT))
    reachable = np.array([True, False])

    plan = NodePlan(joints_rad, reachable)
    joints_rad += 1.0
    reachable[:] = True

    assert np.array_equal(plan.joints_rad, np.zeros((2, JOINT_COUNT)))
    assert plan.reachable.tolist() == [True, False]
    with pytest.raises(ValueError, match="read-only"):
        plan.joints_rad[0, 0] = 1.0
    with pytest.raises(ValueError, match="read-only"):
        plan.reachable[0] = False


# --- Layering ---------------------------------------------------------------------


def test_nodes_package_imports_nothing_from_the_scene_or_the_imaging_model() -> None:
    # The node set and its planning take the lines of sight and the posture
    # check as plain arguments, so that they need neither package.
    sources = sorted(Path(radotester.nodes.__file__).parent.glob("*.py"))
    imported = set()
    for source in sources:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom):
                imported.add(node.module)
            elif isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names)

    assert len(sources) == 3
    assert "radotester.kinematics.inverse" in imported
    for name in imported:
        assert not str(name).startswith(("radotester.viz", "radotester.imaging")), name


# --- Configuration ----------------------------------------------------------------


def test_node_configuration_cannot_place_the_planned_target(
    node_config: NodeConfig,
) -> None:
    # The planned target is the room origin by definition; a file that tries
    # to state it, even at the origin, is refused as holding an unknown key.
    document = node_config.model_dump() | {"target_mm": [0.0, 0.0, 0.0]}

    with pytest.raises(ValidationError) as raised:
        NodeConfig.model_validate(document)
    complaints = [(error["type"], error["loc"]) for error in raised.value.errors()]
    assert complaints == [("extra_forbidden", ("target_mm",))]
    assert "target_mm" not in NodeConfig.model_fields
    assert not hasattr(NodeSet, "target_mm")


@pytest.mark.parametrize(
    "update",
    [
        {"source_to_target_mm": -800.0},
        {"source_to_target_mm": 0.0},
        {"candidate_count": 0},
        {"candidate_count": 320.5},
        {"target_mm": [0.0, 0.0, 0.0]},
        {"couch": {"top_z_mm": -150.0, "clearance_mm": 0.0}},
        {"imager_keep_out_half_angle_deg": 0.0},
        {"imager_keep_out_half_angle_deg": -15.0},
        {"imager_keep_out_half_angle_deg": 90.0},
        {"imager_keep_out_half_angle_deg": 95.0},
        {"imager_keep_out_half_angle_deg": [15.0, 15.0]},
        {"imager_sightlines": [{"axis": [1, 0, 1], "half_angle_deg": 15.0}]},
        {"posture_clearance_mm": 0.0},
        {"posture_clearance_mm": -50.0},
        {"posture_clearance_mm": [50.0]},
        {"unknown_key": 1},
    ],
)
def test_invalid_node_configuration_is_rejected(
    node_config: NodeConfig, update: dict[str, object]
) -> None:
    with pytest.raises(ValidationError):
        NodeConfig.model_validate(node_config.model_dump() | update)
