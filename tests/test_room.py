"""The room assembly: one library function builds the nominal installation.

Lengths in mm, angles in rad. Every part of the assembled room is compared
with the same part made here by hand from the configuration files.
"""

import shutil
from dataclasses import FrozenInstanceError, fields, replace
from pathlib import Path

import mujoco
import numpy as np
import pytest
import yaml

from radotester.imaging.model import imaging_model, load_imaging_config
from radotester.kinematics.model import (
    JOINT_COUNT,
    ik_settings,
    load_robot_config,
    robot_model,
)
from radotester.nodes.nodeset import generate_nodes, load_node_config
from radotester.nodes.planning import NodePlan, plan_nodes
from radotester.room import Room, assemble_room, load_room
from radotester.transforms import FloatArray
from radotester.viz.clearance import arm_clearance_mm
from radotester.viz.render import render_node
from radotester.viz.scene import build_solids
from radotester.viz.scene_config import load_scene_config

CONFIG_FILES = ("robot.yaml", "nodes.yaml", "imaging.yaml", "scene.yaml")

# Candidate count of a node set far smaller than the shipped one, and the
# number of nodes it leaves: fewer than the index of the node the shipped hero
# image shows, so a room that needed that node to exist could not be planned.
FEW_CANDIDATES = 60
FEW_NODES = 26


def assert_same_arrays(first: object, second: object) -> None:
    """Assert that two dataclass instances hold equal values, field by field."""
    assert type(first) is type(second)
    names = [field.name for field in fields(type(first))]
    assert len(names) > 0
    for name in names:
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name), name)


def copied_configs(config_dir: Path, target_dir: Path) -> Path:
    """Copy the configuration files a room is made from and return their new home."""
    for name in CONFIG_FILES:
        shutil.copy(config_dir / name, target_dir / name)
    return target_dir


def with_candidate_count(directory: Path, count: int) -> Path:
    """Rewrite the node file of a configuration directory with another count."""
    path = directory / "nodes.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document["candidate_count"] = count
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return directory


@pytest.fixture(scope="module")
def small_room(config_dir: Path, tmp_path_factory: pytest.TempPathFactory) -> Room:
    """Return the room of a copy of the shipped files with far fewer candidates."""
    directory = copied_configs(config_dir, tmp_path_factory.mktemp("small_room"))
    return load_room(with_candidate_count(directory, FEW_CANDIDATES))


# --- The parts ----------------------------------------------------------------------


def test_room_holds_the_models_of_the_configuration_files(
    room: Room, config_dir: Path
) -> None:
    robot_config = load_robot_config(config_dir / "robot.yaml")
    imaging = imaging_model(load_imaging_config(config_dir / "imaging.yaml"))

    assert_same_arrays(room.arm, robot_model(robot_config))
    assert_same_arrays(room.ik, ik_settings(robot_config))
    assert room.node_config == load_node_config(config_dir / "nodes.yaml")
    assert room.scene_config == load_scene_config(config_dir / "scene.yaml")
    assert len(room.imaging.cameras) == len(imaging.cameras) > 1
    for camera, expected in zip(room.imaging.cameras, imaging.cameras, strict=True):
        assert_same_arrays(camera, expected)
    np.testing.assert_array_equal(room.imaging.fiducials_mm, imaging.fiducials_mm)


def test_room_nodes_are_those_the_couch_and_the_lines_to_the_x_ray_sources_leave(
    room: Room,
) -> None:
    # Lines of sight from the room origin, which is the planned target, to the
    # X-ray sources: the source positions themselves, left unnormalised.
    x_ray_sources_mm = np.array(
        [camera.T_room_camera[:3, 3] for camera in room.imaging.cameras]
    )
    expected = generate_nodes(room.node_config, x_ray_sources_mm)
    unblocked = generate_nodes(room.node_config, np.empty((0, 3)))

    np.testing.assert_array_equal(room.nodes.source_mm, expected.source_mm)
    np.testing.assert_array_equal(room.nodes.aim_mm, np.zeros((len(room.nodes), 3)))
    assert len(room.nodes) < len(unblocked)


def test_room_plan_is_the_one_checked_against_the_solids_at_the_configured_clearance(
    room: Room, solids: mujoco.MjModel
) -> None:
    required_mm = room.node_config.posture_clearance_mm
    asked_mm: list[float] = []

    def keeps_the_clearance(joints_rad: FloatArray) -> bool:
        asked_mm.append(arm_clearance_mm(solids, joints_rad))
        return asked_mm[-1] >= required_mm

    expected = plan_nodes(room.arm, room.nodes, room.ik, keeps_the_clearance)

    np.testing.assert_array_equal(room.plan.joints_rad, expected.joints_rad)
    np.testing.assert_array_equal(room.plan.reachable, expected.reachable)
    assert room.plan.reachable.all()
    # The check must have turned postures down for the clearance to be seen.
    assert min(asked_mm) < required_mm
    assert room.plan.joints_rad.shape == (len(room.nodes), JOINT_COUNT)


def test_room_layout_is_the_arm_the_couch_and_the_cameras_of_the_room(
    room: Room,
) -> None:
    layout = room.layout

    assert layout.arm is room.arm
    assert layout.couch == room.node_config.couch
    assert layout.cameras == room.imaging.cameras


def test_room_is_assembled_the_same_every_time(room: Room, config_dir: Path) -> None:
    again = load_room(config_dir)

    assert_same_arrays(again.nodes, room.nodes)
    assert_same_arrays(again.plan, room.plan)
    assert_same_arrays(again.arm, room.arm)


# --- Another configuration directory ------------------------------------------------


def test_room_is_read_from_the_directory_it_is_given(small_room: Room) -> None:
    assert small_room.node_config.candidate_count == FEW_CANDIDATES
    assert len(small_room.nodes) == FEW_NODES


def test_room_is_planned_without_the_node_of_the_hero_image_existing(
    small_room: Room,
) -> None:
    # The solids that planning checks need no node set, so a node set that
    # ends before the posed node is planned like any other.
    posed_node = small_room.scene_config.posed_node
    solids = build_solids(small_room.layout, small_room.scene_config)
    required_mm = small_room.node_config.posture_clearance_mm

    clearance_mm = [
        arm_clearance_mm(solids, joints_rad)
        for joints_rad in small_room.plan.joints_rad[small_room.plan.reachable]
    ]

    assert posed_node >= len(small_room.nodes)
    assert small_room.plan.joints_rad.shape == (FEW_NODES, JOINT_COUNT)
    assert len(clearance_mm) > FEW_NODES / 2
    assert min(clearance_mm) >= required_mm
    # Only a picture of that node is refused, when it is asked for.
    with pytest.raises(ValueError, match="active_node"):
        render_node(
            small_room.layout,
            small_room.nodes,
            small_room.plan,
            posed_node,
            small_room.scene_config,
        )


def test_assembling_from_loaded_configurations_gives_the_loaded_room(
    small_room: Room, config_dir: Path
) -> None:
    node_config = load_node_config(config_dir / "nodes.yaml").model_copy(
        update={"candidate_count": FEW_CANDIDATES}
    )

    assembled = assemble_room(
        load_robot_config(config_dir / "robot.yaml"),
        node_config,
        load_imaging_config(config_dir / "imaging.yaml"),
        load_scene_config(config_dir / "scene.yaml"),
    )

    assert assembled.node_config == small_room.node_config
    assert_same_arrays(assembled.nodes, small_room.nodes)
    assert_same_arrays(assembled.plan, small_room.plan)


@pytest.mark.parametrize("missing", CONFIG_FILES)
def test_room_needs_each_of_its_four_files(
    config_dir: Path, tmp_path: Path, missing: str
) -> None:
    directory = copied_configs(config_dir, tmp_path)
    (directory / missing).unlink()

    with pytest.raises(FileNotFoundError, match=missing):
        load_room(directory)


# --- The dataclass ------------------------------------------------------------------


def test_room_rejects_a_plan_that_does_not_match_its_nodes(room: Room) -> None:
    shorter = NodePlan(room.plan.joints_rad[:5], room.plan.reachable[:5])

    with pytest.raises(ValueError, match="one posture per node"):
        replace(room, plan=shorter)


def test_room_fields_cannot_be_reassigned(room: Room) -> None:
    with pytest.raises(FrozenInstanceError):
        room.plan = room.plan
