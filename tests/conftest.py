"""Shared fixtures: the shipped room, assembled once per test session."""

import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest
from hypothesis import settings

from radotester.imaging.model import ImagingModel
from radotester.imaging.projection import source_directions
from radotester.kinematics.model import IKSettings, RobotModel
from radotester.nodes.nodeset import NodeConfig, NodeSet
from radotester.nodes.planning import NodePlan
from radotester.room import Room, load_room
from radotester.simulation import Simulator, load_simulator
from radotester.transforms import FloatArray
from radotester.viz.scene import RoomLayout, build_scene, build_solids
from radotester.viz.scene_config import SceneConfig

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"

OPENGL_PROBE = (
    "import mujoco; "
    "mujoco.Renderer(mujoco.MjModel.from_xml_string('<mujoco/>')).close()"
)
OPENGL_PROBE_TIMEOUT_S = 60

settings.register_profile("reproducible", derandomize=True, deadline=None)
settings.load_profile("reproducible")


@pytest.fixture(scope="session")
def config_dir() -> Path:
    return CONFIG_DIR


@pytest.fixture(scope="session")
def room() -> Room:
    """Return the shipped installation as the library assembles it."""
    return load_room(CONFIG_DIR)


@pytest.fixture(scope="session")
def simulator() -> Simulator:
    """Return the shipped simulator, with its planned dose, as the library loads it."""
    return load_simulator(CONFIG_DIR)


@pytest.fixture(scope="session")
def arm(room: Room) -> RobotModel:
    return room.arm


@pytest.fixture(scope="session")
def ik(room: Room) -> IKSettings:
    return room.ik


@pytest.fixture(scope="session")
def imaging(room: Room) -> ImagingModel:
    return room.imaging


@pytest.fixture(scope="session")
def node_config(room: Room) -> NodeConfig:
    return room.node_config


@pytest.fixture(scope="session")
def sightline_axes(imaging: ImagingModel) -> FloatArray:
    """Return the unit vectors from the room origin toward each X-ray source."""
    return source_directions(imaging.cameras, np.zeros(3))


@pytest.fixture(scope="session")
def nodes(room: Room) -> NodeSet:
    return room.nodes


@pytest.fixture(scope="session")
def scene_config(room: Room) -> SceneConfig:
    return room.scene_config


@pytest.fixture(scope="session")
def node_plan(room: Room) -> NodePlan:
    return room.plan


@pytest.fixture(scope="session")
def layout(room: Room) -> RoomLayout:
    return room.layout


@pytest.fixture(scope="session")
def solids(layout: RoomLayout, scene_config: SceneConfig) -> mujoco.MjModel:
    """Return the solids of the shipped room as a compiled MuJoCo model."""
    return build_solids(layout, scene_config)


@pytest.fixture(scope="session")
def scene(room: Room) -> mujoco.MjModel:
    """Return the shipped room as drawn for the hero image, compiled."""
    config = room.scene_config
    return build_scene(room.layout, room.nodes, config.posed_node, config)


@pytest.fixture(scope="session")
def opengl() -> None:
    """Skip the requesting test when no OpenGL context can be created.

    The probe runs in a child process so that a platform without a display can
    neither crash nor stall the test run.
    """
    try:
        probe = subprocess.run(
            [sys.executable, "-c", OPENGL_PROBE],
            capture_output=True,
            text=True,
            timeout=OPENGL_PROBE_TIMEOUT_S,
            check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.skip("no OpenGL context: creating a renderer timed out")
    if probe.returncode != 0:
        reason = probe.stderr.strip().splitlines()[-1:] or ["renderer process died"]
        pytest.skip(f"no OpenGL context for offscreen rendering: {reason[0]}")
