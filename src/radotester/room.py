"""The nominal installation: every model of the room, assembled in one place.

The room is put together from the files of a configuration directory in a
fixed order: the arm, the imagers, the nodes their lines of sight leave free,
the solids of the room, and then a posture for every node that keeps the arm
clear of those solids. Lengths are in mm and angles in rad.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from radotester.imaging.model import (
    ImagingConfig,
    ImagingModel,
    imaging_model,
    load_imaging_config,
)
from radotester.imaging.projection import source_directions
from radotester.kinematics.model import (
    IKSettings,
    RobotConfig,
    RobotModel,
    ik_settings,
    load_robot_config,
    robot_model,
)
from radotester.nodes.nodeset import (
    PLANNED_TARGET_MM,
    NodeConfig,
    NodeSet,
    generate_nodes,
    load_node_config,
)
from radotester.nodes.planning import NodePlan, plan_nodes
from radotester.viz.clearance import clearance_check
from radotester.viz.scene import RoomLayout, build_solids
from radotester.viz.scene_config import SceneConfig, load_scene_config

ROBOT_FILE = "robot.yaml"
NODES_FILE = "nodes.yaml"
IMAGING_FILE = "imaging.yaml"
SCENE_FILE = "scene.yaml"


@dataclass(frozen=True, eq=False)
class Room:
    """The nominal installation, free of error.

    Attributes
    ----------
    arm
        Arm geometry.
    ik
        Inverse kinematics settings the node plan was made with.
    node_config
        Node set settings, with the couch and the posture clearance in mm.
    nodes
        Source position and aim point of every beam, room frame, mm.
    imaging
        The X-ray imagers and the fiducials of the target.
    scene_config
        Outlines of the solids of the room and the appearance of its pictures.
    plan
        Joint angles in rad that aim the beam from every node of ``nodes``,
        each clear of the solids by ``node_config.posture_clearance_mm``
        where the node is flagged reachable.
    """

    arm: RobotModel
    ik: IKSettings
    node_config: NodeConfig
    nodes: NodeSet
    imaging: ImagingModel
    scene_config: SceneConfig
    plan: NodePlan

    def __post_init__(self) -> None:
        """Check that the plan holds one posture per node."""
        if len(self.plan.reachable) != len(self.nodes):
            raise ValueError("the plan must hold one posture per node")

    @property
    def layout(self) -> RoomLayout:
        """What stands in the room, as the 3D scene takes it."""
        return RoomLayout(self.arm, self.node_config.couch, self.imaging.cameras)


def assemble_room(
    robot_config: RobotConfig,
    node_config: NodeConfig,
    imaging_config: ImagingConfig,
    scene_config: SceneConfig,
) -> Room:
    """Return the nominal installation described by four validated configurations.

    The nodes are those the couch and the lines of sight from the planned
    target, the room origin, to the X-ray sources leave free. Each is planned
    with the roll about its beam free, on postures that keep the moving arm
    at least ``node_config.posture_clearance_mm`` from the solids of the
    room: the floor, the couch, the phantom and the imagers, with the
    outlines of ``scene_config``.
    """
    arm = robot_model(robot_config)
    ik = ik_settings(robot_config)
    imaging = imaging_model(imaging_config)
    sightline_axes = source_directions(imaging.cameras, np.array(PLANNED_TARGET_MM))
    nodes = generate_nodes(node_config, sightline_axes)
    layout = RoomLayout(arm, node_config.couch, imaging.cameras)
    solids = build_solids(layout, scene_config)
    is_clear = clearance_check(solids, node_config.posture_clearance_mm)
    plan = plan_nodes(arm, nodes, ik, is_clear)
    return Room(arm, ik, node_config, nodes, imaging, scene_config, plan)


def load_room(config_dir: Path) -> Room:
    """Read the configuration files in ``config_dir`` and assemble the room.

    The directory holds ``robot.yaml``, ``nodes.yaml``, ``imaging.yaml`` and
    ``scene.yaml``; each is validated on load.
    """
    return assemble_room(
        load_robot_config(config_dir / ROBOT_FILE),
        load_node_config(config_dir / NODES_FILE),
        load_imaging_config(config_dir / IMAGING_FILE),
        load_scene_config(config_dir / SCENE_FILE),
    )
