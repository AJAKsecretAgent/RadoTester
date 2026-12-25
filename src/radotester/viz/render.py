"""Offscreen rendering of the 3D scene to RGB images and PNG files."""

from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from matplotlib.image import imsave
from numpy.typing import NDArray

from radotester.nodes.nodeset import NodeSet
from radotester.nodes.planning import NodePlan
from radotester.transforms import FloatArray
from radotester.viz.primitives import metres
from radotester.viz.scene import RoomLayout, build_scene, pose_scene
from radotester.viz.scene_config import CameraConfig, SceneConfig

RgbImage = NDArray[np.uint8]


def free_camera(config: CameraConfig) -> mujoco.MjvCamera:
    """Return a free camera at the configured position, looking at its target."""
    sight_m = metres(config.target_mm) - metres(config.position_mm)
    distance_m = float(np.linalg.norm(sight_m))
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = metres(config.target_mm)
    camera.distance = distance_m
    camera.azimuth = float(np.rad2deg(np.arctan2(sight_m[1], sight_m[0])))
    camera.elevation = float(np.rad2deg(np.arcsin(sight_m[2] / distance_m)))
    return camera


def render_scene(
    scene: mujoco.MjModel, joints_rad: FloatArray, config: SceneConfig
) -> RgbImage:
    """Render ``scene`` with the arm at ``joints_rad``, shape (6,), in rad.

    Returns an image of shape (height_px, width_px, 3) with values 0 to 255.
    Needs an OpenGL context; raises whatever the platform raises without one.
    """
    data = pose_scene(scene, joints_rad)
    with mujoco.Renderer(
        scene, height=config.image.height_px, width=config.image.width_px
    ) as renderer:
        renderer.update_scene(data, camera=free_camera(config.camera))
        image: RgbImage = renderer.render()
    return image


def render_node(
    layout: RoomLayout,
    nodes: NodeSet,
    plan: NodePlan,
    node: int,
    config: SceneConfig,
) -> RgbImage:
    """Render the room with the arm aiming the beam of node ``node``.

    The scene is built here with the beam of that node highlighted, so the
    highlighted beam is always the one the arm is posed at. ``plan`` holds the
    joint angles in rad of every node of ``nodes``. Returns an image of shape
    (height_px, width_px, 3) with values 0 to 255.

    Raises
    ------
    ValueError
        If ``plan`` does not hold one posture per node of ``nodes``, if
        ``node`` is not the index of one of them, or if ``plan`` holds no
        reachable posture, clear of the room, for it.
    """
    if len(plan.reachable) != len(nodes):
        raise ValueError(
            f"the plan holds {len(plan.reachable)} postures for {len(nodes)} nodes"
        )
    scene = build_scene(layout, nodes, node, config)
    if not plan.reachable[node]:
        raise ValueError(f"the arm cannot reach node {node}")
    return render_scene(scene, plan.joints_rad[node], config)


def write_png(image: RgbImage, path: Path) -> Path:
    """Write an RGB image of shape (height, width, 3) to ``path`` as a PNG.

    The first row of the image is the top of the picture. The file depends
    only on the pixels: it is written the same whatever the user's Matplotlib
    configuration says, and holds no timestamp and no software version.
    """
    # Matplotlib leaves out a text entry whose value is None, here the one
    # that would hold its version; its type stubs only admit text values.
    no_software_entry: dict[str, Any] = {"Software": None}
    path.parent.mkdir(parents=True, exist_ok=True)
    imsave(path, image, format="png", origin="upper", metadata=no_software_entry)
    return path
