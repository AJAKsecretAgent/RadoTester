"""Animation of the arm stepping through nodes, written as a looping GIF.

Joint angles are in rad, image sizes in px and frame durations in ms. A
frame is an RGB image of shape (height_px, width_px, 3) with values
0 to 255 whose first row is the top of the picture.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from radotester.room import Room
from radotester.transforms import FloatArray
from radotester.viz.render import RgbImage, render_node
from radotester.viz.scene_config import SceneConfig

# Most colours the colour table of a GIF can hold: a limit of the file format.
GIF_PALETTE_SIZE = 256
# Loop count that a GIF player reads as "repeat without end".
GIF_LOOP_FOREVER = 0
# Pillow's switch for refining a colour table once it is chosen: on, each
# colour is moved to the mean of the pixels nearest to it (k-means).
REFINE_COLOUR_TABLE = 1


def nearest_neighbour_tour(points: FloatArray, start: int) -> tuple[int, ...]:
    """Return an order that visits every point once in short steps.

    The tour begins at point ``start`` of ``points``, shape (n, d) with every
    coordinate in one unit, and goes each time to the nearest point not yet
    visited, by Euclidean distance; of several equally near, to the one of
    lowest index. The result holds each index from 0 to n - 1 once.

    Raises
    ------
    ValueError
        If ``start`` is not the index of one of the points.
    """
    if not 0 <= start < len(points):
        raise ValueError(f"start {start} is not one of the {len(points)} points")
    unvisited = np.ones(len(points), dtype=np.bool_)
    unvisited[start] = False
    tour = [start]
    while unvisited.any():
        distance = np.linalg.norm(points - points[tour[-1]], axis=1)
        tour.append(int(np.argmin(np.where(unvisited, distance, np.inf))))
        unvisited[tour[-1]] = False
    return tuple(tour)


def _frame_config(config: SceneConfig) -> SceneConfig:
    """Return ``config`` with the image sized, in px, as a frame of the animation."""
    size = {
        "width_px": config.animation.width_px,
        "height_px": config.animation.height_px,
    }
    return config.model_copy(update={"image": config.image.model_copy(update=size)})


def node_frames(room: Room) -> tuple[RgbImage, ...]:
    """Render the arm of ``room`` stepping from node to node, one frame per node.

    The nodes are the first ``frame_count`` of the nearest-neighbour tour of
    the planned joint angles of ``room.plan`` that starts at the posed node
    of the scene configuration, or the whole tour if it is shorter. The
    distance between two nodes is the Euclidean distance between their
    vectors of six joint angles in rad, so each step is a small motion of the
    arm; a tour of the source positions would not be, because nodes that lie
    next to each other can be planned with quite different postures. Each
    frame shows the arm aiming the beam of its node, with that beam
    highlighted, at the frame size of the ``animation`` section of the scene
    configuration. Needs an OpenGL context.

    Raises
    ------
    ValueError
        If the posed node is not a node of the room, or the arm cannot reach
        one of the nodes shown with a posture clear of the room.
    """
    config = _frame_config(room.scene_config)
    tour = nearest_neighbour_tour(room.plan.joints_rad, config.posed_node)
    return tuple(
        render_node(room.layout, room.nodes, room.plan, node, config)
        for node in tour[: config.animation.frame_count]
    )


def _indexed_frames(frames: Sequence[RgbImage]) -> list[Image.Image]:
    """Return ``frames`` as palette images that share one colour table.

    The table is chosen once, from the colours of all the frames taken
    together, to cover their whole range, so that a colour that fills few
    pixels, such as that of the highlighted beam, keeps its hue; its colours
    are then moved to the means of the pixels they stand for. Every pixel
    takes its nearest table colour without dithering, so the result depends
    only on the pixels.
    """
    stack = np.stack(frames)
    count, height_px, width_px = stack.shape[:3]
    strip = Image.fromarray(stack.reshape(count * height_px, width_px, -1))
    indexed = strip.quantize(
        colors=GIF_PALETTE_SIZE,
        method=Image.Quantize.MAXCOVERAGE,
        kmeans=REFINE_COLOUR_TABLE,
        dither=Image.Dither.NONE,
    )
    return [
        indexed.crop((0, top, width_px, top + height_px))
        for top in range(0, count * height_px, height_px)
    ]


def write_gif(frames: Sequence[RgbImage], path: Path, frame_duration_ms: int) -> Path:
    """Write ``frames`` to ``path`` as an animated GIF that loops without end.

    Every frame is an RGB image of shape (height_px, width_px, 3), all of one
    size, and is shown for ``frame_duration_ms``, which the format stores in
    hundredths of a second. All frames share one table of at most 256
    colours. The file depends only on the pixels and the duration: it holds
    no comment and no timestamp.

    Raises
    ------
    ValueError
        If there is no frame, or the frames are not all of one size.
    """
    first, *rest = _indexed_frames(frames)
    path.parent.mkdir(parents=True, exist_ok=True)
    first.save(
        path,
        format="GIF",
        save_all=True,
        append_images=rest,
        duration=frame_duration_ms,
        loop=GIF_LOOP_FOREVER,
        optimize=False,
    )
    return path
