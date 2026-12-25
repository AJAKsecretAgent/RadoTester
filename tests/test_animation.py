"""Animation of the arm stepping through nodes: the tour, the frames, the GIF."""

import math
import struct
from dataclasses import replace
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image
from pydantic import ValidationError

from radotester.room import Room
from radotester.transforms import FloatArray
from radotester.viz.animation import nearest_neighbour_tour, node_frames, write_gif
from radotester.viz.render import RgbImage, render_node
from radotester.viz.scene_config import SceneConfig

# Two step lengths of a tour agree when they differ by no more than rounding:
# the test measures them with math.dist, the code under test otherwise.
STEP_TOLERANCE = 1e-12
# Half-width of the cube, in mm, in which random points are drawn: about the
# distance from the target to a source.
CLOUD_HALF_WIDTH_MM = 800.0
# Largest change of one joint angle, in rad, that still counts as a small step
# of the arm between two frames: a sixth of a turn. Along the shipped tour the
# largest is 0.76 rad; a tour of the source positions has steps of 3.69 rad.
SMALL_JOINT_STEP_RAD = math.pi / 3.0
# A pixel shows the highlighted beam when its red exceeds its green and its
# blue by this factor. The colour of that beam holds about eight times as much
# red as green or blue; the plain beams, which are orange, less than twice as
# much red as green.
ACTIVE_BEAM_TINT = 3.0
# Frames rendered for the tests: few and small, at the aspect of the shipped
# animation but not at its size.
TEST_FRAME_COUNT = 3
TEST_WIDTH_PX = 360
TEST_HEIGHT_PX = 225
# Synthetic frames written to a GIF: size in px, number, and time on screen.
SYNTHETIC_WIDTH_PX = 24
SYNTHETIC_HEIGHT_PX = 16
SYNTHETIC_COUNT = 5
SYNTHETIC_DURATION_MS = 70
SYNTHETIC_BACKGROUND = (10, 20, 30)
SYNTHETIC_COLOURS = (
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (250, 250, 250),
    (200, 120, 40),
)
# Block introducers and extension labels of the GIF89a format.
GIF_HEADER = b"GIF89a"
GIF_EXTENSION = 0x21
GIF_IMAGE = 0x2C
GIF_TRAILER = 0x3B
GIF_GRAPHIC_CONTROL = 0xF9
GIF_APPLICATION = 0xFF
GIF_COLOUR_TABLE_FLAG = 0x80
GIF_COLOUR_TABLE_BITS = 0x07
# The application block that holds the loop count: its name in a sub-block of
# 11 bytes, then a sub-block of 3 bytes, a one and the count as a 16-bit
# number, zero for a loop without end, then the end of the block.
GIF_LOOP_APPLICATION = b"NETSCAPE2.0"
GIF_LOOP_FOREVER = b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00"


def plain_tour(points: FloatArray, start: int) -> list[int]:
    """Return the nearest-neighbour tour of the points, found by a plain loop."""
    rest = [index for index in range(len(points)) if index != start]
    tour = [start]
    while rest:
        here = points[tour[-1]]
        nearest = min(rest, key=lambda index: math.dist(here, points[index]))
        rest.remove(nearest)
        tour.append(nearest)
    return tour


def assert_each_step_goes_to_the_nearest_unvisited(
    points: FloatArray, tour: tuple[int, ...]
) -> None:
    visited = {tour[0]}
    for here, there in pairwise(tour):
        unvisited = [index for index in range(len(points)) if index not in visited]
        nearest = min(math.dist(points[here], points[i]) for i in unvisited)
        step = math.dist(points[here], points[there])
        assert step == pytest.approx(nearest, rel=STEP_TOLERANCE)
        visited.add(there)


def largest_joint_step_rad(room: Room, tour: tuple[int, ...]) -> float:
    """Return the largest change of one joint angle between frames of a tour.

    The frames are the first ``frame_count`` nodes of ``tour``, as shown.
    """
    shown = list(tour[: room.scene_config.animation.frame_count])
    steps_rad = np.diff(room.plan.joints_rad[shown], axis=0)
    return float(np.max(np.abs(steps_rad)))


@pytest.mark.parametrize(
    ("seed", "shape", "start"), [(0, (1, 3), 0), (1, (7, 3), 3), (2, (40, 6), 39)]
)
def test_tour_visits_every_point_once_from_the_start_by_nearest_unvisited(
    seed: int, shape: tuple[int, int], start: int
) -> None:
    # Points of three coordinates, as positions, and of six, as joint angles.
    rng = np.random.default_rng(seed)
    points = rng.uniform(-CLOUD_HALF_WIDTH_MM, CLOUD_HALF_WIDTH_MM, shape)

    tour = nearest_neighbour_tour(points, start)

    assert tour[0] == start
    assert sorted(tour) == list(range(len(points)))
    assert_each_step_goes_to_the_nearest_unvisited(points, tour)


def test_tour_of_points_on_a_line_is_the_one_worked_by_hand() -> None:
    # Points at x = 0, 10, 1, 3, 6 mm. From x = 0 the nearest is x = 1, then
    # 3, then 6, then 10. From x = 6 the nearest is x = 3 (3 mm against 4 mm
    # to x = 10), then 1, then 0, and x = 10 is left for last.
    points_mm = np.array(
        [[0.0, 0, 0], [10.0, 0, 0], [1.0, 0, 0], [3.0, 0, 0], [6.0, 0, 0]]
    )

    assert nearest_neighbour_tour(points_mm, 0) == (0, 2, 3, 4, 1)
    assert nearest_neighbour_tour(points_mm, 4) == (4, 3, 2, 0, 1)


def test_tour_goes_to_the_lowest_index_among_equally_near_points() -> None:
    # Both other points are 5 mm from the start, whichever is listed first.
    left_first_mm = np.array([[0.0, 0, 0], [-5.0, 0, 0], [5.0, 0, 0]])
    right_first_mm = np.array([[0.0, 0, 0], [5.0, 0, 0], [-5.0, 0, 0]])

    assert nearest_neighbour_tour(left_first_mm, 0) == (0, 1, 2)
    assert nearest_neighbour_tour(right_first_mm, 0) == (0, 1, 2)


def test_tour_of_the_shipped_nodes_from_the_posed_node_is_greedy(room: Room) -> None:
    start = room.scene_config.posed_node
    joints_rad = room.plan.joints_rad

    tour = nearest_neighbour_tour(joints_rad, start)

    assert joints_rad.shape == (len(room.nodes), 6)
    assert tour[0] == start
    assert sorted(tour) == list(range(len(room.nodes)))
    assert_each_step_goes_to_the_nearest_unvisited(joints_rad, tour)


def test_shipped_frames_step_by_small_joint_motions_where_positions_would_not(
    room: Room,
) -> None:
    # Neighbouring nodes can be planned with quite different postures, so a
    # tour of the source positions makes the arm flip between some frames.
    start = room.scene_config.posed_node

    by_joints = nearest_neighbour_tour(room.plan.joints_rad, start)
    by_position = nearest_neighbour_tour(room.nodes.source_mm, start)

    assert largest_joint_step_rad(room, by_joints) < SMALL_JOINT_STEP_RAD
    assert largest_joint_step_rad(room, by_position) > 3.0 * SMALL_JOINT_STEP_RAD


@pytest.mark.parametrize("start", [-1, 3])
def test_tour_rejects_a_start_that_is_not_a_point(start: int) -> None:
    with pytest.raises(ValueError, match="not one of the 3 points"):
        nearest_neighbour_tour(np.zeros((3, 3)), start)


def test_tour_leaves_the_points_unchanged() -> None:
    points_mm = np.random.default_rng(3).uniform(size=(6, 3))
    before_mm = points_mm.copy()

    nearest_neighbour_tour(points_mm, 2)

    np.testing.assert_array_equal(points_mm, before_mm)


def test_shipped_animation_frames_have_the_aspect_of_the_hero_image(
    scene_config: SceneConfig,
) -> None:
    animation, image = scene_config.animation, scene_config.image

    assert animation.width_px * image.height_px == animation.height_px * image.width_px


def test_frame_duration_must_be_a_whole_number_of_hundredths_of_a_second(
    scene_config: SceneConfig,
) -> None:
    document = scene_config.model_dump()
    document["animation"]["frame_duration_ms"] = 125

    with pytest.raises(ValidationError, match="frame_duration_ms"):
        SceneConfig.model_validate(document)


def synthetic_frames() -> list[RgbImage]:
    """Return small frames of flat colour with a block that moves and changes hue."""
    frames = []
    for index, colour in enumerate(SYNTHETIC_COLOURS):
        frame = np.full(
            (SYNTHETIC_HEIGHT_PX, SYNTHETIC_WIDTH_PX, 3),
            SYNTHETIC_BACKGROUND,
            dtype=np.uint8,
        )
        frame[2:9, 3 * index : 3 * index + 6] = colour
        frames.append(frame)
    return frames


def gif_frames(path: Path) -> list[RgbImage]:
    """Return every frame of the GIF at ``path`` as an RGB image."""
    with Image.open(path) as gif:
        frames = []
        for index in range(gif.n_frames):
            gif.seek(index)
            frames.append(np.asarray(gif.convert("RGB")))
    return frames


def skip_sub_blocks(data: bytes, position: int) -> tuple[bytes, int]:
    """Return the first data sub-block at ``position`` and where the chain ends."""
    first = data[position + 1 : position + 1 + data[position]]
    while data[position]:
        position += 1 + data[position]
    return first, position + 1


def skip_colour_table(packed: int, position: int) -> int:
    """Return the position past the colour table that a packed field announces."""
    if packed & GIF_COLOUR_TABLE_FLAG:
        position += 3 * 2 ** ((packed & GIF_COLOUR_TABLE_BITS) + 1)
    return position


def gif_blocks(data: bytes) -> tuple[list[tuple[int, bytes]], int, int]:
    """Walk a GIF file block by block.

    Returns the label and first data sub-block of every extension, the number
    of images, and the number of bytes left after the trailer.
    """
    assert data[: len(GIF_HEADER)] == GIF_HEADER
    screen_packed = struct.unpack_from("<HHBBB", data, len(GIF_HEADER))[2]
    position = skip_colour_table(screen_packed, len(GIF_HEADER) + 7)
    extensions: list[tuple[int, bytes]] = []
    image_count = 0
    while data[position] != GIF_TRAILER:
        if data[position] == GIF_EXTENSION:
            label = data[position + 1]
            first, position = skip_sub_blocks(data, position + 2)
            extensions.append((label, first))
        else:
            assert data[position] == GIF_IMAGE
            image_packed = data[position + 9]
            position = skip_colour_table(image_packed, position + 10) + 1
            _, position = skip_sub_blocks(data, position)
            image_count += 1
    return extensions, image_count, len(data) - position - 1


def test_written_gif_reads_back_with_its_frames_size_duration_and_loop(
    tmp_path: Path,
) -> None:
    frames = synthetic_frames()

    path = write_gif(frames, tmp_path / "deep" / "steps.gif", SYNTHETIC_DURATION_MS)

    assert path == tmp_path / "deep" / "steps.gif"
    with Image.open(path) as gif:
        assert gif.format == "GIF"
        assert gif.size == (SYNTHETIC_WIDTH_PX, SYNTHETIC_HEIGHT_PX)
        assert gif.n_frames == SYNTHETIC_COUNT
        assert gif.info["loop"] == 0
        for index in range(gif.n_frames):
            gif.seek(index)
            assert gif.info["duration"] == SYNTHETIC_DURATION_MS


def test_written_gif_holds_the_pixels_of_frames_of_few_colours_unchanged(
    tmp_path: Path,
) -> None:
    frames = synthetic_frames()

    path = write_gif(frames, tmp_path / "steps.gif", SYNTHETIC_DURATION_MS)

    assert len(frames) == SYNTHETIC_COUNT
    for stored, frame in zip(gif_frames(path), frames, strict=True):
        np.testing.assert_array_equal(stored, frame)


def test_gif_is_written_byte_for_byte_the_same_twice(tmp_path: Path) -> None:
    first = write_gif(synthetic_frames(), tmp_path / "a.gif", SYNTHETIC_DURATION_MS)
    second = write_gif(synthetic_frames(), tmp_path / "b.gif", SYNTHETIC_DURATION_MS)

    assert first.read_bytes() == second.read_bytes()


def test_written_gif_holds_images_their_timing_and_the_loop_count_and_nothing_else(
    tmp_path: Path,
) -> None:
    # A GIF can carry free text only in a comment, plain-text or application
    # extension: none may be present but the application block of the loop.
    path = write_gif(synthetic_frames(), tmp_path / "steps.gif", SYNTHETIC_DURATION_MS)

    extensions, image_count, trailing_bytes = gif_blocks(path.read_bytes())

    labels = [label for label, _ in extensions]
    applications = [first for label, first in extensions if label == GIF_APPLICATION]
    assert image_count == SYNTHETIC_COUNT
    assert trailing_bytes == 0
    assert set(labels) == {GIF_GRAPHIC_CONTROL, GIF_APPLICATION}
    assert labels.count(GIF_GRAPHIC_CONTROL) == SYNTHETIC_COUNT
    assert applications == [GIF_LOOP_APPLICATION]
    assert GIF_LOOP_FOREVER in path.read_bytes()
    with Image.open(path) as gif:
        assert "comment" not in gif.info


def test_write_gif_rejects_an_empty_sequence_of_frames(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one"):
        write_gif([], tmp_path / "none.gif", SYNTHETIC_DURATION_MS)
    assert not (tmp_path / "none.gif").exists()


def test_write_gif_rejects_frames_of_different_sizes(tmp_path: Path) -> None:
    frames = synthetic_frames()
    frames[1] = frames[1][:, :-1]

    with pytest.raises(ValueError, match="same shape"):
        write_gif(frames, tmp_path / "ragged.gif", SYNTHETIC_DURATION_MS)
    assert not (tmp_path / "ragged.gif").exists()


def shows_the_active_beam(pixels: NDArray[np.uint8]) -> NDArray[np.bool_]:
    """Return which RGB pixels, shape (..., 3), have the tint of the active beam."""
    red, green, blue = np.moveaxis(pixels.astype(np.float64), -1, 0)
    shown: NDArray[np.bool_] = red > ACTIVE_BEAM_TINT * np.maximum(green, blue)
    return shown


def with_sections(config: SceneConfig, **sections: dict[str, object]) -> SceneConfig:
    """Return a validated copy of ``config`` with fields of some sections replaced."""
    document = config.model_dump()
    for section, changes in sections.items():
        document[section] |= changes
    return SceneConfig.model_validate(document)


@pytest.fixture(scope="module")
def small_room(room: Room) -> Room:
    """Return the shipped room with an animation of a few small frames."""
    size = {"width_px": TEST_WIDTH_PX, "height_px": TEST_HEIGHT_PX}
    config = with_sections(
        room.scene_config, animation={**size, "frame_count": TEST_FRAME_COUNT}
    )
    return replace(room, scene_config=config)


@pytest.fixture(scope="module")
def small_frames(
    request: pytest.FixtureRequest, small_room: Room
) -> tuple[RgbImage, ...]:
    request.getfixturevalue("opengl")
    return node_frames(small_room)


def test_there_is_one_frame_per_node_shown_of_the_requested_size(
    small_frames: tuple[RgbImage, ...],
) -> None:
    assert len(small_frames) == TEST_FRAME_COUNT
    for frame in small_frames:
        assert frame.shape == (TEST_HEIGHT_PX, TEST_WIDTH_PX, 3)
        assert frame.dtype == np.uint8


def test_frames_differ_from_one_another(small_frames: tuple[RgbImage, ...]) -> None:
    for one, other in combinations(small_frames, 2):
        assert not np.array_equal(one, other)


def test_frames_show_the_first_nodes_of_the_tour_from_the_posed_node(
    small_frames: tuple[RgbImage, ...], small_room: Room
) -> None:
    # The reference is the plain-loop tour and a render at the frame size
    # asked for through the image section instead of the animation section.
    config = small_room.scene_config
    start = config.posed_node
    resized = with_sections(
        config, image={"width_px": TEST_WIDTH_PX, "height_px": TEST_HEIGHT_PX}
    )
    shown = plain_tour(small_room.plan.joints_rad, start)[:TEST_FRAME_COUNT]

    assert shown[0] == start
    for frame, node in zip(small_frames, shown, strict=True):
        expected = render_node(
            small_room.layout, small_room.nodes, small_room.plan, node, resized
        )
        np.testing.assert_array_equal(frame, expected)


def test_every_frame_shows_the_colour_of_the_active_beam(
    small_frames: tuple[RgbImage, ...], small_room: Room
) -> None:
    # The same frames with the active beam given the colour of a plain beam
    # hold no pixel of that tint: nothing else in the picture has it.
    plain_beams = small_room.scene_config.beams.rgba
    unlit = with_sections(small_room.scene_config, beams={"active_rgba": plain_beams})

    unlit_frames = node_frames(replace(small_room, scene_config=unlit))

    for frame, unlit_frame in zip(small_frames, unlit_frames, strict=True):
        assert shows_the_active_beam(frame).any()
        assert not shows_the_active_beam(unlit_frame).any()


def test_gif_of_the_frames_keeps_the_colour_of_the_active_beam(
    small_frames: tuple[RgbImage, ...], tmp_path: Path
) -> None:
    # The beam fills few pixels, so a colour table fitted to the common
    # colours alone would merge its red into the orange of the plain beams.
    path = write_gif(small_frames, tmp_path / "nodes.gif", SYNTHETIC_DURATION_MS)

    stored = gif_frames(path)

    assert len(stored) == TEST_FRAME_COUNT
    for frame in stored:
        assert frame.shape == (TEST_HEIGHT_PX, TEST_WIDTH_PX, 3)
        assert shows_the_active_beam(frame).any()
