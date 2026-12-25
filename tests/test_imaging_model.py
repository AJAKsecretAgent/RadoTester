"""Imaging configuration and model: validation, conversion and shipped geometry.

The file holds mm, degrees and px; the model built from it holds mm, rad and
px. Every comparison states its absolute tolerance and switches the relative
one off.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from pydantic import ValidationError
from scipy.spatial.transform import Rotation

from radotester.imaging.model import (
    ImagingConfig,
    ImagingModel,
    PinholeCamera,
    imaging_model,
    load_imaging_config,
)
from radotester.kinematics.model import RobotModel
from radotester.transforms import FloatArray

# Round-off of rotation-matrix entries built from one axis-angle vector.
ROUND_OFF = 1e-12

# Round-off of positions a few metres from the room origin, in mm.
ROUND_OFF_MM = 1e-9

# Distance within which the shipped file promises every fiducial lies, in mm.
FIDUCIAL_REACH_MM = 30.0

# One real number of every kind the imaging file holds.
NUMBER_FIELDS: list[tuple[Any, ...]] = [
    ("cameras", 0, "pose", "translation_mm", 2),
    ("cameras", 1, "pose", "rotation_vector_deg", 1),
    ("cameras", 0, "source_to_detector_mm"),
    ("cameras", 1, "pixel_pitch_mm"),
    ("cameras", 0, "principal_point_px", 1),
    ("fiducials_mm", 2, 0),
]

# YAML spellings of numbers that are not finite. The last two are plain words:
# YAML reads them as text, which a lenient schema would still turn into floats.
NON_FINITE_YAML = [".nan", ".NaN", ".inf", "-.inf", "nan", "inf"]

# Three fiducials on the line through (1001, 1002, 1003) along (1, 2, 3), at
# steps 0, 1 and 3. They lie far from the origin and their mean is not a
# float, so a check that rounds while centring them takes them for a triangle.
ON_ONE_LINE = [[1001, 1002, 1003], [1002, 1004, 1006], [1004, 1008, 1012]]


def read_yaml(path: Path) -> dict[str, Any]:
    """Return the parsed content of the YAML file at ``path``."""
    with path.open(encoding="utf-8") as stream:
        document: dict[str, Any] = yaml.safe_load(stream)
    return document


def broken(
    document: dict[str, Any], path: tuple[Any, ...], value: Any
) -> dict[str, Any]:
    """Return a deep copy of ``document`` with the entry at ``path`` replaced."""
    copy: dict[str, Any] = yaml.safe_load(yaml.safe_dump(document))
    node: Any = copy
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return copy


def detector_corners_mm(camera: PinholeCamera) -> FloatArray:
    """Return the four outer corners of a detector in the room frame, shape (4, 3)."""
    columns, rows = camera.detector_size_px
    corners_px = np.array(
        [
            [-0.5, -0.5],
            [columns - 0.5, -0.5],
            [-0.5, rows - 0.5],
            [columns - 0.5, rows - 0.5],
        ]
    )
    on_detector_mm = (corners_px - camera.principal_point_px) * camera.pixel_pitch_mm
    corners_camera_mm = np.column_stack(
        [on_detector_mm, np.full(4, camera.source_to_detector_mm), np.ones(4)]
    )
    corners_room_mm: FloatArray = (corners_camera_mm @ camera.T_room_camera.T)[:, :3]
    return corners_room_mm


@pytest.fixture(scope="module")
def imaging_yaml(config_dir: Path) -> dict[str, Any]:
    return read_yaml(config_dir / "imaging.yaml")


@pytest.fixture(scope="module")
def imaging_config(config_dir: Path) -> ImagingConfig:
    return load_imaging_config(config_dir / "imaging.yaml")


# --- Loading and unit conversion --------------------------------------------------


def test_shipped_imaging_configuration_loads(imaging_config: ImagingConfig) -> None:
    first, second = imaging_config.cameras

    assert first.pose.translation_mm == (1500.0, 0.0, 1500.0)
    assert first.pose.rotation_vector_deg == (0.0, -135.0, 0.0)
    assert second.pose.translation_mm == (-1500.0, 0.0, 1500.0)
    assert second.pose.rotation_vector_deg == (0.0, 135.0, 0.0)
    for camera in imaging_config.cameras:
        assert camera.source_to_detector_mm == 3300.0
        assert camera.pixel_pitch_mm == 0.4
        assert camera.principal_point_px == (511.5, 511.5)
        assert camera.detector_size_px == (1024, 1024)
    assert len(imaging_config.fiducials_mm) == 4


def test_camera_poses_keep_mm_and_turn_degrees_into_a_rotation(
    imaging_config: ImagingConfig, imaging: ImagingModel
) -> None:
    for config, camera in zip(imaging_config.cameras, imaging.cameras, strict=True):
        rotation = Rotation.from_rotvec(config.pose.rotation_vector_deg, degrees=True)

        assert np.array_equal(camera.T_room_camera[:3, 3], config.pose.translation_mm)
        np.testing.assert_allclose(
            camera.T_room_camera[:3, :3], rotation.as_matrix(), rtol=0.0, atol=ROUND_OFF
        )
        assert np.array_equal(camera.T_room_camera[3], [0.0, 0.0, 0.0, 1.0])


def test_each_camera_gets_its_own_values(imaging_yaml: dict[str, Any]) -> None:
    # The shipped cameras share their detector geometry, so a model that read
    # every camera from the first entry would go unnoticed without this.
    document = imaging_yaml
    for path, value in [
        (("source_to_detector_mm",), 2500.0),
        (("pixel_pitch_mm",), 0.2),
        (("principal_point_px",), [300.0, 420.5]),
        (("detector_size_px",), [800, 640]),
    ]:
        document = broken(document, ("cameras", 1, *path), value)

    first, second = imaging_model(ImagingConfig.model_validate(document)).cameras

    assert (first.source_to_detector_mm, second.source_to_detector_mm) == (
        3300.0,
        2500.0,
    )
    assert (first.pixel_pitch_mm, second.pixel_pitch_mm) == (0.4, 0.2)
    assert np.array_equal(first.principal_point_px, [511.5, 511.5])
    assert np.array_equal(second.principal_point_px, [300.0, 420.5])
    assert (first.detector_size_px, second.detector_size_px) == (
        (1024, 1024),
        (800, 640),
    )


def test_fiducials_are_kept_in_mm_and_in_order(
    imaging_config: ImagingConfig, imaging: ImagingModel
) -> None:
    assert imaging.fiducials_mm.shape == (4, 3)
    assert np.array_equal(imaging.fiducials_mm, imaging_config.fiducials_mm)
    assert np.array_equal(imaging.fiducials_mm[0], [20.0, 5.0, -10.0])


# --- Shipped geometry -------------------------------------------------------------


def test_sources_sit_above_the_target_on_opposite_sides(imaging: ImagingModel) -> None:
    first_mm, second_mm = (camera.T_room_camera[:3, 3] for camera in imaging.cameras)

    assert first_mm[0] > 0.0 > second_mm[0]
    assert first_mm[2] > 0.0
    assert second_mm[2] > 0.0
    assert first_mm[1] == second_mm[1] == 0.0


@pytest.mark.parametrize("index", [0, 1])
def test_each_central_ray_passes_through_the_room_origin_at_45_degrees(
    imaging: ImagingModel, index: int
) -> None:
    source_mm = imaging.cameras[index].T_room_camera[:3, 3]
    central_ray = imaging.cameras[index].T_room_camera[:3, 2]

    # The origin lies on the ray if the way from the source to the origin has
    # no part across the ray, and ahead of the source if it runs along +z.
    miss_mm = np.cross(central_ray, -source_mm)
    np.testing.assert_allclose(miss_mm, np.zeros(3), rtol=0.0, atol=ROUND_OFF_MM)
    assert central_ray @ -source_mm > 0.0
    straight_down = np.array([0.0, 0.0, -1.0])
    assert central_ray @ straight_down == pytest.approx(np.sqrt(0.5), abs=ROUND_OFF)
    assert central_ray[1] == pytest.approx(0.0, abs=ROUND_OFF)


def test_the_two_central_rays_are_perpendicular(imaging: ImagingModel) -> None:
    first, second = (camera.T_room_camera[:3, 2] for camera in imaging.cameras)

    assert first @ second == pytest.approx(0.0, abs=ROUND_OFF)


@pytest.mark.parametrize("index", [0, 1])
def test_detector_columns_lie_in_the_lateral_plane_and_rows_run_along_room_y(
    imaging: ImagingModel, index: int
) -> None:
    u_axis = imaging.cameras[index].T_room_camera[:3, 0]
    v_axis = imaging.cameras[index].T_room_camera[:3, 1]

    assert u_axis[1] == pytest.approx(0.0, abs=ROUND_OFF)
    np.testing.assert_allclose(v_axis, [0.0, 1.0, 0.0], rtol=0.0, atol=ROUND_OFF)


@pytest.mark.parametrize("index", [0, 1])
def test_detectors_lie_beyond_the_target_and_clear_of_the_floor(
    imaging: ImagingModel, arm: RobotModel, index: int
) -> None:
    camera = imaging.cameras[index]
    source_mm = camera.T_room_camera[:3, 3]
    floor_z_mm = arm.T_room_base[2, 3]

    corners_mm = detector_corners_mm(camera)

    assert camera.source_to_detector_mm > np.linalg.norm(source_mm)
    assert np.all(corners_mm[:, 2] > floor_z_mm)
    assert np.all(corners_mm[:, 2] < 0.0)
    # Hand-derived: the detector centre is 3300 mm down the 45 degree ray from
    # a source 1500 mm up, and its lower edge a further half detector width of
    # 512 px times 0.4 mm, also at 45 degrees, below that.
    lowest_mm = 1500.0 - (3300.0 + 512 * 0.4) * np.sqrt(0.5)
    assert corners_mm[:, 2].min() == pytest.approx(lowest_mm, abs=ROUND_OFF_MM)


def test_shipped_fiducials_are_near_the_target_and_span_space(
    imaging: ImagingModel,
) -> None:
    centred_mm = imaging.fiducials_mm - imaging.fiducials_mm.mean(axis=0)

    assert np.all(np.linalg.norm(imaging.fiducials_mm, axis=1) <= FIDUCIAL_REACH_MM)
    assert np.linalg.matrix_rank(centred_mm) == 3


# --- Immutability and shape checks ------------------------------------------------


def test_model_arrays_are_read_only(imaging: ImagingModel) -> None:
    arrays = [imaging.fiducials_mm]
    for camera in imaging.cameras:
        arrays += [camera.T_room_camera, camera.principal_point_px]

    for array in arrays:
        with pytest.raises(ValueError, match="read-only"):
            array[...] = 1.0


def test_model_arrays_are_copies_of_what_was_passed_in() -> None:
    pose = np.eye(4)
    principal_point_px = np.array([10.0, 20.0])
    fiducials_mm = np.eye(3)

    camera = PinholeCamera(pose, 1000.0, 0.5, principal_point_px, (64, 48))
    model = ImagingModel((camera, camera), fiducials_mm)
    pose += 1.0
    principal_point_px += 1.0
    fiducials_mm += 1.0

    assert np.array_equal(camera.T_room_camera, np.eye(4))
    assert np.array_equal(camera.principal_point_px, [10.0, 20.0])
    assert np.array_equal(model.fiducials_mm, np.eye(3))


def test_camera_stores_its_detector_size_as_a_tuple_when_given_a_list() -> None:
    size_px = [64, 48]

    camera = PinholeCamera(np.eye(4), 1000.0, 0.5, np.array([10.0, 20.0]), size_px)
    size_px.append(32)

    assert isinstance(camera.detector_size_px, tuple)
    assert camera.detector_size_px == (64, 48)


def test_imaging_model_stores_its_cameras_as_a_tuple_when_given_a_list() -> None:
    first = PinholeCamera(np.eye(4), 1000.0, 0.5, np.array([10.0, 20.0]), (64, 48))
    second = PinholeCamera(np.eye(4), 900.0, 0.4, np.array([30.0, 40.0]), (32, 24))
    cameras = [first, second]

    model = ImagingModel(cameras, np.eye(3))
    cameras.append(first)

    assert isinstance(model.cameras, tuple)
    assert len(model.cameras) == 2
    assert model.cameras[0] is first
    assert model.cameras[1] is second


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_model_arrays_must_be_finite(value: float) -> None:
    pose = np.eye(4)
    pose[0, 3] = value
    camera = PinholeCamera(np.eye(4), 1000.0, 0.5, np.array([10.0, 20.0]), (64, 48))

    with pytest.raises(ValueError, match="must be finite") as raised:
        PinholeCamera(pose, 1000.0, 0.5, np.array([10.0, 20.0]), (64, 48))
    assert str(raised.value) == "T_room_camera: every value must be finite"
    with pytest.raises(ValueError, match="must be finite") as raised:
        PinholeCamera(np.eye(4), 1000.0, 0.5, np.array([10.0, value]), (64, 48))
    assert str(raised.value) == "principal_point_px: every value must be finite"
    with pytest.raises(ValueError, match="must be finite") as raised:
        ImagingModel((camera, camera), np.full((3, 3), value))
    assert str(raised.value) == "fiducials_mm: every value must be finite"


@pytest.mark.parametrize(
    ("pose_shape", "principal_shape", "message"),
    [
        ((3, 4), (2,), "T_room_camera: expected shape (4, 4), got (3, 4)"),
        ((4, 4), (3,), "principal_point_px: expected shape (2,), got (3,)"),
        ((4, 4), (1, 2), "principal_point_px: expected shape (2,), got (1, 2)"),
    ],
)
def test_camera_rejects_wrong_shapes(
    pose_shape: tuple[int, ...], principal_shape: tuple[int, ...], message: str
) -> None:
    with pytest.raises(ValueError, match="expected shape") as raised:
        PinholeCamera(
            np.zeros(pose_shape), 1000.0, 0.5, np.zeros(principal_shape), (64, 48)
        )
    assert str(raised.value) == message


@pytest.mark.parametrize("shape", [(4, 2), (3,), (2, 4, 3)])
def test_imaging_model_rejects_fiducials_that_are_not_rows_of_3(
    imaging: ImagingModel, shape: tuple[int, ...]
) -> None:
    with pytest.raises(ValueError, match="expected shape") as raised:
        ImagingModel(imaging.cameras, np.zeros(shape))
    assert str(raised.value) == f"fiducials_mm: expected shape (-1, 3), got {shape}"


def test_loaded_configuration_cannot_be_changed(imaging_config: ImagingConfig) -> None:
    assert isinstance(imaging_config.cameras, tuple)
    assert isinstance(imaging_config.fiducials_mm, tuple)
    assert all(isinstance(point, tuple) for point in imaging_config.fiducials_mm)
    assert isinstance(imaging_config.cameras[0].detector_size_px, tuple)
    assert isinstance(hash(imaging_config), int)
    with pytest.raises(ValidationError, match="frozen"):
        imaging_config.cameras[0].pixel_pitch_mm = 1.0


# --- Validation -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("unknown_key",), 1),
        (("cameras", 0, "extra"), 1.0),
        (("cameras", 0, "pose", "extra"), 1.0),
        (("cameras", 1, "source_to_detector_mm"), 0.0),
        (("cameras", 1, "source_to_detector_mm"), -3300.0),
        (("cameras", 0, "pixel_pitch_mm"), 0.0),
        (("cameras", 0, "pixel_pitch_mm"), -0.4),
        (("cameras", 0, "detector_size_px"), [0, 1024]),
        (("cameras", 0, "detector_size_px"), [1024, 0]),
        (("cameras", 0, "detector_size_px"), [1024, -1024]),
        (("cameras", 0, "detector_size_px"), [1024.5, 1024]),
        (("cameras", 0, "detector_size_px"), [1024]),
        (("cameras", 0, "detector_size_px"), [1024, 1024, 1]),
        (("cameras", 0, "principal_point_px"), [511.5]),
        (("cameras", 0, "principal_point_px"), [511.5, 511.5, 0.0]),
        (("cameras", 0, "pose", "translation_mm"), [1500.0, 0.0]),
        (("cameras", 0, "pose", "rotation_vector_deg"), "down"),
        (("fiducials_mm", 0), [20.0, 5.0]),
        (("fiducials_mm", 0), [20.0, 5.0, -10.0, 1.0]),
    ],
)
def test_invalid_imaging_configuration_is_rejected(
    imaging_yaml: dict[str, Any], path: tuple[Any, ...], value: Any
) -> None:
    with pytest.raises(ValidationError):
        ImagingConfig.model_validate(broken(imaging_yaml, path, value))


@pytest.mark.parametrize(
    "missing",
    [
        ("cameras",),
        ("fiducials_mm",),
        ("cameras", 0, "pose"),
        ("cameras", 0, "source_to_detector_mm"),
        ("cameras", 0, "pixel_pitch_mm"),
        ("cameras", 0, "principal_point_px"),
        ("cameras", 0, "detector_size_px"),
    ],
)
def test_missing_key_is_rejected(
    imaging_yaml: dict[str, Any], missing: tuple[Any, ...]
) -> None:
    document: dict[str, Any] = yaml.safe_load(yaml.safe_dump(imaging_yaml))
    node: Any = document
    for key in missing[:-1]:
        node = node[key]
    del node[missing[-1]]

    with pytest.raises(ValidationError, match="Field required"):
        ImagingConfig.model_validate(document)


@pytest.mark.parametrize("count", [0, 1])
def test_fewer_than_two_cameras_are_rejected(
    imaging_yaml: dict[str, Any], count: int
) -> None:
    cameras = imaging_yaml["cameras"][:count]

    with pytest.raises(ValidationError) as raised:
        ImagingConfig.model_validate(broken(imaging_yaml, ("cameras",), cameras))
    complaints = [(error["type"], error["loc"]) for error in raised.value.errors()]
    assert complaints == [("too_short", ("cameras",))]


def test_a_third_camera_is_accepted(imaging_yaml: dict[str, Any]) -> None:
    cameras = [*imaging_yaml["cameras"], imaging_yaml["cameras"][0]]

    config = ImagingConfig.model_validate(broken(imaging_yaml, ("cameras",), cameras))

    assert len(imaging_model(config).cameras) == 3


@pytest.mark.parametrize("count", [0, 1, 2])
def test_fewer_than_three_fiducials_are_rejected(
    imaging_yaml: dict[str, Any], count: int
) -> None:
    fiducials = imaging_yaml["fiducials_mm"][:count]

    with pytest.raises(ValidationError) as raised:
        ImagingConfig.model_validate(broken(imaging_yaml, ("fiducials_mm",), fiducials))
    complaints = [(error["type"], error["loc"]) for error in raised.value.errors()]
    assert complaints == [("too_short", ("fiducials_mm",))]


@pytest.mark.parametrize(
    "fiducials",
    [
        ON_ONE_LINE,
        [*ON_ONE_LINE, [1011, 1022, 1033]],
        [[5, 5, 5], [5, 5, 5], [5, 5, 5]],
        [[5, 5, 5], [5, 5, 5], [7, 5, 9], [6, 5, 7]],
    ],
)
def test_fiducials_on_one_line_are_rejected(
    imaging_yaml: dict[str, Any], fiducials: list[list[int]]
) -> None:
    document = broken(imaging_yaml, ("fiducials_mm",), fiducials)

    with pytest.raises(ValidationError, match="must not all lie on one line"):
        ImagingConfig.model_validate(document)


@pytest.mark.parametrize("height_mm", [20.0, 1.0e-3])
def test_three_fiducials_off_one_line_are_accepted(
    imaging_yaml: dict[str, Any], height_mm: float
) -> None:
    # A triangle, however thin, fixes an orientation; only an exact line does not.
    fiducials = [*ON_ONE_LINE[:2], [1004.0, 1008.0, 1012.0 + height_mm]]

    config = ImagingConfig.model_validate(
        broken(imaging_yaml, ("fiducials_mm",), fiducials)
    )

    assert len(config.fiducials_mm) == 3


@pytest.mark.parametrize("spelling", NON_FINITE_YAML)
@pytest.mark.parametrize("path", NUMBER_FIELDS)
def test_number_that_is_not_finite_is_rejected(
    imaging_yaml: dict[str, Any], tmp_path: Path, path: tuple[Any, ...], spelling: str
) -> None:
    # Checked twice: as the value itself handed to the schema, and written out
    # to a file and read back through the loader.
    document = broken(imaging_yaml, path, yaml.safe_load(spelling))
    written = tmp_path / "imaging.yaml"
    written.write_text(yaml.safe_dump(document), encoding="utf-8")

    with pytest.raises(ValidationError, match="finite number"):
        ImagingConfig.model_validate(document)
    with pytest.raises(ValidationError, match="finite number"):
        load_imaging_config(written)
