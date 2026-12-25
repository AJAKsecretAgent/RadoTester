"""Configuration files: validation on load and unit conversion at the boundary.

Files hold mm and degrees; the models built from them hold mm and rad. Every
comparison states its absolute tolerance and switches the relative one off.
"""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from pydantic import ValidationError
from scipy.spatial.transform import Rotation

from radotester.configio import ConfigModel, PoseConfig
from radotester.coverage.config import load_coverage_config
from radotester.diagnose.settings import load_diagnosis_config
from radotester.dose.model import load_dose_config
from radotester.errors.faults import load_faults_config
from radotester.imaging.model import load_imaging_config
from radotester.kinematics.model import (
    JOINT_COUNT,
    IKSettings,
    RobotConfig,
    RobotModel,
    ik_settings,
    load_robot_config,
    robot_model,
)
from radotester.montecarlo.budget import load_error_budget_config
from radotester.nodes.nodeset import load_node_config
from radotester.qa.tolerances import load_qa_config
from radotester.viz.figures_config import load_figures_config
from radotester.viz.scene_config import load_scene_config

# Round-off of converting an angle of a few hundred degrees to rad and back.
ROUND_OFF_DEG = 1e-10

# Round-off of rotation-matrix entries built from one axis-angle vector.
ROUND_OFF = 1e-12

Loader = Callable[[Path], ConfigModel]
LOADERS: dict[str, Loader] = {
    "robot.yaml": load_robot_config,
    "nodes.yaml": load_node_config,
    "imaging.yaml": load_imaging_config,
    "scene.yaml": load_scene_config,
    "figures.yaml": load_figures_config,
    "dose.yaml": load_dose_config,
    "errors.yaml": load_error_budget_config,
    "qa_tolerances.yaml": load_qa_config,
    "faults.yaml": load_faults_config,
    "coverage.yaml": load_coverage_config,
    "diagnosis.yaml": load_diagnosis_config,
}

# One real number of every kind the robot and node files hold: table entries,
# joint limits, poses, solver settings, seeds, distances and directions.
NUMBER_FIELDS: list[tuple[str, tuple[Any, ...]]] = [
    ("robot.yaml", ("joints", 2, "a_mm")),
    ("robot.yaml", ("joints", 3, "alpha_deg")),
    ("robot.yaml", ("joints", 1, "lower_deg")),
    ("robot.yaml", ("joints", 1, "upper_deg")),
    ("robot.yaml", ("base", "translation_mm", 1)),
    ("robot.yaml", ("tool", "rotation_vector_deg", 0)),
    ("robot.yaml", ("ik", "position_tolerance_mm")),
    ("robot.yaml", ("ik", "rotation_weight_mm_per_rad")),
    ("robot.yaml", ("ik", "seeds_deg", 0, 1)),
    ("nodes.yaml", ("source_to_target_mm",)),
    ("nodes.yaml", ("couch", "top_z_mm")),
    ("nodes.yaml", ("couch", "clearance_mm")),
    ("nodes.yaml", ("imager_keep_out_half_angle_deg",)),
    ("nodes.yaml", ("posture_clearance_mm",)),
]

# The starting postures the node plan was first made with, in degrees. They
# must stay first and in this order: a node whose posture from one of them is
# clear of the room keeps that posture, whatever is added after them.
ORIGINAL_SEEDS_DEG = (
    (0.0, 20.0, -100.0, 0.0, 60.0, 0.0),
    (0.0, 20.0, -100.0, 0.0, -60.0, 0.0),
    (0.0, 0.0, -90.0, 90.0, 60.0, 0.0),
    (0.0, 0.0, -90.0, -90.0, 60.0, 0.0),
    (0.0, 40.0, -120.0, 180.0, 60.0, 0.0),
)

# YAML spellings of numbers that are not finite. The last two are plain words:
# YAML reads them as text, which a lenient schema would still turn into floats.
NON_FINITE_YAML = [".nan", ".NaN", ".inf", "-.inf", "nan", "inf"]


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


def mutable_containers(value: object, where: str) -> list[str]:
    """Return where a loaded configuration holds a container that can be changed."""
    if isinstance(value, ConfigModel):
        return [
            found
            for name in type(value).model_fields
            for found in mutable_containers(getattr(value, name), f"{where}.{name}")
        ]
    if isinstance(value, tuple):
        return [
            found
            for index, item in enumerate(value)
            for found in mutable_containers(item, f"{where}[{index}]")
        ]
    return [where] if isinstance(value, list | dict | set | np.ndarray) else []


@pytest.fixture(scope="module")
def robot_yaml(config_dir: Path) -> dict[str, Any]:
    return read_yaml(config_dir / "robot.yaml")


@pytest.fixture(scope="module")
def robot_config(config_dir: Path) -> RobotConfig:
    return load_robot_config(config_dir / "robot.yaml")


# --- Loading and unit conversion --------------------------------------------------


def test_shipped_robot_configuration_loads(robot_config: RobotConfig) -> None:
    assert robot_config.convention == "modified_dh"
    assert len(robot_config.joints) == JOINT_COUNT


@pytest.mark.parametrize(
    ("model_field", "config_field"),
    [
        ("alpha_rad", "alpha_deg"),
        ("theta_offset_rad", "theta_offset_deg"),
        ("joint_lower_rad", "lower_deg"),
        ("joint_upper_rad", "upper_deg"),
    ],
)
def test_joint_angles_are_converted_to_radians(
    robot_config: RobotConfig, model_field: str, config_field: str
) -> None:
    model = robot_model(robot_config)
    degrees = [getattr(joint, config_field) for joint in robot_config.joints]

    np.testing.assert_allclose(
        np.rad2deg(getattr(model, model_field)), degrees, rtol=0.0, atol=ROUND_OFF_DEG
    )


def test_a_half_turn_limit_becomes_pi(robot_config: RobotConfig) -> None:
    # An anchor that does not lean on numpy's own conversion: the base joint of
    # the shipped arm may turn half a turn either way.
    model = robot_model(robot_config)

    assert robot_config.joints[0].lower_deg == -180.0
    assert robot_config.joints[0].upper_deg == 180.0
    assert model.joint_lower_rad[0] == pytest.approx(-np.pi, abs=ROUND_OFF)
    assert model.joint_upper_rad[0] == pytest.approx(np.pi, abs=ROUND_OFF)


@pytest.mark.parametrize("field", ["a_mm", "d_mm"])
def test_link_lengths_are_kept_in_mm(robot_config: RobotConfig, field: str) -> None:
    model = robot_model(robot_config)

    assert np.array_equal(
        getattr(model, field), [getattr(joint, field) for joint in robot_config.joints]
    )


@pytest.mark.parametrize(
    ("model_field", "config_field"),
    [("T_room_base", "base"), ("T_flange_tool", "tool")],
)
def test_poses_keep_mm_and_turn_degrees_into_a_rotation(
    robot_config: RobotConfig, model_field: str, config_field: str
) -> None:
    transform = getattr(robot_model(robot_config), model_field)
    pose = getattr(robot_config, config_field)

    rotation = Rotation.from_rotvec(pose.rotation_vector_deg, degrees=True)
    assert np.array_equal(transform[:3, 3], pose.translation_mm)
    np.testing.assert_allclose(
        transform[:3, :3], rotation.as_matrix(), rtol=0.0, atol=ROUND_OFF
    )
    assert np.array_equal(transform[3], [0.0, 0.0, 0.0, 1.0])


def test_solver_settings_are_carried_over_with_seeds_in_radians(
    robot_config: RobotConfig,
) -> None:
    settings = ik_settings(robot_config)

    for name in (
        "position_tolerance_mm",
        "rotation_tolerance_rad",
        "rotation_weight_mm_per_rad",
        "step_tolerance",
        "max_evaluations",
    ):
        assert getattr(settings, name) == getattr(robot_config.ik, name)
    # The shipped settings must differ from one another for a mix-up to show.
    assert len({*vars(robot_config.ik).values()}) == len(vars(robot_config.ik))
    np.testing.assert_allclose(
        np.rad2deg(settings.seeds_rad),
        robot_config.ik.seeds_deg,
        rtol=0.0,
        atol=ROUND_OFF_DEG,
    )


def test_original_seed_postures_stay_first_and_in_order(
    robot_config: RobotConfig,
) -> None:
    seeds_deg = robot_config.ik.seeds_deg

    assert seeds_deg[: len(ORIGINAL_SEEDS_DEG)] == ORIGINAL_SEEDS_DEG
    assert len(set(seeds_deg)) == len(seeds_deg)


def test_pose_config_builds_the_transform() -> None:
    pose = PoseConfig(
        translation_mm=(1.0, 2.0, 3.0), rotation_vector_deg=(0.0, 0.0, 90.0)
    )

    transform = pose.transform()

    assert np.array_equal(transform[:3, 3], [1.0, 2.0, 3.0])
    np.testing.assert_allclose(
        transform[:3, :3] @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], rtol=0.0, atol=ROUND_OFF
    )
    assert np.array_equal(transform[3], [0.0, 0.0, 0.0, 1.0])


# --- Immutability -----------------------------------------------------------------


def test_model_arrays_are_read_only(robot_config: RobotConfig) -> None:
    model = robot_model(robot_config)

    for name in vars(model):
        with pytest.raises(ValueError, match="read-only"):
            getattr(model, name)[...] = 1.0


def test_solver_seeds_are_read_only(robot_config: RobotConfig) -> None:
    settings = ik_settings(robot_config)

    with pytest.raises(ValueError, match="read-only"):
        settings.seeds_rad[0, 0] = 1.0


@pytest.mark.parametrize("file_name", LOADERS)
def test_loaded_configuration_holds_no_changeable_container(
    config_dir: Path, file_name: str
) -> None:
    config = LOADERS[file_name](config_dir / file_name)

    assert mutable_containers(config, file_name) == []
    assert isinstance(hash(config), int)


def test_configuration_sequences_are_tuples(robot_config: RobotConfig) -> None:
    assert isinstance(robot_config.joints, tuple)
    assert isinstance(robot_config.ik.seeds_deg, tuple)
    assert all(isinstance(seed, tuple) for seed in robot_config.ik.seeds_deg)
    assert isinstance(robot_config.base.translation_mm, tuple)
    assert not hasattr(robot_config.joints, "append")


def test_configuration_fields_cannot_be_reassigned(robot_config: RobotConfig) -> None:
    with pytest.raises(ValidationError, match="frozen"):
        robot_config.convention = "modified_dh"
    with pytest.raises(ValidationError, match="frozen"):
        robot_config.joints[0].a_mm = 1.0


# --- Validation -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("convention",), "standard_dh"),
        (("unknown_key",), 1),
        (("joints", 0, "lower_deg"), 180.0),
        (("joints", 0, "lower_deg"), 181.0),
        (("joints", 0, "extra"), 1.0),
        (("ik", "position_tolerance_mm"), 0.0),
        (("ik", "rotation_tolerance_rad"), 0.0),
        (("ik", "rotation_weight_mm_per_rad"), 0.0),
        (("ik", "step_tolerance"), 0.0),
        (("ik", "max_evaluations"), 0),
        (("ik", "max_evaluations"), 200.5),
        (("ik", "seeds_deg"), []),
        (("ik", "seeds_deg"), [[0, 0, 0, 0, 0]]),
        (("ik", "seeds_deg"), [[0, 0, 0, 0, 0, 0, 0]]),
        (("base", "translation_mm"), [0.0, 0.0]),
        (("tool", "rotation_vector_deg"), "north"),
    ],
)
def test_invalid_robot_configuration_is_rejected(
    robot_yaml: dict[str, Any], path: tuple[Any, ...], value: Any
) -> None:
    with pytest.raises(ValidationError):
        RobotConfig.model_validate(broken(robot_yaml, path, value))


def test_coinciding_joint_limits_are_rejected(robot_yaml: dict[str, Any]) -> None:
    # Every shipped seed holds the base joint at zero, so limits of zero and
    # zero leave the seeds acceptable and only the limits themselves at fault.
    assert all(seed[0] == 0 for seed in robot_yaml["ik"]["seeds_deg"])
    document = broken(robot_yaml, ("joints", 0, "lower_deg"), 0.0)
    document = broken(document, ("joints", 0, "upper_deg"), 0.0)

    with pytest.raises(ValidationError, match="lower limit must be below"):
        RobotConfig.model_validate(document)


@pytest.mark.parametrize("angle_deg", [999, -999])
def test_seed_outside_the_joint_limits_is_rejected(
    robot_yaml: dict[str, Any], angle_deg: int
) -> None:
    seeds_deg = [[0, 0, 0, 0, 0, angle_deg]]

    with pytest.raises(ValidationError, match="IK seed must lie within"):
        RobotConfig.model_validate(broken(robot_yaml, ("ik", "seeds_deg"), seeds_deg))


def test_seeds_on_the_joint_limits_are_accepted(robot_yaml: dict[str, Any]) -> None:
    lower_deg = [joint["lower_deg"] for joint in robot_yaml["joints"]]
    upper_deg = [joint["upper_deg"] for joint in robot_yaml["joints"]]
    document = broken(robot_yaml, ("ik", "seeds_deg"), [lower_deg, upper_deg])

    config = RobotConfig.model_validate(document)

    assert config.ik.seeds_deg == (tuple(lower_deg), tuple(upper_deg))


@pytest.mark.parametrize(
    ("count", "complaint"),
    [(JOINT_COUNT - 1, "too_short"), (JOINT_COUNT + 1, "too_long")],
)
def test_wrong_joint_count_is_rejected(
    robot_yaml: dict[str, Any], count: int, complaint: str
) -> None:
    joints = (robot_yaml["joints"] * 2)[:count]

    with pytest.raises(ValidationError) as raised:
        RobotConfig.model_validate(broken(robot_yaml, ("joints",), joints))
    # The table itself must be refused for its length, before anything that
    # depends on six joints gets to trip over it.
    complaints = [(error["type"], error["loc"]) for error in raised.value.errors()]
    assert complaints == [(complaint, ("joints",))]


@pytest.mark.parametrize("spelling", NON_FINITE_YAML)
@pytest.mark.parametrize(("file_name", "path"), NUMBER_FIELDS)
def test_number_that_is_not_finite_is_rejected(
    config_dir: Path,
    tmp_path: Path,
    file_name: str,
    path: tuple[Any, ...],
    spelling: str,
) -> None:
    # Checked twice: as the value itself handed to the schema, and written out
    # to a file and read back through the loader.
    document = broken(read_yaml(config_dir / file_name), path, yaml.safe_load(spelling))
    schema = type(LOADERS[file_name](config_dir / file_name))
    written = tmp_path / file_name
    written.write_text(yaml.safe_dump(document), encoding="utf-8")

    with pytest.raises(ValidationError, match="finite number"):
        schema.model_validate(document)
    with pytest.raises(ValidationError, match="finite number"):
        LOADERS[file_name](written)


def test_yaml_spellings_cover_nan_and_both_infinities() -> None:
    values = [yaml.safe_load(spelling) for spelling in NON_FINITE_YAML]
    floats = [value for value in values if isinstance(value, float)]

    assert any(np.isnan(value) for value in floats)
    assert float("inf") in floats
    assert float("-inf") in floats
    assert "nan" in values


def test_loading_reports_invalid_files(
    tmp_path: Path, robot_yaml: dict[str, Any]
) -> None:
    path = tmp_path / "robot.yaml"
    path.write_text(yaml.safe_dump(broken(robot_yaml, ("convention",), "other")))

    with pytest.raises(ValidationError):
        load_robot_config(path)


# --- Shape checks of the models ---------------------------------------------------


@pytest.mark.parametrize(
    ("field", "shape", "message"),
    [
        ("a_mm", (5,), "a_mm: expected shape (6,), got (5,)"),
        ("d_mm", (5,), "d_mm: expected shape (6,), got (5,)"),
        ("alpha_rad", (7,), "alpha_rad: expected shape (6,), got (7,)"),
        ("theta_offset_rad", (), "theta_offset_rad: expected shape (6,), got ()"),
        ("joint_lower_rad", (1, 6), "joint_lower_rad: expected shape (6,), got (1, 6)"),
        ("joint_upper_rad", (3,), "joint_upper_rad: expected shape (6,), got (3,)"),
        ("T_room_base", (3, 3), "T_room_base: expected shape (4, 4), got (3, 3)"),
        ("T_flange_tool", (4,), "T_flange_tool: expected shape (4, 4), got (4,)"),
    ],
)
def test_robot_model_names_the_array_of_the_wrong_shape(
    arm: RobotModel, field: str, shape: tuple[int, ...], message: str
) -> None:
    with pytest.raises(ValueError, match="expected shape") as raised:
        replace(arm, **{field: np.zeros(shape)})
    assert str(raised.value) == message


@pytest.mark.parametrize("shape", [(6,), (2, 5), (1, 2, 6)])
def test_solver_settings_reject_a_seed_table_of_the_wrong_shape(
    ik: IKSettings, shape: tuple[int, ...]
) -> None:
    with pytest.raises(ValueError, match="expected shape") as raised:
        replace(ik, seeds_rad=np.zeros(shape))
    assert str(raised.value) == f"seeds_rad: expected shape (-1, 6), got {shape}"
