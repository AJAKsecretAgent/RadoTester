"""The QA test models: tolerances, the gamma index, the five tests and their suite.

Lengths in mm, angles in rad. References are hand calculations, the numbers
of the YAML file read here without the library, or plain code written here;
every comparison states its absolute tolerance.
"""

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from pydantic import ValidationError
from scipy.spatial.transform import Rotation

from radotester.errors.imaging import LocalizationNoise
from radotester.errors.state import MachineState
from radotester.qa.checks import (
    QAProgram,
    SuiteNoise,
    ball_target_check,
    ball_target_offset_mm,
    ball_target_pair,
    delivery_qa_check,
    draw_suite_noise,
    end_to_end_check,
    laser_coincidence_check,
    path_verification_check,
    qa_program,
    run_suite,
)
from radotester.qa.gamma import GammaCriteria, gamma_index, gamma_pass_percent
from radotester.qa.result import QAResult, QATest
from radotester.qa.tolerances import QAConfig, load_qa_config
from radotester.room import Room
from radotester.simulation import Simulator, planned_target_pose, simulate_e2e
from radotester.transforms import FloatArray

SEED = 7411

# Round-off of a miss or an offset of a few mm computed through the chain of
# 4x4 transforms and one least-squares solve.
ROUND_OFF_MM = 1e-9

# The planned postures reach their nodes to the tolerance of the inverse
# kinematics (1e-6 mm, 1e-9 rad over 800 mm), which bounds how well a
# reference built from the node set itself can agree with the arm.
PLAN_TOL_MM = 1e-5

# A rigid shift of the beams is read back from films with 1 mm pixels to this
# tolerance; tests/test_simulation.py measures and explains it.
FILM_TOL_MM = 0.025

# Relative step used to place a limit just above or just below a value.
JUST = 1e-9

CRITERIA = GammaCriteria(
    dose_fraction=0.02, distance_mm=2.0, low_dose_threshold=0.10, search_step_mm=0.2
)


@pytest.fixture(scope="module")
def config(config_dir: Path) -> QAConfig:
    return load_qa_config(config_dir / "qa_tolerances.yaml")


@pytest.fixture(scope="module")
def program(simulator: Simulator, config: QAConfig) -> QAProgram:
    return qa_program(simulator, config)


@pytest.fixture(scope="module")
def nominal(room: Room) -> MachineState:
    return MachineState.nominal(len(room.imaging.cameras))


@pytest.fixture(scope="module")
def noise(program: QAProgram) -> SuiteNoise:
    return draw_suite_noise(program, np.random.default_rng(SEED))


@pytest.fixture
def qa_yaml(config_dir: Path) -> dict[str, Any]:
    document: dict[str, Any] = yaml.safe_load(
        (config_dir / "qa_tolerances.yaml").read_text(encoding="utf-8")
    )
    return document


def with_bias(state: MachineState, bias_mm: Any) -> MachineState:
    return replace(
        state, imaging=replace(state.imaging, registration_bias_mm=np.array(bias_mm))
    )


def with_arm(state: MachineState, **fields: Any) -> MachineState:
    return replace(state, arm=replace(state.arm, **fields))


def with_encoder_offset(state: MachineState, joint: int, rad: float) -> MachineState:
    offset = np.zeros(6)
    offset[joint] = rad
    return with_arm(state, encoder_offset_rad=offset)


def with_limits(program: QAProgram, test: str, **limits: float) -> QAProgram:
    """Return ``program`` with settings of one test replaced, unvalidated."""
    section = getattr(program.config, test).model_copy(update=limits)
    return replace(program, config=program.config.model_copy(update={test: section}))


# --- Tolerances ---------------------------------------------------------------


def test_shipped_tolerances_are_those_of_the_report(config: QAConfig) -> None:
    assert config.ball_target.tolerance_mm == 0.95
    assert config.end_to_end.tolerance_mm == 0.95
    assert config.laser_coincidence.preferred_mm == 0.5
    assert config.laser_coincidence.acceptable_mm == 1.0
    assert config.path_verification.node_mm == 0.5
    assert config.path_verification.preferred_rms_mm == 0.3
    assert config.path_verification.acceptable_rms_mm == 0.5
    assert config.delivery_qa.gamma.dose_percent == 2.0
    assert config.delivery_qa.gamma.distance_mm == 2.0
    assert config.delivery_qa.pass_percent == 90.0


def test_shipped_intervals_are_daily_monthly_quarterly_and_annual(
    config: QAConfig,
) -> None:
    intervals = [getattr(config, test).interval_days for test in QATest]

    assert intervals == [1, 30, 91, 365, 30]


def test_gamma_criteria_hold_the_dose_criterion_as_a_fraction(
    config: QAConfig, qa_yaml: dict[str, Any]
) -> None:
    written = qa_yaml["delivery_qa"]["gamma"]

    criteria = config.delivery_qa.gamma.criteria()

    assert criteria.dose_fraction == pytest.approx(0.02, abs=1e-15)
    assert criteria.distance_mm == written["distance_mm"]
    assert criteria.low_dose_threshold == written["low_dose_threshold"] == 0.10
    assert criteria.search_step_mm == written["search_step_mm"]


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("ball_target", "tolerance_mm"), 0.0),
        (("ball_target", "tolerance_mm"), -0.95),
        (("ball_target", "interval_days"), 0),
        (("ball_target", "candidate_count"), 0),
        (("ball_target", "candidate_count"), 2.5),
        (("end_to_end", "tolerance_mm"), "tight"),
        (("laser_coincidence", "preferred_mm"), 1.5),
        (("laser_coincidence", "node"), -1),
        (("path_verification", "preferred_rms_mm"), 0.6),
        (("path_verification", "node_mm"), 0.0),
        (("delivery_qa", "pass_percent"), 100.0),
        (("delivery_qa", "pass_percent"), 0.0),
        (("delivery_qa", "gamma", "dose_percent"), 0.0),
        (("delivery_qa", "gamma", "low_dose_threshold"), 1.0),
        (("delivery_qa", "gamma", "low_dose_threshold"), -0.1),
        (("delivery_qa", "gamma", "search_step_mm"), 2.5),
        (("delivery_qa", "gamma", "unknown"), 1.0),
        (("delivery_qa", "gamma", "distance_mm"), float("nan")),
    ],
)
def test_bad_tolerance_values_are_rejected(
    qa_yaml: dict[str, Any], tmp_path: Path, path: tuple[str, ...], value: Any
) -> None:
    section = qa_yaml
    for key in path[:-1]:
        section = section[key]
    section[path[-1]] = value
    written = tmp_path / "qa_tolerances.yaml"
    written.write_text(yaml.safe_dump(qa_yaml), encoding="utf-8")

    with pytest.raises(ValidationError):
        load_qa_config(written)


def test_a_missing_test_is_rejected(qa_yaml: dict[str, Any]) -> None:
    del qa_yaml["path_verification"]

    with pytest.raises(ValidationError):
        QAConfig.model_validate(qa_yaml)


@pytest.mark.parametrize(
    "changes",
    [
        {"dose_fraction": 0.0},
        {"distance_mm": -2.0},
        {"search_step_mm": float("inf")},
        {"low_dose_threshold": 1.0},
        {"low_dose_threshold": -0.01},
    ],
)
def test_gamma_criteria_reject_bad_values(changes: dict[str, float]) -> None:
    with pytest.raises(ValueError, match=next(iter(changes))):
        replace(CRITERIA, **changes)


# --- Gamma index --------------------------------------------------------------


def edge_film(edge_column: int) -> FloatArray:
    """Return a 21 x 41 film: dose 1.0 left of ``edge_column``, 0.5 from it on."""
    film = np.full((21, 41), 0.5)
    film[:, :edge_column] = 1.0
    return film


def test_identical_doses_pass_everywhere_with_gamma_zero() -> None:
    dose = edge_film(20)

    gamma = gamma_index(dose, dose, 1.0, CRITERIA)

    assert np.array_equal(gamma, np.zeros(dose.shape))
    assert gamma_pass_percent([gamma]) == 100.0


@pytest.mark.parametrize(
    ("scale", "expected_gamma", "expected_percent"),
    [(1.03, 1.5, 0.0), (1.01, 0.5, 100.0), (0.97, 1.5, 0.0), (0.99, 0.5, 100.0)],
)
def test_uniform_dose_scaled_against_a_two_percent_criterion(
    scale: float, expected_gamma: float, expected_percent: float
) -> None:
    # No shift can repair a uniform dose difference, so gamma is the dose
    # difference over the criterion: 3 % / 2 % = 1.5 and 1 % / 2 % = 0.5.
    reference = np.full((15, 17), 4.0)

    gamma = gamma_index(reference, scale * reference, 1.0, CRITERIA)

    assert gamma == pytest.approx(np.full(reference.shape, expected_gamma), abs=1e-12)
    assert gamma_pass_percent([gamma]) == expected_percent


def test_steep_edge_shifted_by_one_mm_passes() -> None:
    # The right dose is found 1 mm away from every point that changed:
    # gamma is at most 1 mm / 2 mm there.
    gamma = gamma_index(edge_film(20), edge_film(21), 1.0, CRITERIA)

    assert np.max(gamma) <= 0.5 + 1e-12
    assert np.max(gamma[:, 20]) > 0.0
    assert gamma_pass_percent([gamma]) == 100.0


def test_steep_edge_shifted_by_three_mm_fails_near_the_edge() -> None:
    # Columns 20 to 22 change from 0.5 to 1.0. The planned dose of 0.5 is
    # delivered from column 23 on: 3 mm from column 20, which fails, and 1 mm
    # from column 22, which passes with gamma 0.5 at most.
    gamma = gamma_index(edge_film(20), edge_film(23), 1.0, CRITERIA)

    assert np.all(gamma[:, 20] > 1.0)
    assert np.all(gamma[:, 22] <= 0.5 + 1e-12)
    assert np.array_equal(gamma[:, :20], np.zeros((21, 20)))
    assert np.array_equal(gamma[:, 23:], np.zeros((21, 18)))
    assert gamma_pass_percent([gamma]) < 100.0


def test_gamma_searches_between_the_pixels() -> None:
    # A ramp of 10 % of its maximum per pixel, delivered 0.4 mm off. On the
    # pixel grid alone the nearest doses differ by 4 % and 6 %, which fails a
    # 2 % criterion; between the pixels the planned dose is found 0.4 mm away,
    # so gamma is 0.4 mm / 2 mm.
    columns = np.arange(11.0)
    reference = np.tile(1.0 + columns, (9, 1))
    evaluated = np.tile(1.0 + columns - 0.4, (9, 1))
    slope_criteria = replace(CRITERIA, dose_fraction=0.02 * 10.0 / 11.0)

    gamma = gamma_index(reference, evaluated, 1.0, slope_criteria)

    assert gamma[:, 2:-2] == pytest.approx(np.full((9, 7), 0.2), abs=1e-9)


def test_gamma_is_normalised_to_the_reference_maximum() -> None:
    # A difference of 0.03 is 3 % of the local dose of 1.0 and 1.5 % of the
    # maximum of 2.0: with global normalisation gamma is 1.5 % / 2 %.
    reference = np.full((9, 9), 1.0)
    reference[0, 0] = 2.0

    gamma = gamma_index(reference, reference + 0.03, 1.0, CRITERIA)

    assert gamma[4, 4] == pytest.approx(0.75, abs=1e-12)


def test_points_below_the_low_dose_threshold_are_not_evaluated() -> None:
    reference = np.full((9, 9), 1.0)
    reference[:, :3] = 0.09
    reference[:, 3] = 0.10
    evaluated = 1.03 * reference

    gamma = gamma_index(reference, evaluated, 1.0, CRITERIA)

    assert np.all(np.isnan(gamma[:, :3]))
    assert not np.any(np.isnan(gamma[:, 3:]))
    # Every evaluated point is 3 % of its own dose off: the low column passes
    # against the maximum (0.3 % of it), the six others fail.
    assert gamma_pass_percent([gamma]) == pytest.approx(100.0 / 6.0, abs=1e-9)


def test_pass_rate_pools_the_points_of_all_films() -> None:
    passing = np.full((2, 3), 0.5)
    failing = np.array([[1.5, np.nan], [1.0, 2.0]])

    assert gamma_pass_percent([passing, failing]) == pytest.approx(
        100.0 * 7.0 / 9.0, abs=1e-12
    )


def test_pass_rate_needs_an_evaluated_point() -> None:
    with pytest.raises(ValueError, match="low-dose threshold"):
        gamma_pass_percent([np.full((3, 3), np.nan)])


def test_gamma_rejects_films_it_cannot_compare() -> None:
    dose = edge_film(20)

    with pytest.raises(ValueError, match="one shape"):
        gamma_index(dose, dose[:, :-1], 1.0, CRITERIA)
    with pytest.raises(ValueError, match="whole multiple"):
        gamma_index(dose, dose, 0.5, replace(CRITERIA, search_step_mm=0.2))
    with pytest.raises(ValueError, match="positive maximum"):
        gamma_index(np.zeros((5, 5)), np.zeros((5, 5)), 1.0, CRITERIA)


# --- The two beams of the ball-target check -----------------------------------


def unit_in_xz(angle_from_down_deg: float) -> list[float]:
    """Return a beam direction in the x-z plane, turned from straight down."""
    angle = np.deg2rad(angle_from_down_deg)
    return [float(np.sin(angle)), 0.0, float(-np.cos(angle))]


def test_pair_is_the_most_perpendicular_among_the_candidates() -> None:
    # Node 0 is 10 degrees off the vertical, node 1 is 20 degrees off it on
    # the other side; node 2 is 20 degrees off the lateral axis. Nodes 1 and 2
    # are at right angles, nodes 0 and 2 are 60 degrees apart. Node 3 points
    # along the couch and is near neither axis.
    direction = np.array(
        [unit_in_xz(10.0), unit_in_xz(-20.0), unit_in_xz(70.0), [0.0, 1.0, 0.0]]
    )

    assert ball_target_pair(direction, 1) == (0, 2)
    assert ball_target_pair(direction, 2) == (1, 2)


def test_pair_takes_beams_from_either_side_and_the_lower_index_on_a_tie() -> None:
    direction = np.array(
        [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
    )

    assert ball_target_pair(direction, 1) == (2, 1)


def test_pair_needs_two_different_nodes() -> None:
    with pytest.raises(ValueError, match="no two nodes"):
        ball_target_pair(np.array([[0.0, 0.0, -1.0]]), 3)


def test_program_holds_the_pair_of_the_shipped_plan(
    program: QAProgram, room: Room, config: QAConfig
) -> None:
    direction = room.nodes.direction
    count = config.ball_target.candidate_count
    vertical = sorted(range(len(direction)), key=lambda i: -abs(direction[i][2]))
    lateral = sorted(range(len(direction)), key=lambda i: -abs(direction[i][0]))
    pairs = [(v, s) for v in vertical[:count] for s in lateral[:count]]
    best = min(pairs, key=lambda pair: abs(direction[pair[0]] @ direction[pair[1]]))

    assert program.ball_target_nodes == best
    first, second = (direction[node] for node in program.ball_target_nodes)
    # Within 3 degrees of a right angle, the first beam within 15 degrees of
    # the vertical and the second within 15 degrees of the lateral axis.
    assert abs(first @ second) < np.sin(np.deg2rad(3.0))
    assert abs(first[2]) > np.cos(np.deg2rad(15.0))
    assert abs(second[0]) > np.cos(np.deg2rad(15.0))


def test_program_rejects_a_node_that_is_not_in_the_plan(
    program: QAProgram, room: Room
) -> None:
    with pytest.raises(ValueError, match="not all nodes"):
        with_limits(program, "laser_coincidence", node=len(room.nodes))
    with pytest.raises(ValueError, match="not all nodes"):
        replace(program, ball_target_nodes=(0, len(room.nodes)))


# --- Error-free machine -------------------------------------------------------


def test_error_free_machine_passes_every_test_with_zero_error(
    program: QAProgram, nominal: MachineState, noise: SuiteNoise
) -> None:
    baseline = ball_target_offset_mm(program, nominal, noise.ball_target)

    results = run_suite(program, nominal, noise, baseline)

    by_test = {result.test: result for result in results}
    assert all(result.passed for result in results)
    for test in (
        QATest.BALL_TARGET,
        QATest.END_TO_END,
        QATest.LASER_COINCIDENCE,
        QATest.PATH_VERIFICATION,
    ):
        assert by_test[test].value == pytest.approx(0.0, abs=ROUND_OFF_MM)
        assert by_test[test].unit == "mm"
    assert by_test[QATest.PATH_VERIFICATION].rms_mm == pytest.approx(
        0.0, abs=ROUND_OFF_MM
    )
    assert by_test[QATest.DELIVERY_QA].value == 100.0
    assert by_test[QATest.DELIVERY_QA].unit == "%"
    assert baseline == pytest.approx(np.zeros(3), abs=ROUND_OFF_MM)


def test_results_hold_the_limit_applied_and_the_levels_that_exist(
    program: QAProgram, nominal: MachineState, noise: SuiteNoise
) -> None:
    results = run_suite(program, nominal, noise, np.zeros(3))

    assert [result.tolerance for result in results] == [0.95, 0.95, 1.0, 0.5, 90.0]
    assert [result.within_preferred for result in results] == [
        None,
        None,
        True,
        True,
        None,
    ]
    assert [result.rms_tolerance_mm for result in results] == [
        None,
        None,
        None,
        0.5,
        None,
    ]
    assert [result.rms_mm is None for result in results] == [
        True,
        True,
        True,
        False,
        True,
    ]


# --- Hand calculations for one injected error ---------------------------------


@pytest.mark.parametrize(
    "bias_mm", [(0.3, -0.4, 0.5), (0.0, 0.0, 1.2), (-0.7, 0.2, 0.0)]
)
def test_ball_target_check_measures_a_registration_bias(
    program: QAProgram, nominal: MachineState, noise: SuiteNoise, bias_mm: Any
) -> None:
    # The beams follow the estimated target, which is off by the bias.
    state = with_bias(nominal, bias_mm)

    offset_mm = ball_target_offset_mm(program, state, noise.ball_target)
    result = ball_target_check(program, state, noise.ball_target, np.zeros(3))

    assert offset_mm == pytest.approx(np.array(bias_mm), abs=ROUND_OFF_MM)
    assert result.value == pytest.approx(np.linalg.norm(bias_mm), abs=ROUND_OFF_MM)
    assert result.test is QATest.BALL_TARGET


def test_ball_target_check_is_measured_from_the_baseline(
    program: QAProgram, nominal: MachineState, noise: SuiteNoise
) -> None:
    # A bias of (0.3, 0.4, 0) against a baseline of (0.3, 0, 0) is 0.4 mm off.
    state = with_bias(nominal, (0.3, 0.4, 0.0))
    baseline = np.array([0.3, 0.0, 0.0])

    result = ball_target_check(program, state, noise.ball_target, baseline)

    assert result.value == pytest.approx(0.4, abs=ROUND_OFF_MM)


def test_ball_target_check_uses_the_draws_of_its_two_nodes_only(
    program: QAProgram, nominal: MachineState, noise: SuiteNoise
) -> None:
    state = replace(
        nominal, imaging=replace(nominal.imaging, registration_noise_mm=1.0)
    )
    first, second = program.ball_target_nodes
    position = np.array(noise.ball_target.position)
    position[[first, second]] = [[0.5, 0.0, 0.0], [0.5, 0.0, 0.0]]
    same_pair = replace(noise.ball_target, position=position)
    others = np.array(position)
    others[np.arange(len(others)) % 7 == 0] += 3.0
    others[[first, second]] = position[[first, second]]
    other_nodes = replace(noise.ball_target, position=others)

    result = ball_target_check(program, state, same_pair, np.zeros(3))
    changed = ball_target_check(program, state, other_nodes, np.zeros(3))

    # Both beams follow a target estimated 0.5 mm off along x.
    assert result.value == pytest.approx(0.5, abs=ROUND_OFF_MM)
    assert changed.value == result.value


@pytest.mark.parametrize("bias_mm", [(0.3, -0.4, 0.5), (0.0, -1.0, 0.0)])
def test_end_to_end_check_measures_a_registration_bias(
    program: QAProgram, nominal: MachineState, noise: SuiteNoise, bias_mm: Any
) -> None:
    state = with_bias(nominal, bias_mm)

    result = end_to_end_check(program, state, noise.delivery)

    reference = simulate_e2e(
        program.simulator, state, noise.delivery, planned_target_pose()
    )
    assert result.value == pytest.approx(np.linalg.norm(bias_mm), abs=FILM_TOL_MM)
    assert result.value == reference.total_mm
    assert result.test is QATest.END_TO_END


@pytest.mark.parametrize(
    ("offset_mm", "expected_mm"),
    [
        ((1.2, -0.5, 0.0), 1.3),
        ((0.0, 0.3, 0.0), 0.3),
        # Along the beam the source moves on its own axis: nothing to see.
        ((0.0, 0.0, 5.0), 0.0),
    ],
)
def test_coincidence_test_measures_a_tool_offset(
    program: QAProgram, nominal: MachineState, offset_mm: Any, expected_mm: float
) -> None:
    state = with_arm(nominal, tool_offset_mm=np.array(offset_mm))

    result = laser_coincidence_check(program, state)

    assert result.value == pytest.approx(expected_mm, abs=ROUND_OFF_MM)
    assert result.test is QATest.LASER_COINCIDENCE


def test_coincidence_test_measures_a_tool_tilt_at_the_target_distance(
    program: QAProgram, nominal: MachineState, room: Room
) -> None:
    # A beam tilted by 1.5 mrad crosses the plane of the target, 800 mm from
    # the source, 800 mm * tan(1.5 mrad) = 1.2000009 mm off.
    distance_mm = room.node_config.source_to_target_mm
    state = with_arm(nominal, tool_tilt_rad=np.array([0.0015, 0.0]))

    result = laser_coincidence_check(program, state)

    assert distance_mm == 800.0
    assert result.value == pytest.approx(1.2000009, abs=1e-7)


def test_coincidence_test_does_not_react_to_an_encoder_offset(
    program: QAProgram, nominal: MachineState
) -> None:
    for joint in range(6):
        state = with_encoder_offset(nominal, joint, 0.003)

        result = laser_coincidence_check(program, state)

        assert result.value == pytest.approx(0.0, abs=ROUND_OFF_MM)


def test_coincidence_test_is_run_at_its_configured_node(
    program: QAProgram, nominal: MachineState
) -> None:
    # A tilted beam is off by the same distance at every node, but the miss
    # of an arm error differs from node to node and reaches the radiation
    # axis only where the tool is off as well: here the two axes part by the
    # tool offset, turned by the arm error of the node, at any node.
    state = with_arm(nominal, tool_offset_mm=np.array([0.6, 0.8, 0.0]))

    for node in (0, 57, 139):
        result = laser_coincidence_check(
            with_limits(program, "laser_coincidence", node=node), state
        )

        assert result.value == pytest.approx(1.0, abs=ROUND_OFF_MM)


def rotated_axis_miss_mm(room: Room, turn_rad: float) -> FloatArray:
    """Return how far each planned beam passes the target after a base turn.

    Every planned beam, a line from its node toward the room origin, is
    turned by ``turn_rad`` about the axis of joint 1, the z axis of the base
    frame; the result is the distance of each turned line from the origin.
    """
    centre = room.arm.T_room_base[:3, 3]
    turn = Rotation.from_rotvec(turn_rad * room.arm.T_room_base[:3, 2]).as_matrix()
    source = centre + (room.nodes.source_mm - centre) @ turn.T
    along = room.nodes.direction @ turn.T
    foot = source - np.sum(source * along, axis=1, keepdims=True) * along
    distance: FloatArray = np.linalg.norm(foot, axis=1)
    return distance


@pytest.mark.parametrize("offset_rad", [0.0002, -0.001])
def test_path_verification_measures_an_encoder_offset_of_the_base_joint(
    program: QAProgram, nominal: MachineState, room: Room, offset_rad: float
) -> None:
    expected_mm = rotated_axis_miss_mm(room, offset_rad)

    result = path_verification_check(
        program, with_encoder_offset(nominal, 0, offset_rad)
    )

    assert result.value == pytest.approx(np.max(expected_mm), abs=PLAN_TOL_MM)
    assert result.rms_mm == pytest.approx(
        np.sqrt(np.mean(expected_mm**2)), abs=PLAN_TOL_MM
    )
    assert result.value > result.rms_mm > 0.1
    assert result.test is QATest.PATH_VERIFICATION


def test_path_verification_does_not_react_to_the_tool_or_the_cameras(
    program: QAProgram, nominal: MachineState
) -> None:
    tool = with_arm(
        nominal,
        tool_offset_mm=np.array([1.5, -2.0, 0.5]),
        tool_tilt_rad=np.array([0.002, -0.001]),
    )
    cameras = replace(
        nominal,
        imaging=replace(
            nominal.imaging,
            camera_translation_mm=np.array([[3.0, -2.0, 1.0], [0.0, 4.0, -1.0]]),
            registration_bias_mm=np.array([1.0, 1.0, 1.0]),
        ),
    )

    for state in (tool, cameras):
        result = path_verification_check(program, state)

        assert result.value == pytest.approx(0.0, abs=ROUND_OFF_MM)
        assert result.rms_mm == pytest.approx(0.0, abs=ROUND_OFF_MM)


def test_delivery_qa_fails_a_delivery_shifted_by_more_than_its_criteria(
    program: QAProgram, nominal: MachineState, noise: SuiteNoise
) -> None:
    near = delivery_qa_check(
        program, with_bias(nominal, (0.5, 0.0, 0.0)), noise.delivery
    )
    far = delivery_qa_check(
        program, with_bias(nominal, (4.0, 0.0, 0.0)), noise.delivery
    )

    # A shift of a quarter of the distance criterion passes everywhere; one
    # of twice the criterion fails where the dose is steep, at the edge of
    # the field (measured: 77 % of the points still pass).
    assert near.value == 100.0
    assert near.passed
    assert 50.0 < far.value < 85.0
    assert not far.passed
    assert far.test is QATest.DELIVERY_QA


# --- Pass and fail at the tolerance -------------------------------------------


@pytest.mark.parametrize(
    ("length_mm", "passed"),
    [(0.95 * (1 - 1e-6), True), (0.95 * (1 + 1e-6), False)],
)
def test_ball_target_check_passes_strictly_below_its_tolerance(
    program: QAProgram,
    nominal: MachineState,
    noise: SuiteNoise,
    length_mm: float,
    passed: bool,
) -> None:
    state = with_bias(nominal, (0.0, length_mm, 0.0))

    result = ball_target_check(program, state, noise.ball_target, np.zeros(3))

    assert result.passed is passed


def test_a_length_equal_to_its_limit_fails(
    program: QAProgram, nominal: MachineState, noise: SuiteNoise
) -> None:
    state = with_arm(nominal, tool_offset_mm=np.array([0.7, 0.0, 0.0]))
    value_mm = laser_coincidence_check(program, state).value
    at_limit = with_limits(program, "laser_coincidence", acceptable_mm=value_mm)
    biased = with_bias(nominal, (0.0, 0.8, 0.0))
    offset_mm = ball_target_check(program, biased, noise.ball_target, np.zeros(3))
    ball_at_limit = with_limits(program, "ball_target", tolerance_mm=offset_mm.value)

    assert not laser_coincidence_check(at_limit, state).passed
    assert not ball_target_check(
        ball_at_limit, biased, noise.ball_target, np.zeros(3)
    ).passed


def test_end_to_end_check_passes_strictly_below_its_tolerance(
    program: QAProgram, nominal: MachineState, noise: SuiteNoise
) -> None:
    state = with_bias(nominal, (0.6, 0.0, 0.7))
    value_mm = end_to_end_check(program, state, noise.delivery).value
    above = with_limits(program, "end_to_end", tolerance_mm=value_mm * (1 + JUST))
    at = with_limits(program, "end_to_end", tolerance_mm=value_mm)

    assert end_to_end_check(above, state, noise.delivery).passed
    assert not end_to_end_check(at, state, noise.delivery).passed
    # Against the shipped 0.95 mm: 0.92 mm of bias passes, 0.98 mm fails.
    assert value_mm == pytest.approx(np.hypot(0.6, 0.7), abs=FILM_TOL_MM)
    assert end_to_end_check(program, state, noise.delivery).passed
    assert not end_to_end_check(
        program, with_bias(nominal, (0.0, 0.98, 0.0)), noise.delivery
    ).passed


@pytest.mark.parametrize(
    ("offset_mm", "passed", "preferred"),
    [
        (0.5 * (1 - 1e-6), True, True),
        (0.5 * (1 + 1e-6), True, False),
        (1.0 * (1 - 1e-6), True, False),
        (1.0 * (1 + 1e-6), False, False),
    ],
)
def test_coincidence_test_has_a_preferred_and_an_acceptable_level(
    program: QAProgram,
    nominal: MachineState,
    offset_mm: float,
    passed: bool,
    preferred: bool,
) -> None:
    state = with_arm(nominal, tool_offset_mm=np.array([0.0, offset_mm, 0.0]))

    result = laser_coincidence_check(program, state)

    assert result.passed is passed
    assert result.within_preferred is preferred


def test_path_verification_needs_every_node_and_the_rms_within_limits(
    program: QAProgram, nominal: MachineState
) -> None:
    state = with_encoder_offset(nominal, 0, 0.0002)
    measured = path_verification_check(program, state)
    largest_mm, rms_mm = measured.value, measured.rms_mm
    assert rms_mm is not None
    above, below = 1 + JUST, 1 - JUST

    def verdict(node: float, preferred: float, acceptable: float) -> QAResult:
        limits = with_limits(
            program,
            "path_verification",
            node_mm=largest_mm * node,
            preferred_rms_mm=rms_mm * preferred,
            acceptable_rms_mm=rms_mm * acceptable,
        )
        return path_verification_check(limits, state)

    all_within = verdict(above, above, above)
    rms_acceptable_only = verdict(above, below, above)
    rms_too_large = verdict(above, below, below)
    node_too_large = verdict(below, above, above)
    node_at_limit = verdict(1.0, above, above)
    rms_at_limit = verdict(above, 1.0, 1.0)

    assert (all_within.passed, all_within.within_preferred) == (True, True)
    assert (rms_acceptable_only.passed, rms_acceptable_only.within_preferred) == (
        True,
        False,
    )
    assert (rms_too_large.passed, rms_too_large.within_preferred) == (False, False)
    assert (node_too_large.passed, node_too_large.within_preferred) == (False, False)
    assert (node_at_limit.passed, node_at_limit.within_preferred) == (False, False)
    assert (rms_at_limit.passed, rms_at_limit.within_preferred) == (False, False)
    assert rms_too_large.rms_tolerance_mm == pytest.approx(rms_mm * below, abs=1e-15)
    assert node_too_large.tolerance == pytest.approx(largest_mm * below, abs=1e-15)


def test_path_verification_against_the_shipped_limits(
    program: QAProgram, nominal: MachineState, room: Room
) -> None:
    # Base-joint offsets chosen from the reference so that the worst node
    # lands just inside and just outside 0.5 mm; the RMS stays below 0.5 mm.
    per_rad = np.max(rotated_axis_miss_mm(room, 1e-4)) / 1e-4
    inside = with_encoder_offset(nominal, 0, 0.49 / per_rad)
    outside = with_encoder_offset(nominal, 0, 0.51 / per_rad)

    passing = path_verification_check(program, inside)
    failing = path_verification_check(program, outside)

    assert passing.value == pytest.approx(0.49, abs=1e-3)
    assert failing.value == pytest.approx(0.51, abs=1e-3)
    assert passing.passed
    assert not failing.passed
    assert failing.rms_mm is not None
    assert failing.rms_mm < 0.5
    # The RMS is above the preferred 0.3 mm in both.
    assert passing.rms_mm is not None
    assert passing.rms_mm > 0.3
    assert passing.within_preferred is False


def test_delivery_qa_passes_strictly_above_its_passing_rate(
    program: QAProgram, nominal: MachineState, noise: SuiteNoise
) -> None:
    state = with_bias(nominal, (3.0, 0.0, 0.0))
    value_percent = delivery_qa_check(program, state, noise.delivery).value
    below = with_limits(program, "delivery_qa", pass_percent=value_percent - 1e-9)
    at = with_limits(program, "delivery_qa", pass_percent=value_percent)

    assert 0.0 < value_percent < 100.0
    assert delivery_qa_check(below, state, noise.delivery).passed
    assert not delivery_qa_check(at, state, noise.delivery).passed


# --- The suite ----------------------------------------------------------------


def test_suite_returns_the_five_results_in_order_and_equal_to_the_single_tests(
    program: QAProgram, nominal: MachineState, noise: SuiteNoise
) -> None:
    state = with_arm(
        with_bias(nominal, (0.4, -0.3, 0.2)),
        tool_offset_mm=np.array([0.3, 0.2, 0.0]),
        encoder_offset_rad=np.array([1e-4, 0.0, -2e-4, 0.0, 1e-4, 0.0]),
    )
    state = replace(state, imaging=replace(state.imaging, registration_noise_mm=0.3))
    baseline = np.array([0.1, 0.0, -0.1])

    results = run_suite(program, state, noise, baseline)

    assert [result.test for result in results] == list(QATest)
    assert results == (
        ball_target_check(program, state, noise.ball_target, baseline),
        end_to_end_check(program, state, noise.delivery),
        laser_coincidence_check(program, state),
        path_verification_check(program, state),
        delivery_qa_check(program, state, noise.delivery),
    )
    assert results == run_suite(program, state, noise, baseline)
    assert all(result.value > 0.0 for result in results)


def test_suite_noise_is_two_deliveries_drawn_in_order(program: QAProgram) -> None:
    drawn = draw_suite_noise(program, np.random.default_rng(SEED))
    rng = np.random.default_rng(SEED)
    first = program.simulator.draw_noise(rng)
    second = program.simulator.draw_noise(rng)

    for got, expected in ((drawn.ball_target, first), (drawn.delivery, second)):
        assert isinstance(got, LocalizationNoise)
        assert len(got) == len(program.simulator.room.nodes)
        assert np.array_equal(got.detector, expected.detector)
        assert np.array_equal(got.position, expected.position)
        assert np.array_equal(got.rotation, expected.rotation)
    assert not np.array_equal(drawn.ball_target.position, drawn.delivery.position)
