"""The coverage analysis: detection probabilities, the matrix and what slips through.

Magnitudes are in the unit each fault names, intervals in days, lengths in mm.
The logic of the matrix is tested with suites written here, which read the
machine state and need no dose; the shipped suite runs only where a test
says so, on few trials. Every comparison states its absolute tolerance.
"""

import importlib.util
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from radotester.coverage.analysis import coverage_analysis, load_coverage_study
from radotester.coverage.config import (
    CoverageConfig,
    CoverageRunConfig,
    load_coverage_config,
)
from radotester.coverage.detection import (
    CoverageStudy,
    DetectionTable,
    Outcome,
    SuiteReading,
    coverage_study,
    detection_table,
    draw_trial,
    fault_magnitudes,
    faulty_state,
    read_suite,
    suite_outcomes,
)
from radotester.coverage.dosimetry import (
    DoseEffect,
    PlanDose,
    SilentFault,
    dose_effect,
    plan_dose,
    ranked,
)
from radotester.coverage.matrix import (
    coverage_matrix,
    largest_silent_index,
    smallest_detectable,
    suite_intervals_days,
    time_to_detection_days,
)
from radotester.errors.faults import Fault, apply, fault_catalogue, load_faults_config
from radotester.errors.state import MachineState
from radotester.montecarlo.budget import (
    ErrorBudget,
    error_budget,
    load_error_budget_config,
    scaled_budget,
)
from radotester.montecarlo.parallel import RunSettings
from radotester.qa.checks import (
    QAProgram,
    SuiteNoise,
    draw_suite_noise,
    qa_program,
    run_suite,
)
from radotester.qa.result import QAResult, QATest
from radotester.qa.tolerances import load_qa_config
from radotester.simulation import Simulator
from radotester.transforms import FloatArray

SEED = 4711
IN_PROCESS = RunSettings(worker_count=1, chunk_size=2)
INTERVALS_DAYS = (1.0, 30.0, 91.0, 365.0, 30.0)
LEVEL = 0.95

# Round-off of a mean of a few numbers of order one.
ROUND_OFF = 1e-12

MRAD = 1e-3
# Encoder offsets of joint 1, in mrad, from which the tests of the hand suite
# fail: the end-to-end test first, then the ball-target check, then the path
# verification. The other two tests never fail. The thresholds lie between
# the steps 0, 0.5, 1, 1.5 and 2 mrad of the grid.
HAND_THRESHOLDS_MRAD = {
    QATest.BALL_TARGET: 0.75,
    QATest.END_TO_END: 0.25,
    QATest.PATH_VERIFICATION: 1.25,
}
HAND_STEPS = 4

# A registration bias, in mm, that carries the dose off the films.
UNREADABLE_BIAS_MM = 60.0

# A finding, stated here so that it is not hidden: the exceptions to the
# milestone statement in the shipped analysis (100 trials, root seed 0). For
# these faults the designed test, the end-to-end test, does not reach the
# detection level of 0.95 at the largest magnitude of interest: it fails in
# 89 % of the trials for one imager shifted by 3 mm and in 93 % for one imager
# tilted by 2 mrad. The direction of the fault and the camera are drawn, and
# a camera moved along its own line of sight changes almost nothing. No test
# reaches the level for the shifted imager; the ball-target check just does
# (95 %) for the tilted one.
MILESTONE_EXCEPTIONS = frozenset({"imager_shift_one", "imager_tilt_one"})

FAULTS_TEST_PATH = Path(__file__).with_name("test_faults.py")


def result(test: QATest, passed: bool) -> QAResult:
    return QAResult(test, 0.0, "mm", 1.0, passed)


def hand_suite(
    state: MachineState, _noise: SuiteNoise, _baseline_mm: FloatArray
) -> SuiteReading:
    """Fail each test from its threshold of the encoder offset of joint 1."""
    offset_mrad = abs(float(state.arm.encoder_offset_rad[0])) / MRAD
    return tuple(
        result(test, offset_mrad < HAND_THRESHOLDS_MRAD.get(test, np.inf))
        for test in QATest
    )


def first_draw(noise: SuiteNoise) -> float:
    return float(noise.delivery.position[0, 0])


def chance_suite(
    _state: MachineState, noise: SuiteNoise, _baseline_mm: FloatArray
) -> SuiteReading:
    """Fail the ball-target check by chance, whatever the state: a false alarm."""
    return tuple(
        result(test, test is not QATest.BALL_TARGET or first_draw(noise) < 0.0)
        for test in QATest
    )


@pytest.fixture(scope="module")
def program(simulator: Simulator, config_dir: Path) -> QAProgram:
    return qa_program(simulator, load_qa_config(config_dir / "qa_tolerances.yaml"))


@pytest.fixture(scope="module")
def budget(config_dir: Path) -> ErrorBudget:
    return error_budget(load_error_budget_config(config_dir / "errors.yaml"))


@pytest.fixture(scope="module")
def catalogue(simulator: Simulator, config_dir: Path) -> dict[str, Fault]:
    faults = fault_catalogue(
        load_faults_config(config_dir / "faults.yaml"), simulator.room.arm
    )
    return {fault.key: fault for fault in faults}


@pytest.fixture(scope="module")
def coverage_yaml(config_dir: Path) -> dict[str, Any]:
    with (config_dir / "coverage.yaml").open(encoding="utf-8") as stream:
        loaded: dict[str, Any] = yaml.safe_load(stream)
    return loaded


@pytest.fixture(scope="module")
def designed_test() -> dict[str, QATest]:
    """Return the table of the test designed for each fault, kept in test_faults.py."""
    spec = importlib.util.spec_from_file_location("faults_tests", FAULTS_TEST_PATH)
    assert spec is not None
    assert spec.loader is not None
    module: ModuleType = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    table: dict[str, QATest] = module.DESIGNED_TEST
    return table


Study = Callable[..., CoverageStudy]


@pytest.fixture(scope="module")
def study(
    program: QAProgram, budget: ErrorBudget, catalogue: dict[str, Fault]
) -> Study:
    """Return a maker of studies of some faults with a suite written here."""

    def make(
        keys: tuple[str, ...], suite: Callable[..., SuiteReading], scale: float = 1.0
    ) -> CoverageStudy:
        faults = tuple(catalogue[key] for key in keys)
        return CoverageStudy(program, scaled_budget(budget, scale), faults, suite, SEED)

    return make


@pytest.fixture(scope="module")
def hand_table(study: Study) -> DetectionTable:
    """Return the table of two faults under the hand suite on an exact machine."""
    hand = study(("encoder_offset_joint_1", "tool_offset"), hand_suite, scale=0.0)
    magnitudes = fault_magnitudes(hand.faults, HAND_STEPS)
    return detection_table(hand, magnitudes, 3, IN_PROCESS)


# --- configuration ---------------------------------------------------------


def test_shipped_configuration_loads(config_dir: Path) -> None:
    run = load_coverage_config(config_dir / "coverage.yaml").run

    assert run.detection_level == 0.95
    assert run.trial_count >= 50
    assert run.magnitude_steps >= 5
    assert run.run_settings() == RunSettings(run.worker_count, run.chunk_size)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("trial_count", 0),
        ("trial_count", 2.5),
        ("magnitude_steps", 0),
        ("detection_level", 0.0),
        ("detection_level", 1.01),
        ("detection_level", float("nan")),
        ("root_seed", -1),
        ("worker_count", 0),
        ("chunk_size", 0),
    ],
)
def test_invalid_setting_is_rejected(
    coverage_yaml: dict[str, Any], field: str, value: object
) -> None:
    document = {"run": coverage_yaml["run"] | {field: value}}

    with pytest.raises(ValidationError, match=field):
        CoverageConfig.model_validate(document)


def test_unknown_setting_is_rejected(coverage_yaml: dict[str, Any]) -> None:
    document = {"run": coverage_yaml["run"] | {"trial_count_typo": 3}}

    with pytest.raises(ValidationError, match="trial_count_typo"):
        CoverageConfig.model_validate(document)


def test_study_of_the_shipped_files_holds_the_whole_catalogue(
    simulator: Simulator, config_dir: Path, catalogue: dict[str, Fault]
) -> None:
    shipped = load_coverage_study(simulator, config_dir)

    assert [fault.key for fault in shipped.faults] == list(catalogue)
    assert (
        shipped.root_seed
        == load_coverage_config(config_dir / "coverage.yaml").run.root_seed
    )
    assert shipped.budget.tool_offset_mm == pytest.approx(0.10, abs=ROUND_OFF)
    assert shipped.program.simulator is simulator


# --- the grid and the trials -----------------------------------------------


def test_grid_runs_evenly_from_zero_to_the_largest_magnitude(
    catalogue: dict[str, Fault],
) -> None:
    faults = (catalogue["thermal_expansion"], catalogue["imager_shift_one"])

    grid = fault_magnitudes(faults, 3)

    np.testing.assert_allclose(grid[0], [0.0, 10.0, 20.0, 30.0], rtol=0, atol=ROUND_OFF)
    np.testing.assert_allclose(grid[1], [0.0, 1.0, 2.0, 3.0], rtol=0, atol=ROUND_OFF)


def test_trial_depends_on_the_seed_and_its_number_alone(study: Study) -> None:
    hand = study(("tool_offset",), hand_suite)

    first, again, other = (draw_trial(hand, index) for index in (5, 5, 6))
    reseeded = draw_trial(replace(hand, root_seed=SEED + 1), 5)

    assert np.array_equal(first.noise.delivery.position, again.noise.delivery.position)
    assert np.array_equal(first.baseline_offset_mm, again.baseline_offset_mm)
    for different in (other, reseeded):
        assert not np.array_equal(
            first.background.arm.tool_offset_mm, different.background.arm.tool_offset_mm
        )


def test_background_of_a_trial_is_drawn_from_the_budget_and_calibrated(
    study: Study, budget: ErrorBudget
) -> None:
    drawn = draw_trial(study(("tool_offset",), hand_suite), 0)
    exact = draw_trial(study(("tool_offset",), hand_suite, scale=0.0), 0)

    assert np.all(drawn.background.arm.encoder_offset_rad != 0.0)
    assert (
        drawn.background.imaging.registration_noise_mm == budget.registration_noise_mm
    )
    assert drawn.background.arm_at_calibration is not None
    assert not np.any(exact.background.arm.encoder_offset_rad)
    # An exact machine has no ball-target offset; a drawn one has, and it is
    # measured with noise of its own, not with that of the suite run.
    np.testing.assert_allclose(exact.baseline_offset_mm, 0.0, rtol=0, atol=1e-9)
    assert np.linalg.norm(drawn.baseline_offset_mm) > 1e-3


def test_fault_occurs_the_same_way_at_every_magnitude_of_a_trial(
    study: Study,
) -> None:
    hand = study(("tool_offset", "imager_shift_one"), hand_suite, scale=0.0)
    trial = draw_trial(hand, 2)

    small = faulty_state(hand, 2, trial, 0, 0.5).arm.tool_offset_mm
    large = faulty_state(hand, 2, trial, 0, 2.0).arm.tool_offset_mm
    elsewhere = faulty_state(hand, 3, draw_trial(hand, 3), 0, 2.0).arm.tool_offset_mm

    assert np.linalg.norm(large) == pytest.approx(2.0, abs=ROUND_OFF)
    np.testing.assert_allclose(4.0 * small, large, rtol=0, atol=ROUND_OFF)
    assert not np.allclose(elsewhere, large, rtol=0, atol=1e-6)
    assert faulty_state(hand, 2, trial, 1, 0.0) is trial.background


# --- detection probability -------------------------------------------------


def test_detection_probability_is_the_fraction_of_trials_that_fail(
    study: Study,
) -> None:
    chance = study(("tool_offset", "registration_bias"), chance_suite)
    trial_count = 12
    failing = [
        first_draw(draw_trial(chance, index).noise) >= 0.0
        for index in range(trial_count)
    ]

    table = detection_table(
        chance, fault_magnitudes(chance.faults, 2), trial_count, IN_PROCESS
    )

    ball_target = table.detection_probability[..., 0]
    assert 0 < sum(failing) < trial_count
    np.testing.assert_allclose(ball_target, np.mean(failing), rtol=0, atol=ROUND_OFF)
    assert not np.any(table.detection_probability[..., 1:])
    assert table.trial_count == trial_count
    assert table.tests == tuple(QATest)
    assert table.fault_keys == ("tool_offset", "registration_bias")


def test_magnitude_zero_gives_the_false_alarm_rate_of_every_fault(
    study: Study,
) -> None:
    chance = study(("tool_offset", "registration_bias", "link_length"), chance_suite)

    table = detection_table(chance, fault_magnitudes(chance.faults, 1), 12, IN_PROCESS)

    at_zero = table.detection_probability[:, 0]
    assert 0.0 < table.false_alarm_rate[0] < 1.0
    for row in at_zero:
        assert np.array_equal(row, table.false_alarm_rate)


def test_machine_without_fault_is_run_once_per_trial(study: Study) -> None:
    states: list[MachineState] = []

    def counting(
        state: MachineState, noise: SuiteNoise, baseline_mm: FloatArray
    ) -> SuiteReading:
        states.append(state)
        return hand_suite(state, noise, baseline_mm)

    counted = study(("tool_offset", "link_length"), counting)
    trial_count, steps = 3, 2

    detection_table(
        counted, fault_magnitudes(counted.faults, steps), trial_count, IN_PROCESS
    )

    assert len(states) == trial_count * (1 + len(counted.faults) * steps)


def test_unreadable_test_counts_as_detected_and_is_recorded(study: Study) -> None:
    def unreadable_with_fault(
        state: MachineState, noise: SuiteNoise, baseline_mm: FloatArray
    ) -> SuiteReading:
        reading = hand_suite(state, noise, baseline_mm)
        cut_off = bool(np.any(state.imaging.registration_bias_mm))
        return (reading[0], None if cut_off else reading[1], *reading[2:])

    biased = study(("registration_bias",), unreadable_with_fault, scale=0.0)

    table = detection_table(biased, fault_magnitudes(biased.faults, 1), 2, IN_PROCESS)

    end_to_end = list(QATest).index(QATest.END_TO_END)
    assert table.unreadable_fraction[0, :, end_to_end].tolist() == [0.0, 1.0]
    assert table.detection_probability[0, :, end_to_end].tolist() == [0.0, 1.0]
    assert not np.any(np.delete(table.unreadable_fraction, end_to_end, axis=2))


def test_table_rejects_a_grid_that_does_not_start_at_zero(study: Study) -> None:
    hand = study(("tool_offset",), hand_suite)

    with pytest.raises(ValueError, match="start at magnitude zero"):
        detection_table(hand, np.array([[0.5, 1.0]]), 1, IN_PROCESS)
    with pytest.raises(ValueError, match="magnitudes"):
        detection_table(hand, np.array([[0.0, 1.0], [0.0, 1.0]]), 1, IN_PROCESS)


# --- the shipped suite -----------------------------------------------------


def test_suite_reading_is_that_of_the_suite_where_it_can_be_read(
    program: QAProgram, simulator: Simulator, catalogue: dict[str, Fault]
) -> None:
    rng = np.random.default_rng(SEED)
    nominal = MachineState.nominal(len(simulator.room.imaging.cameras))
    state = apply(catalogue["tool_offset"], nominal, 2.0, rng)
    noise = draw_suite_noise(program, rng)

    reading = read_suite(program, state, noise, np.zeros(3))

    assert reading == run_suite(program, state, noise, np.zeros(3))
    assert Outcome.FAILED in suite_outcomes(reading)


def test_tests_that_cannot_be_read_are_marked_and_the_others_kept(
    program: QAProgram, simulator: Simulator, catalogue: dict[str, Fault]
) -> None:
    rng = np.random.default_rng(SEED)
    nominal = MachineState.nominal(len(simulator.room.imaging.cameras))
    state = apply(catalogue["registration_bias"], nominal, UNREADABLE_BIAS_MM, rng)
    noise = draw_suite_noise(program, rng)
    with pytest.raises(ValueError, match=r"film|dose|isodose|penumbra"):
        run_suite(program, state, noise, np.zeros(3))

    outcomes = dict(
        zip(
            QATest,
            suite_outcomes(read_suite(program, state, noise, np.zeros(3))),
            strict=True,
        )
    )

    assert outcomes[QATest.END_TO_END] == Outcome.UNREADABLE
    assert outcomes[QATest.BALL_TARGET] == Outcome.FAILED
    # The two tests without imaging do not see a registration bias.
    assert outcomes[QATest.LASER_COINCIDENCE] == Outcome.PASSED
    assert outcomes[QATest.PATH_VERIFICATION] == Outcome.PASSED


def test_detection_does_not_decrease_with_a_deterministic_fault_on_an_exact_machine(
    program: QAProgram, budget: ErrorBudget, catalogue: dict[str, Fault]
) -> None:
    # Thermal growth leaves nothing to chance and the machine is free of
    # error and of noise, so every trial is the same and each test turns from
    # passing to failing at most once along the grid of 0, 10, 20 and 30 K.
    exact = coverage_study(
        program, scaled_budget(budget, 0.0), (catalogue["thermal_expansion"],), SEED
    )

    table = detection_table(exact, fault_magnitudes(exact.faults, 3), 2, IN_PROCESS)

    probability = table.detection_probability[0]
    path = list(QATest).index(QATest.PATH_VERIFICATION)
    assert np.all(np.diff(probability, axis=0) >= 0.0)
    assert set(np.unique(probability)) <= {0.0, 1.0}
    assert probability[1, path] == 0.0
    assert probability[-1, path] == 1.0
    assert not np.any(table.unreadable_fraction)


# --- the matrix ------------------------------------------------------------


def test_smallest_detectable_magnitude_of_the_hand_suite(
    hand_table: DetectionTable,
) -> None:
    matrix = coverage_matrix(hand_table, INTERVALS_DAYS, LEVEL)

    encoder, tool = matrix.faults
    # Ball target from 1 mrad, end-to-end from 0.5 mrad, path from 1.5 mrad.
    assert encoder.key == "encoder_offset_joint_1"
    assert encoder.smallest_detectable == (1.0, 0.5, None, 1.5, None)
    assert not encoder.never_detected
    assert tool.smallest_detectable == (None,) * 5
    assert matrix.tests == tuple(QATest)
    assert matrix.interval_days == INTERVALS_DAYS
    assert matrix.false_alarm_rate == (0.0,) * 5
    assert (matrix.trial_count, matrix.detection_level) == (3, LEVEL)


def test_smallest_detectable_magnitude_is_the_first_to_reach_the_level() -> None:
    magnitudes = np.array([0.0, 1.0, 2.0, 3.0])
    probability = np.array(
        [[0.0, 0.0, 0.0], [0.9, 0.96, 0.0], [0.95, 0.5, 0.94], [1.0, 1.0, 0.9]]
    )

    assert smallest_detectable(magnitudes, probability, 0.95) == (2.0, 1.0, None)
    assert smallest_detectable(magnitudes, probability, 0.96) == (3.0, 1.0, None)
    assert smallest_detectable(magnitudes, probability, 0.90) == (1.0, 1.0, 2.0)


def test_time_to_detection_is_the_interval_of_the_most_frequent_detecting_test(
    hand_table: DetectionTable,
) -> None:
    probability = hand_table.detection_probability[0]

    days = [
        time_to_detection_days(at_magnitude, INTERVALS_DAYS, LEVEL)
        for at_magnitude in probability
    ]

    # Nothing at 0 mrad; the monthly end-to-end test alone at 0.5 mrad; the
    # daily ball-target check from 1 mrad, the annual test notwithstanding.
    assert days == [None, 30.0, 1.0, 1.0, 1.0]
    assert (
        time_to_detection_days(probability[-1], (365.0, 91.0, 1.0, 30.0, 1.0), LEVEL)
        == 30.0
    )
    assert time_to_detection_days(np.array([0.94, 1.0]), (1.0, 7.0), LEVEL) == 7.0


def test_matrix_gives_time_to_detection_at_the_largest_magnitude(
    hand_table: DetectionTable,
) -> None:
    slow_ball_target = (500.0, 30.0, 91.0, 365.0, 30.0)

    encoder, tool = coverage_matrix(hand_table, INTERVALS_DAYS, LEVEL).faults
    slowed = coverage_matrix(hand_table, slow_ball_target, LEVEL).faults[0]

    assert encoder.days_at_largest == 1.0
    assert slowed.days_at_largest == 30.0
    assert tool.days_at_largest is None


def test_largest_silent_magnitude_and_the_flag_of_a_fault_never_detected(
    hand_table: DetectionTable,
) -> None:
    encoder, tool = coverage_matrix(hand_table, INTERVALS_DAYS, LEVEL).faults

    # The end-to-end test finds the first step, 0.5 mrad: nothing is silent.
    assert (encoder.silent_magnitude, encoder.never_detected) == (0.0, False)
    # No test of the hand suite sees the tool: silent up to its 2 mm.
    assert (tool.silent_magnitude, tool.never_detected) == (2.0, True)
    assert (encoder.silent_detection, tool.silent_detection) == (0.0, 0.0)


def test_silent_magnitude_carries_the_best_detection_probability_there(
    study: Study,
) -> None:
    chance = study(("tool_offset",), chance_suite)
    table = detection_table(chance, fault_magnitudes(chance.faults, 1), 12, IN_PROCESS)

    (tool,) = coverage_matrix(table, INTERVALS_DAYS, LEVEL).faults

    # The ball-target check of the chance suite fails in part of the trials.
    assert tool.silent_magnitude == 2.0
    assert tool.silent_detection == table.false_alarm_rate[0]
    assert 0.0 < tool.silent_detection < LEVEL


def test_largest_silent_step_is_the_last_that_no_test_detects() -> None:
    probability = np.array(
        [[0.0, 0.0], [0.5, 0.94], [0.2, 0.96], [0.94, 0.9], [1.0, 0.0]]
    )

    assert largest_silent_index(probability, 0.95) == 3
    assert largest_silent_index(probability, 0.5) == 0
    with pytest.raises(ValueError, match="without a fault"):
        largest_silent_index(probability + 0.5, 0.5)


def test_matrix_needs_one_interval_per_test(hand_table: DetectionTable) -> None:
    with pytest.raises(ValueError, match="one interval"):
        coverage_matrix(hand_table, INTERVALS_DAYS[:-1], LEVEL)


def test_intervals_are_those_of_the_qa_configuration(program: QAProgram) -> None:
    assert suite_intervals_days(program.config) == INTERVALS_DAYS


# --- what slips through ----------------------------------------------------


def test_plan_covers_its_target_and_has_the_blur_of_its_films(
    simulator: Simulator,
) -> None:
    plan = plan_dose(simulator)

    assert plan.coverage == 1.0
    assert plan.threshold == pytest.approx(0.7 * simulator.planned_max, abs=ROUND_OFF)
    assert plan.penumbra_mm == pytest.approx(2.77, abs=0.01)


def test_dose_effect_is_the_mean_against_the_plan_over_readable_deliveries() -> None:
    plan = PlanDose(penumbra_mm=2.5, threshold=1.0, coverage=0.98)
    measures = np.array([[0.2, 2.6, 0.9], [np.nan] * 3, [0.4, 3.0, 0.7]])

    effect = dose_effect(measures, plan)

    assert effect.shift_mm == pytest.approx(0.3, abs=ROUND_OFF)
    assert effect.blur_rise_mm == pytest.approx(0.3, abs=ROUND_OFF)
    assert effect.coverage_loss_points == pytest.approx(18.0, abs=1e-9)
    assert effect.unreadable_count == 1
    with pytest.raises(ValueError, match="no delivery could be read"):
        dose_effect(measures[1:2], plan)


def test_ranking_orders_by_coverage_loss_then_by_dose_shift() -> None:
    def silent(key: str, loss_points: float, shift_mm: float) -> SilentFault:
        effect = DoseEffect(shift_mm, 0.0, loss_points, 0)
        return SilentFault(key, 1.0, False, 0.0, effect)

    faults = [
        silent("small", 0.5, 2.0),
        silent("tied_small_shift", 1.5, 0.2),
        silent("none", 0.0, 0.1),
        silent("large", 4.0, 0.1),
        silent("tied_large_shift", 1.5, 0.9),
        silent("none_but_shifted", 0.0, 0.3),
    ]

    assert [fault.key for fault in ranked(faults)] == [
        "large",
        "tied_large_shift",
        "tied_small_shift",
        "small",
        "none_but_shifted",
        "none",
    ]


# --- the whole analysis ----------------------------------------------------


def small_run(worker_count: int) -> CoverageRunConfig:
    return CoverageRunConfig(
        trial_count=3,
        magnitude_steps=1,
        detection_level=LEVEL,
        root_seed=SEED,
        worker_count=worker_count,
        chunk_size=1,
    )


def test_analysis_is_bit_identical_for_one_and_three_workers(
    program: QAProgram, budget: ErrorBudget, catalogue: dict[str, Fault]
) -> None:
    faults = (catalogue["imager_shift_one"], catalogue["registration_noise"])
    shipped = coverage_study(program, budget, faults, SEED)

    alone = coverage_analysis(shipped, small_run(worker_count=1))
    together = coverage_analysis(shipped, small_run(worker_count=3))

    for name in ("magnitudes", "detection_probability", "unreadable_fraction"):
        assert np.array_equal(getattr(alone.table, name), getattr(together.table, name))
    assert alone.matrix == together.matrix
    assert alone.slip_through == together.slip_through
    assert alone.faults == faults
    # The run is not empty: the dose was delivered and something was found.
    assert alone.slip_through.fault_free.shift_mm > 0.0
    assert np.any(alone.table.detection_probability > 0.0)


def test_each_fault_is_detected_by_its_designed_test(
    simulator: Simulator, config_dir: Path, designed_test: dict[str, QATest]
) -> None:
    # The milestone statement, on a matrix computed here with the shipped
    # suite on machines at the nominal error budget: at its largest magnitude
    # of interest each fault is detected by the test designed for it. Three
    # trials, so "detected" means in all three.
    shipped = load_coverage_study(simulator, config_dir)
    table = detection_table(
        shipped, fault_magnitudes(shipped.faults, 1), 3, RunSettings(3, 1)
    )

    matrix = coverage_matrix(table, suite_intervals_days(shipped.program.config), LEVEL)

    assert set(designed_test) == set(table.fault_keys)
    missed = {
        row.key
        for row in matrix.faults
        if row.smallest_detectable[list(QATest).index(designed_test[row.key])] is None
    }
    assert missed <= MILESTONE_EXCEPTIONS
    # The exceptions are found too, in part of the trials at least.
    at_largest = dict(
        zip(table.fault_keys, table.detection_probability[:, -1], strict=True)
    )
    for key in MILESTONE_EXCEPTIONS:
        assert at_largest[key][list(QATest).index(designed_test[key])] > 0.0
    assert matrix.false_alarm_rate == (0.0,) * len(QATest)
