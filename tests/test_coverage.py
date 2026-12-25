"""The coverage analysis: detection probabilities, the matrix and what slips through.

Magnitudes are in the unit each fault names, intervals in days, lengths in mm.
The logic of the matrix is tested with suites written here, which read the
machine state and need no dose; the shipped suite runs only where a test
says so, on few trials. Every comparison states its absolute tolerance.
"""

import importlib.util
from collections.abc import Callable, Sequence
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
    FILM_FREE_TESTS,
    CoverageStudy,
    DetectionTable,
    Outcome,
    SuiteReading,
    TrialCounts,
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
    FaultSlip,
    PlanDose,
    dose_effect,
    plan_dose,
    ranked,
    slip_through,
)
from radotester.coverage.matrix import (
    cell_undecided,
    coverage_matrix,
    largest_below_level_index,
    level_undecided,
    smallest_detectable,
    suite_intervals_days,
    time_to_detection_days,
    time_undecided,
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
CONFIDENCE = 0.95
ALL_TESTS = tuple(QATest)
FILM_TESTS = (QATest.END_TO_END, QATest.DELIVERY_QA)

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
# milestone statement in the shipped analysis (root seed 0; 100 trials of the
# end-to-end test, 500 of the ball-target check). For these faults the
# designed test, the end-to-end test, does not reach the detection level of
# 0.95 at the largest magnitude of interest: it fails in 89 % of the trials
# for one imager shifted by 3 mm and in 93 % for one imager tilted by 2 mrad.
# The direction of the fault and the camera are drawn, and a camera moved
# along its own line of sight changes almost nothing. No test reaches the
# level for either fault: the ball-target check fails in 91 % of its trials
# for the shifted imager and in 94 % for the tilted one, the latter too
# close to the level to be decided by 500 trials.
MILESTONE_EXCEPTIONS = frozenset({"imager_shift_one", "imager_tilt_one"})

FAULTS_TEST_PATH = Path(__file__).with_name("test_faults.py")


def result(test: QATest, passed: bool) -> QAResult:
    return QAResult(test, 0.0, "mm", 1.0, passed)


def hand_suite(
    state: MachineState,
    _noise: SuiteNoise,
    _baseline_mm: FloatArray,
    tests: Sequence[QATest],
) -> SuiteReading:
    """Fail each test from its threshold of the encoder offset of joint 1."""
    offset_mrad = abs(float(state.arm.encoder_offset_rad[0])) / MRAD
    return tuple(
        result(test, offset_mrad < HAND_THRESHOLDS_MRAD.get(test, np.inf))
        for test in tests
    )


def first_draw(noise: SuiteNoise) -> float:
    return float(noise.delivery.position[0, 0])


def chance_suite(
    _state: MachineState,
    noise: SuiteNoise,
    _baseline_mm: FloatArray,
    tests: Sequence[QATest],
) -> SuiteReading:
    """Fail the ball-target check by chance, whatever the state: a false alarm."""
    return tuple(
        result(test, test is not QATest.BALL_TARGET or first_draw(noise) < 0.0)
        for test in tests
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
    return detection_table(hand, magnitudes, TrialCounts(3, 3), IN_PROCESS)


# --- configuration ---------------------------------------------------------


def test_shipped_configuration_loads(config_dir: Path) -> None:
    run = load_coverage_config(config_dir / "coverage.yaml").run

    assert run.detection_level == 0.95
    assert run.confidence_level == 0.95
    assert run.paired_trial_count >= 50
    assert run.film_free_trial_count > run.paired_trial_count
    assert run.trial_counts() == TrialCounts(
        run.paired_trial_count, run.film_free_trial_count
    )
    assert run.magnitude_steps >= 5
    assert run.run_settings() == RunSettings(run.worker_count, run.chunk_size)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("paired_trial_count", 0),
        ("paired_trial_count", 2.5),
        ("film_free_trial_count", 0),
        ("film_free_trial_count", 2.5),
        ("magnitude_steps", 0),
        ("detection_level", 0.0),
        ("detection_level", 1.01),
        ("detection_level", float("nan")),
        ("confidence_level", 0.0),
        ("confidence_level", 1.0),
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


def test_fewer_film_free_trials_than_paired_ones_are_rejected(
    coverage_yaml: dict[str, Any],
) -> None:
    paired = coverage_yaml["run"]["paired_trial_count"]
    equal = {"run": coverage_yaml["run"] | {"film_free_trial_count": paired}}
    fewer = {"run": coverage_yaml["run"] | {"film_free_trial_count": paired - 1}}

    # The film-free count holds the paired trials: equal means none besides.
    assert CoverageConfig.model_validate(equal).run.trial_counts() == TrialCounts(
        paired, paired
    )
    with pytest.raises(ValidationError, match="must not be below paired_trial_count"):
        CoverageConfig.model_validate(fewer)
    with pytest.raises(ValueError, match="at least one paired trial"):
        TrialCounts(3, 2)
    with pytest.raises(ValueError, match="at least one paired trial"):
        TrialCounts(0, 2)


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
        chance,
        fault_magnitudes(chance.faults, 2),
        TrialCounts(trial_count, trial_count),
        IN_PROCESS,
    )

    ball_target = table.detection_probability[..., 0]
    assert 0 < sum(failing) < trial_count
    np.testing.assert_allclose(ball_target, np.mean(failing), rtol=0, atol=ROUND_OFF)
    assert np.all(table.failed_count[..., 0] == sum(failing))
    assert not np.any(table.detection_probability[..., 1:])
    assert table.trial_counts == (trial_count,) * len(QATest)
    assert table.tests == tuple(QATest)
    assert table.fault_keys == ("tool_offset", "registration_bias")
    # A trial passes the suite when all of its tests pass, at every magnitude.
    assert table.suite_passed.shape == (trial_count, 2, 3)
    for index, failed in enumerate(failing):
        assert np.all(table.suite_passed[index] == (not failed))


def test_film_free_tests_have_their_own_larger_number_of_trials(
    study: Study,
) -> None:
    chance = study(("tool_offset",), chance_suite)
    paired, film_free = 4, 12
    failing = [
        first_draw(draw_trial(chance, index).noise) >= 0.0 for index in range(film_free)
    ]

    table = detection_table(
        chance,
        fault_magnitudes(chance.faults, 1),
        TrialCounts(paired, film_free),
        IN_PROCESS,
    )

    assert dict(zip(table.tests, table.trial_counts, strict=True)) == {
        **dict.fromkeys(FILM_FREE_TESTS, film_free),
        **dict.fromkeys(FILM_TESTS, paired),
    }
    # The ball-target check is counted over all twelve trials, and only the
    # first four, with all five tests, say what passes the whole suite.
    assert 0 < sum(failing) < film_free
    assert np.all(table.failed_count[..., 0] == sum(failing))
    np.testing.assert_allclose(
        table.detection_probability[..., 0], np.mean(failing), rtol=0, atol=ROUND_OFF
    )
    assert table.suite_passed.shape == (paired, 1, 2)
    assert table.suite_passed[:, 0, 0].tolist() == [not fail for fail in failing[:4]]
    assert table.false_alarm_count == (sum(failing), 0, 0, 0, 0)


def test_trials_beyond_the_paired_ones_run_the_film_free_tests_alone(
    study: Study,
) -> None:
    asked: list[tuple[QATest, ...]] = []

    def recording(
        state: MachineState,
        noise: SuiteNoise,
        baseline_mm: FloatArray,
        tests: Sequence[QATest],
    ) -> SuiteReading:
        asked.append(tuple(tests))
        return hand_suite(state, noise, baseline_mm, tests)

    recorded = study(("tool_offset",), recording)

    detection_table(
        recorded, fault_magnitudes(recorded.faults, 1), TrialCounts(2, 5), IN_PROCESS
    )

    # Two states a trial: the machine without the fault and with it.
    assert asked == [ALL_TESTS] * 4 + [FILM_FREE_TESTS] * 6
    assert set(FILM_FREE_TESTS) | set(FILM_TESTS) == set(QATest)


def test_more_film_free_trials_add_to_the_trials_of_a_smaller_count(
    study: Study,
) -> None:
    chance = study(("tool_offset",), chance_suite)
    grid = fault_magnitudes(chance.faults, 1)

    mixed = detection_table(chance, grid, TrialCounts(3, 9), IN_PROCESS)
    paired = detection_table(chance, grid, TrialCounts(9, 9), IN_PROCESS)

    # Trial t is the same whether all five tests run in it or three.
    ball_target = list(QATest).index(QATest.BALL_TARGET)
    assert np.array_equal(
        mixed.failed_count[..., ball_target], paired.failed_count[..., ball_target]
    )
    assert np.array_equal(mixed.suite_passed, paired.suite_passed[:3])


def test_magnitude_zero_gives_the_false_alarm_rate_of_every_fault(
    study: Study,
) -> None:
    chance = study(("tool_offset", "registration_bias", "link_length"), chance_suite)

    table = detection_table(
        chance, fault_magnitudes(chance.faults, 1), TrialCounts(12, 12), IN_PROCESS
    )

    at_zero = table.detection_probability[:, 0]
    assert 0.0 < table.false_alarm_rate[0] < 1.0
    for row in at_zero:
        assert np.array_equal(row, table.false_alarm_rate)


def test_machine_without_fault_is_run_once_per_trial(study: Study) -> None:
    states: list[MachineState] = []

    def counting(
        state: MachineState,
        noise: SuiteNoise,
        baseline_mm: FloatArray,
        tests: Sequence[QATest],
    ) -> SuiteReading:
        states.append(state)
        return hand_suite(state, noise, baseline_mm, tests)

    counted = study(("tool_offset", "link_length"), counting)
    trial_count, steps = 3, 2

    detection_table(
        counted,
        fault_magnitudes(counted.faults, steps),
        TrialCounts(2, trial_count),
        IN_PROCESS,
    )

    assert len(states) == trial_count * (1 + len(counted.faults) * steps)


def test_unreadable_test_counts_as_detected_and_is_recorded(study: Study) -> None:
    def unreadable_with_fault(
        state: MachineState,
        noise: SuiteNoise,
        baseline_mm: FloatArray,
        tests: Sequence[QATest],
    ) -> SuiteReading:
        reading = hand_suite(state, noise, baseline_mm, tests)
        cut_off = bool(np.any(state.imaging.registration_bias_mm))
        return tuple(
            None if cut_off and test is QATest.END_TO_END else read
            for test, read in zip(tests, reading, strict=True)
        )

    biased = study(("registration_bias",), unreadable_with_fault, scale=0.0)

    table = detection_table(
        biased, fault_magnitudes(biased.faults, 1), TrialCounts(2, 2), IN_PROCESS
    )

    end_to_end = list(QATest).index(QATest.END_TO_END)
    assert table.unreadable_fraction[0, :, end_to_end].tolist() == [0.0, 1.0]
    assert table.unreadable_count[0, :, end_to_end].tolist() == [0, 2]
    assert table.detection_probability[0, :, end_to_end].tolist() == [0.0, 1.0]
    assert not np.any(np.delete(table.unreadable_fraction, end_to_end, axis=2))
    # A test that cannot be read does not pass the suite.
    assert table.suite_passed[:, 0].tolist() == [[True, False]] * 2


def test_table_rejects_a_grid_that_does_not_start_at_zero(study: Study) -> None:
    hand = study(("tool_offset",), hand_suite)

    once = TrialCounts(1, 1)
    with pytest.raises(ValueError, match="start at magnitude zero"):
        detection_table(hand, np.array([[0.5, 1.0]]), once, IN_PROCESS)
    with pytest.raises(ValueError, match="magnitudes"):
        detection_table(hand, np.array([[0.0, 1.0], [0.0, 1.0]]), once, IN_PROCESS)


def test_table_checks_its_counts_against_the_trials(
    hand_table: DetectionTable,
) -> None:
    too_many = hand_table.failed_count + 4

    with pytest.raises(ValueError, match="failed_count must lie between"):
        replace(hand_table, failed_count=too_many)
    with pytest.raises(ValueError, match="unreadable_count must have shape"):
        replace(hand_table, unreadable_count=hand_table.unreadable_count[:1])
    with pytest.raises(ValueError, match="suite_passed must have shape"):
        replace(hand_table, suite_passed=hand_table.suite_passed[:, :1])
    with pytest.raises(ValueError, match="a trial count for each"):
        replace(hand_table, trial_counts=(3, 3))


# --- the shipped suite -----------------------------------------------------


def test_suite_reading_is_that_of_the_suite_where_it_can_be_read(
    program: QAProgram, simulator: Simulator, catalogue: dict[str, Fault]
) -> None:
    rng = np.random.default_rng(SEED)
    nominal = MachineState.nominal(len(simulator.room.imaging.cameras))
    state = apply(catalogue["tool_offset"], nominal, 2.0, rng)
    noise = draw_suite_noise(program, rng)

    reading = read_suite(program, state, noise, np.zeros(3), ALL_TESTS)
    film_free = read_suite(program, state, noise, np.zeros(3), FILM_FREE_TESTS)

    assert reading == run_suite(program, state, noise, np.zeros(3))
    assert Outcome.FAILED in suite_outcomes(reading)
    # A test gives the same result whichever tests are asked for with it.
    by_test = dict(zip(ALL_TESTS, reading, strict=True))
    assert film_free == tuple(by_test[test] for test in FILM_FREE_TESTS)
    assert [read.test for read in film_free if read] == list(FILM_FREE_TESTS)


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
            suite_outcomes(read_suite(program, state, noise, np.zeros(3), ALL_TESTS)),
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

    table = detection_table(
        exact, fault_magnitudes(exact.faults, 3), TrialCounts(2, 2), IN_PROCESS
    )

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
    matrix = coverage_matrix(hand_table, INTERVALS_DAYS, LEVEL, CONFIDENCE)

    encoder, tool = matrix.faults
    # Ball target from 1 mrad, end-to-end from 0.5 mrad, path from 1.5 mrad.
    assert encoder.key == "encoder_offset_joint_1"
    assert encoder.smallest_detectable == (1.0, 0.5, None, 1.5, None)
    assert encoder.highest_probability == (1.0, 1.0, 0.0, 1.0, 0.0)
    assert tool.smallest_detectable == (None,) * 5
    assert tool.highest_probability == (0.0,) * 5
    assert matrix.tests == tuple(QATest)
    assert matrix.interval_days == INTERVALS_DAYS
    assert matrix.false_alarm_count == (0,) * 5
    assert matrix.false_alarm_rate == (0.0,) * 5
    assert matrix.trial_counts == (3,) * 5
    assert (matrix.detection_level, matrix.confidence_level) == (LEVEL, CONFIDENCE)


def test_smallest_detectable_magnitude_is_the_first_to_reach_the_level() -> None:
    magnitudes = np.array([0.0, 1.0, 2.0, 3.0])
    probability = np.array(
        [[0.0, 0.0, 0.0], [0.9, 0.96, 0.0], [0.95, 0.5, 0.94], [1.0, 1.0, 0.9]]
    )

    assert smallest_detectable(magnitudes, probability, 0.95) == (2.0, 1.0, None)
    assert smallest_detectable(magnitudes, probability, 0.96) == (3.0, 1.0, None)
    assert smallest_detectable(magnitudes, probability, 0.90) == (1.0, 1.0, 2.0)


def test_matrix_keeps_the_highest_probability_of_a_test_below_the_level(
    study: Study,
) -> None:
    chance = study(("tool_offset",), chance_suite)
    table = detection_table(
        chance, fault_magnitudes(chance.faults, 1), TrialCounts(12, 12), IN_PROCESS
    )

    matrix = coverage_matrix(table, INTERVALS_DAYS, LEVEL, CONFIDENCE)

    # The ball-target check of the chance suite fails in part of the trials:
    # below the level, and not the zero of a test that never fails.
    (tool,) = matrix.faults
    assert tool.smallest_detectable == (None,) * 5
    assert tool.highest_probability[0] == table.false_alarm_rate[0]
    assert 0.0 < tool.highest_probability[0] < LEVEL
    assert tool.highest_probability[1:] == (0.0,) * 4
    assert matrix.false_alarm_count[0] == round(12 * table.false_alarm_rate[0])


def test_level_is_open_where_the_interval_of_the_share_contains_it() -> None:
    # 95 % Wilson intervals of n of 100: 90 gives [0.826, 0.945], 91 gives
    # [0.838, 0.952], 99 gives [0.946, 0.998] and 100 gives [0.963, 1].
    assert not level_undecided(90, 100, LEVEL, CONFIDENCE)
    assert level_undecided(91, 100, LEVEL, CONFIDENCE)
    assert level_undecided(95, 100, LEVEL, CONFIDENCE)
    assert level_undecided(99, 100, LEVEL, CONFIDENCE)
    assert not level_undecided(100, 100, LEVEL, CONFIDENCE)
    # More trials decide what a hundred leave open: 1980 of 2000 is 0.99.
    assert not level_undecided(1980, 2000, LEVEL, CONFIDENCE)
    assert not level_undecided(0, 100, LEVEL, CONFIDENCE)
    with pytest.raises(ValueError, match="total"):
        level_undecided(3, 2, LEVEL, CONFIDENCE)


def test_cell_is_undecided_at_its_magnitude_or_at_the_step_below() -> None:
    def undecided(failed: list[int]) -> bool:
        return cell_undecided(np.array(failed), 100, LEVEL, CONFIDENCE)

    # A clean jump from well below the level to every trial is decided.
    assert not undecided([0, 40, 100, 100])
    # Detected at a share whose interval contains the level.
    assert undecided([0, 40, 96, 100])
    # Detected in every trial, but the step below is close to the level.
    assert undecided([0, 93, 100, 100])
    # Not detected: decided far below the level, open close to it, and read
    # at the highest share, wherever on the grid it is.
    assert not undecided([0, 10, 60, 89])
    assert undecided([0, 10, 60, 93])
    assert undecided([0, 93, 60, 10])
    assert not undecided([0, 0, 0, 0])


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


def test_time_to_detection_is_undecided_where_another_run_could_change_it() -> None:
    intervals = (1.0, 30.0, 30.0, 365.0)

    def undecided(reached: list[bool], open_level: list[bool]) -> bool:
        return time_undecided(reached, open_level, intervals)

    # Read from the daily test, which surely detects: decided, whatever the
    # slower tests do.
    assert not undecided([True, True, False, False], [False, True, True, True])
    # Read from the daily test, which might not detect after all.
    assert undecided([True, True, False, False], [True, False, False, False])
    # Read from a monthly test, while the daily test might detect too.
    assert undecided([False, True, False, False], [True, False, False, False])
    # Two monthly tests detect and one of them surely does.
    assert not undecided([False, True, True, False], [False, True, False, False])
    assert undecided([False, True, True, False], [False, True, True, False])
    # No test detects: open as soon as one of them might.
    assert not undecided([False] * 4, [False] * 4)
    assert undecided([False] * 4, [False, False, False, True])


def test_matrix_gives_time_to_detection_at_the_largest_magnitude(
    hand_table: DetectionTable,
) -> None:
    slow_ball_target = (500.0, 30.0, 91.0, 365.0, 30.0)

    encoder, tool = coverage_matrix(
        hand_table, INTERVALS_DAYS, LEVEL, CONFIDENCE
    ).faults
    slowed = coverage_matrix(hand_table, slow_ball_target, LEVEL, CONFIDENCE).faults[0]

    assert encoder.days_at_largest == 1.0
    assert slowed.days_at_largest == 30.0
    assert tool.days_at_largest is None


def test_three_trials_leave_every_detection_of_the_hand_suite_undecided(
    hand_table: DetectionTable,
) -> None:
    encoder, tool = coverage_matrix(
        hand_table, INTERVALS_DAYS, LEVEL, CONFIDENCE
    ).faults

    # Three of three trials have a 95 % interval from 0.44 to 1: the level
    # is open wherever a test fails, and decided where none ever does.
    assert encoder.undecided == (True, True, False, True, False)
    assert encoder.days_undecided
    assert tool.undecided == (False,) * 5
    assert not tool.days_undecided


def test_largest_magnitude_below_the_level_is_the_last_that_no_test_detects() -> None:
    probability = np.array(
        [[0.0, 0.0], [0.5, 0.94], [0.2, 0.96], [0.94, 0.9], [1.0, 0.0]]
    )

    assert largest_below_level_index(probability, 0.95) == 3
    assert largest_below_level_index(probability, 0.5) == 0
    with pytest.raises(ValueError, match="without a fault"):
        largest_below_level_index(probability + 0.5, 0.5)


def test_matrix_needs_one_interval_per_test(hand_table: DetectionTable) -> None:
    with pytest.raises(ValueError, match="one interval"):
        coverage_matrix(hand_table, INTERVALS_DAYS[:-1], LEVEL, CONFIDENCE)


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


def test_dose_effect_is_the_mean_and_the_largest_over_readable_deliveries() -> None:
    plan = PlanDose(penumbra_mm=2.5, threshold=1.0, coverage=0.98)
    measures = np.array([[0.2, 2.6, 0.9], [np.nan] * 3, [0.4, 3.0, 0.7]])

    effect = dose_effect(measures, plan)

    assert effect is not None
    assert effect.delivery_count == 2
    assert effect.shift_mm == pytest.approx(0.3, abs=ROUND_OFF)
    assert effect.largest_shift_mm == 0.4
    assert effect.blur_rise_mm == pytest.approx(0.3, abs=ROUND_OFF)
    assert effect.coverage_loss_points == pytest.approx(18.0, abs=1e-9)
    assert effect.largest_coverage_loss_points == pytest.approx(28.0, abs=1e-9)
    assert effect.unreadable_count == 1
    # Nothing to describe: no delivery, or none that could be read.
    assert dose_effect(measures[1:2], plan) is None
    assert dose_effect(measures[:0], plan) is None


def slipped(
    key: str, passed: tuple[float, float] | None, all_loss_points: float = 9.0
) -> FaultSlip:
    """Return a fault with a mean loss and a mean shift where every test passes."""
    everything = DoseEffect(10, 2.0, 3.0, 0.0, all_loss_points, 20.0, 0)
    unnoticed = None
    if passed is not None:
        loss_points, shift_mm = passed
        unnoticed = DoseEffect(2, shift_mm, shift_mm, 0.0, loss_points, loss_points, 0)
    return FaultSlip(key, 1.0, False, 0.9, 2 if passed else 0, unnoticed, everything)


def test_ranking_orders_by_the_dose_where_every_test_passes() -> None:
    faults = [
        slipped("small", (0.5, 0.9)),
        slipped("tied_small_shift", (1.5, 0.2)),
        slipped("never_passes", None, all_loss_points=50.0),
        slipped("none", (0.0, 0.1)),
        slipped("large", (4.0, 0.1), all_loss_points=0.0),
        slipped("tied_large_shift", (1.5, 0.9)),
        slipped("none_but_shifted", (0.0, 0.3)),
        slipped("never_passes_either", None),
    ]

    # The loss over all trials, which a test mostly notices, does not count.
    assert [fault.key for fault in ranked(faults)] == [
        "large",
        "tied_large_shift",
        "tied_small_shift",
        "small",
        "none_but_shifted",
        "none",
        "never_passes",
        "never_passes_either",
    ]


# --- the whole analysis ----------------------------------------------------


def small_run(worker_count: int) -> CoverageRunConfig:
    return CoverageRunConfig(
        paired_trial_count=3,
        film_free_trial_count=5,
        magnitude_steps=2,
        detection_level=LEVEL,
        confidence_level=CONFIDENCE,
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

    for name in ("magnitudes", "failed_count", "unreadable_count", "suite_passed"):
        assert np.array_equal(getattr(alone.table, name), getattr(together.table, name))
    assert alone.table.trial_counts == together.table.trial_counts == (5, 3, 5, 5, 3)
    assert alone.matrix == together.matrix
    assert alone.slip_through == together.slip_through
    assert alone.faults == faults
    # The run is not empty: the dose was delivered and something was found.
    assert alone.slip_through.fault_free.shift_mm > 0.0
    assert np.any(alone.table.detection_probability > 0.0)


def test_slip_through_describes_the_trials_that_pass_the_whole_suite(
    program: QAProgram, budget: ErrorBudget, catalogue: dict[str, Fault]
) -> None:
    faults = (catalogue["imager_shift_one"], catalogue["registration_noise"])
    shipped = coverage_study(program, budget, faults, SEED)
    run = small_run(worker_count=1)
    analysis = coverage_analysis(shipped, run)
    table, slip = analysis.table, analysis.slip_through
    tolerance_mm = program.config.end_to_end.tolerance_mm

    assert (slip.trial_count, slip.detection_level) == (3, LEVEL)
    assert slip.end_to_end_tolerance_mm == tolerance_mm
    assert slip.fault_free.delivery_count == 3
    for row, fault in enumerate(slip.faults):
        place = largest_below_level_index(table.detection_probability[row], LEVEL)
        passed = table.suite_passed[:, row, place]
        assert fault.key == faults[row].key
        assert fault.magnitude == table.magnitudes[row, place]
        assert fault.best_detection == np.max(table.detection_probability[row, place])
        assert fault.best_detection < LEVEL
        assert fault.passed_count == np.sum(passed)
        assert fault.all_trials.delivery_count == 3
        if fault.passed is None:
            assert fault.passed_count == 0
            continue
        assert fault.passed.delivery_count == fault.passed_count
        # By construction: the end-to-end test measures this shift on the
        # same delivery, and these trials pass it.
        assert fault.passed.largest_shift_mm < tolerance_mm
        assert fault.passed.shift_mm <= fault.passed.largest_shift_mm
        assert (
            fault.passed.coverage_loss_points
            <= fault.passed.largest_coverage_loss_points
        )
    # Something does pass the whole suite in this small run.
    assert any(fault.passed_count for fault in slip.faults)
    with pytest.raises(ValueError, match="does not hold the faults"):
        slip_through(
            coverage_study(program, budget, faults[::-1], SEED),
            table,
            LEVEL,
            run.run_settings(),
        )


def test_each_fault_is_detected_by_its_designed_test(
    simulator: Simulator, config_dir: Path, designed_test: dict[str, QATest]
) -> None:
    # The milestone statement, on a matrix computed here with the shipped
    # suite on machines at the nominal error budget: at its largest magnitude
    # of interest each fault is detected by the test designed for it. Three
    # trials, so "detected" means in all three.
    shipped = load_coverage_study(simulator, config_dir)
    table = detection_table(
        shipped,
        fault_magnitudes(shipped.faults, 1),
        TrialCounts(3, 3),
        RunSettings(3, 1),
    )

    matrix = coverage_matrix(
        table, suite_intervals_days(shipped.program.config), LEVEL, CONFIDENCE
    )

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
    assert matrix.false_alarm_count == (0,) * len(QATest)
