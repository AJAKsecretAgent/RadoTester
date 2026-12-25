"""Variance-based sensitivity: Sobol indices of grouped inputs, and of the simulator.

Every comparison states its absolute tolerance and switches the relative one
off.
"""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from radotester.montecarlo.budget import (
    ErrorBudget,
    error_budget,
    load_error_budget_config,
)
from radotester.montecarlo.e2e import RunSettings
from radotester.montecarlo.sensitivity import (
    NOISE_SOURCES,
    NORMAL,
    UNIFORM,
    BudgetStudy,
    GroupedInputs,
    SobolIndices,
    SobolSettings,
    StudySettings,
    budget_study,
    design_sample,
    simulator_inputs,
    sobol_design,
    sobol_indices,
    source_sensitivity,
)
from radotester.simulation import Simulator
from radotester.viz.style import ErrorSource

SEED = 9310

# Settings of the checks on functions whose indices are known. With a base
# sample of 2048 the estimates of these functions scatter by about 0.02; the
# tolerance on an index is 0.06.
ANALYTIC = SobolSettings(
    base_sample_count=2048, resample_count=50, confidence_level=0.95
)
INDEX_TOLERANCE = 0.06

# Four inputs in three groups, the groups deliberately not in alphabetical
# order: the indices must come back in the order of first appearance.
LINEAR_INPUTS = GroupedInputs(
    groups=("pair", "pair", "single", "idle"),
    distributions=(NORMAL, NORMAL, NORMAL, NORMAL),
)

# The smallest study of the simulator: a base sample of two.
TINY = StudySettings(
    sobol=SobolSettings(base_sample_count=2, resample_count=10, confidence_level=0.9),
    comparison_sample_count=2,
    run=RunSettings(worker_count=1, chunk_size=8),
)

EXPECTED_SOURCES = tuple(ErrorSource)
EXPECTED_INPUT_COUNT = 43


def linear(design: np.ndarray) -> np.ndarray:
    """Return x0 + x1 + 2 x2 for each row of ``design``."""
    values: np.ndarray = design[:, 0] + design[:, 1] + 2.0 * design[:, 2]
    return values


def product(design: np.ndarray) -> np.ndarray:
    """Return x0 x1 for each row of ``design``."""
    values: np.ndarray = design[:, 0] * design[:, 1]
    return values


def indices_of(
    inputs: GroupedInputs, model: Callable[[np.ndarray], np.ndarray], seed: int = SEED
) -> tuple[np.ndarray, SobolIndices]:
    """Return the design of ``inputs`` and the indices of ``model`` on it."""
    rng = np.random.default_rng(seed)
    design = sobol_design(inputs, ANALYTIC, rng)
    return design, sobol_indices(inputs, model(design), ANALYTIC, rng)


@pytest.fixture(scope="module")
def budget(config_dir: Path) -> ErrorBudget:
    return error_budget(load_error_budget_config(config_dir / "errors.yaml"))


@pytest.fixture(scope="module")
def tiny_study(simulator: Simulator, budget: ErrorBudget) -> BudgetStudy:
    return budget_study(simulator, budget, TINY, np.random.default_rng(SEED))


# --- functions with known indices ------------------------------------------


def test_design_has_one_row_per_evaluation_and_one_column_per_input() -> None:
    design, _ = indices_of(LINEAR_INPUTS, linear)

    # Three groups: the base sample times three plus two.
    assert design.shape == (2048 * 5, 4)


def test_normal_inputs_of_the_design_are_standard_normal() -> None:
    design, _ = indices_of(LINEAR_INPUTS, linear)

    # 10240 values per column: the mean is known to 0.01, the variance to
    # 0.014 if the rows were independent; the tolerance is 0.05.
    np.testing.assert_allclose(design.mean(axis=0), 0.0, rtol=0.0, atol=0.05)
    np.testing.assert_allclose(design.var(axis=0), 1.0, rtol=0.0, atol=0.05)
    assert np.max(np.abs(design)) > 2.5


def test_linear_function_of_grouped_normal_inputs_recovers_its_indices() -> None:
    # y = x0 + x1 + 2 x2 with unit-variance inputs has variance 1 + 1 + 4:
    # the pair explains 2/6, the single input 4/6, the idle input nothing,
    # and a sum has no interactions, so the total order equals the first.
    _, indices = indices_of(LINEAR_INPUTS, linear)

    assert LINEAR_INPUTS.group_names == ("pair", "single", "idle")
    expected = [1.0 / 3.0, 2.0 / 3.0, 0.0]
    np.testing.assert_allclose(
        indices.first_order, expected, rtol=0.0, atol=INDEX_TOLERANCE
    )
    np.testing.assert_allclose(
        indices.total_order, expected, rtol=0.0, atol=INDEX_TOLERANCE
    )


def test_confidence_intervals_are_positive_and_cover_the_known_indices() -> None:
    _, indices = indices_of(LINEAR_INPUTS, linear)

    for half_width in (indices.first_order_conf[:2], indices.total_order_conf[:2]):
        assert np.all(half_width > 0.0)
        assert np.all(half_width < INDEX_TOLERANCE)
    # An input that does nothing is known to do nothing.
    assert indices.total_order_conf[2] == 0.0


def test_pure_interaction_shows_in_the_total_order_only() -> None:
    # y = x0 x1 with independent inputs of zero mean: neither explains any
    # variance alone, and each takes part in all of it.
    inputs = GroupedInputs(groups=("a", "b"), distributions=(NORMAL, NORMAL))

    _, indices = indices_of(inputs, product)

    np.testing.assert_allclose(indices.first_order, 0.0, rtol=0.0, atol=0.1)
    np.testing.assert_allclose(indices.total_order, 1.0, rtol=0.0, atol=0.15)


def test_uniform_input_keeps_to_the_unit_interval_with_its_variance() -> None:
    # y = x0 + x1 with x0 standard normal and x1 uniform on the unit
    # interval, variance 1/12: the normal input explains 12/13.
    inputs = GroupedInputs(groups=("n", "u"), distributions=(NORMAL, UNIFORM))
    rng = np.random.default_rng(SEED)
    design = sobol_design(inputs, ANALYTIC, rng)

    indices = sobol_indices(inputs, design[:, 0] + design[:, 1], ANALYTIC, rng)

    assert design[:, 1].min() >= 0.0
    assert design[:, 1].max() <= 1.0
    assert design[:, 1].var() == pytest.approx(1.0 / 12.0, rel=0.0, abs=0.005)
    np.testing.assert_allclose(
        indices.first_order, [12.0 / 13.0, 1.0 / 13.0], rtol=0.0, atol=INDEX_TOLERANCE
    )


def test_indices_are_the_same_for_the_same_seed_and_differ_for_another() -> None:
    design, first = indices_of(LINEAR_INPUTS, linear)
    design_again, again = indices_of(LINEAR_INPUTS, linear)
    design_other, other = indices_of(LINEAR_INPUTS, linear, seed=SEED + 1)

    assert np.array_equal(design, design_again)
    assert not np.array_equal(design, design_other)
    for name in ("first_order", "first_order_conf", "total_order", "total_order_conf"):
        assert np.array_equal(getattr(first, name), getattr(again, name))
    assert not np.array_equal(first.first_order, other.first_order)
    assert not np.array_equal(first.first_order_conf, other.first_order_conf)


def test_inputs_need_one_distribution_each() -> None:
    with pytest.raises(ValueError, match="2 groups for 1 inputs"):
        GroupedInputs(groups=("a", "b"), distributions=(NORMAL,))


def test_indices_must_hold_one_value_per_group() -> None:
    _, indices = indices_of(LINEAR_INPUTS, linear)

    with pytest.raises(ValueError, match="total_order"):
        replace(indices, total_order=np.zeros(2))
    with pytest.raises(ValueError, match="read-only"):
        indices.first_order[0] = 1.0


# --- the simulator ---------------------------------------------------------


def test_simulator_inputs_are_grouped_by_error_source(simulator: Simulator) -> None:
    inputs = simulator_inputs(simulator)

    assert len(inputs.groups) == EXPECTED_INPUT_COUNT
    assert inputs.group_names == tuple(source.value for source in ErrorSource)
    assert inputs.distributions == (NORMAL,) * 41 + (UNIFORM,) * 2
    assert inputs.groups[-2:] == ("detector_noise", "registration_noise")
    assert NOISE_SOURCES == (
        ErrorSource.DETECTOR_NOISE,
        ErrorSource.REGISTRATION_NOISE,
    )
    assert inputs.groups.count("link_geometry") == 18
    assert inputs.groups.count("detector_noise") == 1


def test_row_of_the_design_becomes_its_sample(simulator: Simulator) -> None:
    row = np.concatenate([np.arange(41.0), [0.25, 0.75]])

    sample = design_sample(simulator, row)

    assert np.array_equal(sample.encoder_offset, [0, 1, 2, 3, 4, 5])
    assert np.array_equal(sample.camera_shift, [[35, 36, 37], [38, 39, 40]])
    assert len(sample.noise) == len(simulator.room.nodes)
    # The noise arrays are standard normal draws: 2240 and 420 numbers.
    assert sample.noise.detector.var() == pytest.approx(1.0, rel=0.0, abs=0.15)
    assert sample.noise.position.var() == pytest.approx(1.0, rel=0.0, abs=0.3)


def test_each_noise_input_generates_the_noise_of_its_own_source(
    simulator: Simulator,
) -> None:
    scalars = np.zeros(41)
    base = design_sample(simulator, np.concatenate([scalars, [0.25, 0.75]]))
    again = design_sample(simulator, np.concatenate([scalars, [0.25, 0.75]]))
    other_detector = design_sample(simulator, np.concatenate([scalars, [0.26, 0.75]]))
    other_registration = design_sample(
        simulator, np.concatenate([scalars, [0.25, 0.76]])
    )
    swapped = design_sample(simulator, np.concatenate([scalars, [0.75, 0.25]]))

    assert np.array_equal(base.noise.detector, again.noise.detector)
    assert np.array_equal(base.noise.rotation, again.noise.rotation)
    assert not np.array_equal(base.noise.detector, other_detector.noise.detector)
    assert np.array_equal(base.noise.position, other_detector.noise.position)
    assert np.array_equal(base.noise.rotation, other_detector.noise.rotation)
    assert np.array_equal(base.noise.detector, other_registration.noise.detector)
    assert not np.array_equal(base.noise.position, other_registration.noise.position)
    assert not np.array_equal(base.noise.rotation, other_registration.noise.rotation)
    # The two registration arrays are different draws of one generator.
    assert not np.array_equal(base.noise.position, base.noise.rotation)
    assert not np.array_equal(base.noise.detector, swapped.noise.detector)


def test_tiny_study_of_the_simulator_returns_indices_per_source(
    tiny_study: BudgetStudy,
) -> None:
    sensitivity = tiny_study.sensitivity

    assert sensitivity.sources == EXPECTED_SOURCES
    # A base sample of two, times seven sources plus two.
    assert sensitivity.evaluation_count == 18
    assert sensitivity.confidence_level == 0.9
    for indices in (sensitivity.offset, sensitivity.penumbra):
        for name in (
            "first_order",
            "first_order_conf",
            "total_order",
            "total_order_conf",
        ):
            values = getattr(indices, name)
            assert values.shape == (7,)
            assert np.all(np.isfinite(values))
    assert not np.array_equal(
        sensitivity.offset.total_order, sensitivity.penumbra.total_order
    )


def test_tiny_study_compares_each_source_with_all_together(
    tiny_study: BudgetStudy,
) -> None:
    comparison = tiny_study.comparison

    assert comparison.sample_count == 2
    assert comparison.sources == EXPECTED_SOURCES
    assert np.all(comparison.source_rms_mm > 0.0)
    assert comparison.full_rms_mm > np.max(comparison.source_rms_mm) / 2.0


def test_study_is_the_same_for_the_same_seed_and_differs_for_another(
    simulator: Simulator, budget: ErrorBudget, tiny_study: BudgetStudy
) -> None:
    again = source_sensitivity(simulator, budget, TINY, np.random.default_rng(SEED))
    other = source_sensitivity(simulator, budget, TINY, np.random.default_rng(SEED + 1))

    for output in ("offset", "penumbra"):
        first = getattr(tiny_study.sensitivity, output)
        for name in ("first_order", "first_order_conf", "total_order"):
            assert np.array_equal(
                getattr(first, name), getattr(getattr(again, output), name)
            )
        assert not np.array_equal(first.total_order, getattr(other, output).total_order)
