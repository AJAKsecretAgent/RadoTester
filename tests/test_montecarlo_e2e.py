"""Monte Carlo of the end-to-end test: the parallel runner and what is made of it.

Lengths in mm. Every comparison states its absolute tolerance and switches the
relative one off.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from radotester.montecarlo.budget import (
    ErrorBudget,
    ErrorSample,
    error_budget,
    load_error_budget_config,
    scaled_budget,
)
from radotester.montecarlo.e2e import (
    Delivery,
    E2ERun,
    RssComparison,
    RunSettings,
    draw_error_samples,
    nominal_run,
    rms,
    rss_comparison,
    run_deliveries,
    sample_deliveries,
    summarize_totals,
)
from radotester.simulation import Simulator, planned_target_pose, simulate_e2e
from radotester.viz.style import ErrorSource

SEED = 7012

# Round-off of sums and products of a few numbers of order one.
ROUND_OFF = 1e-12

# An offset this small, in mm, is the round-off of the film reading.
NO_OFFSET_MM = 1e-9

IN_PROCESS = RunSettings(worker_count=1, chunk_size=4)

# The milestone check of small errors: the budget scaled to a fifth, on this
# many samples, run on a few processes to keep the test short.
SMALL_SCALE = 0.2
SMALL_SAMPLE_COUNT = 80
SMALL_RUN = RunSettings(worker_count=4, chunk_size=20)

# With errors a fifth of the nominal ones the offset of a delivery is a few
# hundredths of a millimetre. What then keeps the offset of all sources
# together from being the sum of the offsets of each alone is of second order
# in the errors; it stays under this many mm.
SUPERPOSITION_TOLERANCE_MM = 2e-3

ALL_SOURCES = tuple(ErrorSource)


@pytest.fixture(scope="module")
def budget(config_dir: Path) -> ErrorBudget:
    return error_budget(load_error_budget_config(config_dir / "errors.yaml"))


@pytest.fixture(scope="module")
def samples(simulator: Simulator) -> tuple[ErrorSample, ...]:
    return draw_error_samples(np.random.default_rng(SEED), simulator, 12)


@pytest.fixture(scope="module")
def in_process_run(
    simulator: Simulator, samples: tuple[ErrorSample, ...], budget: ErrorBudget
) -> E2ERun:
    return nominal_run(simulator, samples, budget, IN_PROCESS)


@pytest.fixture(scope="module")
def small_budget(budget: ErrorBudget) -> ErrorBudget:
    return scaled_budget(budget, SMALL_SCALE)


@pytest.fixture(scope="module")
def small_samples(simulator: Simulator) -> tuple[ErrorSample, ...]:
    return draw_error_samples(
        np.random.default_rng(SEED), simulator, SMALL_SAMPLE_COUNT
    )


@pytest.fixture(scope="module")
def small_runs(
    simulator: Simulator,
    small_samples: tuple[ErrorSample, ...],
    small_budget: ErrorBudget,
) -> dict[str, E2ERun]:
    """Return the run of each source alone, by its name, and of ``all`` together.

    Every run delivers the same samples at the budget scaled down.
    """
    cases = {source.value: (source,) for source in ErrorSource} | {"all": ALL_SOURCES}
    deliveries = [
        delivery
        for sources in cases.values()
        for delivery in sample_deliveries(small_samples, small_budget, sources)
    ]
    run = run_deliveries(simulator, deliveries, SMALL_RUN)
    offsets = np.split(run.offset_mm, len(cases))
    penumbras = np.split(run.penumbra_mm, len(cases))
    return {
        name: E2ERun(offset_mm, np.linalg.norm(offset_mm, axis=1), penumbra_mm)
        for name, offset_mm, penumbra_mm in zip(cases, offsets, penumbras, strict=True)
    }


def same_run(first: E2ERun, second: E2ERun) -> bool:
    """Return whether two runs hold the same numbers, bit for bit."""
    return all(
        np.array_equal(getattr(first, name), getattr(second, name))
        for name in ("offset_mm", "total_mm", "penumbra_mm")
    )


# --- the runner ------------------------------------------------------------


def test_run_returns_frozen_arrays_of_the_documented_shapes(
    in_process_run: E2ERun,
) -> None:
    assert len(in_process_run) == 12
    assert in_process_run.offset_mm.shape == (12, 3)
    assert in_process_run.total_mm.shape == (12,)
    assert in_process_run.penumbra_mm.shape == (12,)
    for name in ("offset_mm", "total_mm", "penumbra_mm"):
        with pytest.raises(ValueError, match="read-only"):
            getattr(in_process_run, name)[0] = 0.0


def test_run_holds_what_the_simulator_returns_for_each_delivery(
    simulator: Simulator,
    samples: tuple[ErrorSample, ...],
    budget: ErrorBudget,
    in_process_run: E2ERun,
) -> None:
    deliveries = sample_deliveries(samples, budget, ALL_SOURCES)

    for index in (0, 5, 11):
        delivery = deliveries[index]
        direct = simulate_e2e(
            simulator, delivery.state, delivery.noise, planned_target_pose()
        )
        assert np.array_equal(in_process_run.offset_mm[index], direct.offset_mm)
        assert in_process_run.penumbra_mm[index] == direct.penumbra_mm
        assert in_process_run.total_mm[index] == pytest.approx(
            direct.total_mm, rel=0.0, abs=ROUND_OFF
        )
    assert np.all(in_process_run.total_mm > NO_OFFSET_MM)


@pytest.mark.parametrize(
    "settings",
    [
        RunSettings(worker_count=1, chunk_size=1),
        RunSettings(worker_count=1, chunk_size=50),
        RunSettings(worker_count=3, chunk_size=4),
        RunSettings(worker_count=3, chunk_size=5),
    ],
)
def test_run_is_bit_identical_for_any_worker_count_and_chunking(
    simulator: Simulator,
    samples: tuple[ErrorSample, ...],
    budget: ErrorBudget,
    in_process_run: E2ERun,
    settings: RunSettings,
) -> None:
    assert same_run(nominal_run(simulator, samples, budget, settings), in_process_run)


def test_run_is_the_same_for_the_same_seed_and_differs_for_another(
    simulator: Simulator, budget: ErrorBudget, in_process_run: E2ERun
) -> None:
    again = draw_error_samples(np.random.default_rng(SEED), simulator, 3)
    other = draw_error_samples(np.random.default_rng(SEED + 1), simulator, 3)

    repeated = nominal_run(simulator, again, budget, IN_PROCESS)
    changed = nominal_run(simulator, other, budget, IN_PROCESS)

    assert np.array_equal(repeated.offset_mm, in_process_run.offset_mm[:3])
    assert np.array_equal(repeated.penumbra_mm, in_process_run.penumbra_mm[:3])
    assert not np.any(changed.offset_mm == in_process_run.offset_mm[:3])


def test_sample_depends_on_the_seed_and_its_index_not_on_the_count(
    simulator: Simulator, samples: tuple[ErrorSample, ...]
) -> None:
    fewer = draw_error_samples(np.random.default_rng(SEED), simulator, 5)

    for index in range(5):
        assert np.array_equal(
            fewer[index].encoder_offset, samples[index].encoder_offset
        )
        assert np.array_equal(fewer[index].camera_shift, samples[index].camera_shift)
        assert np.array_equal(
            fewer[index].noise.detector, samples[index].noise.detector
        )
    assert not np.array_equal(samples[0].encoder_offset, samples[1].encoder_offset)


def test_drawing_samples_takes_nothing_from_the_generator_itself(
    simulator: Simulator,
) -> None:
    rng = np.random.default_rng(SEED)
    draw_error_samples(rng, simulator, 4)

    assert rng.standard_normal() == np.random.default_rng(SEED).standard_normal()


def test_machine_free_of_error_delivers_the_plan(
    simulator: Simulator, samples: tuple[ErrorSample, ...], budget: ErrorBudget
) -> None:
    run = nominal_run(simulator, samples[:2], scaled_budget(budget, 0.0), IN_PROCESS)

    np.testing.assert_allclose(run.offset_mm, 0.0, rtol=0.0, atol=NO_OFFSET_MM)
    np.testing.assert_allclose(run.total_mm, 0.0, rtol=0.0, atol=NO_OFFSET_MM)


def test_deliveries_carry_the_noise_of_their_samples(
    samples: tuple[ErrorSample, ...], budget: ErrorBudget
) -> None:
    deliveries = sample_deliveries(samples, budget, [ErrorSource.TOOL_POSE])

    assert len(deliveries) == len(samples)
    for sample, delivery in zip(samples, deliveries, strict=True):
        assert isinstance(delivery, Delivery)
        assert delivery.noise is sample.noise
        assert delivery.state.imaging.pixel_noise_px == 0.0
        assert np.all(delivery.state.arm.tool_offset_mm != 0.0)
        assert np.all(delivery.state.arm.encoder_offset_rad == 0.0)


def test_run_of_nothing_is_refused(simulator: Simulator) -> None:
    with pytest.raises(ValueError, match="no delivery"):
        run_deliveries(simulator, [], IN_PROCESS)


@pytest.mark.parametrize(("workers", "chunk"), [(0, 5), (2, 0), (-1, 5)])
def test_run_settings_must_be_positive(workers: int, chunk: int) -> None:
    with pytest.raises(ValueError, match="at least one"):
        RunSettings(worker_count=workers, chunk_size=chunk)


def test_run_arrays_must_describe_the_same_deliveries(in_process_run: E2ERun) -> None:
    with pytest.raises(ValueError, match="total_mm"):
        replace(in_process_run, total_mm=np.zeros(11))
    with pytest.raises(ValueError, match="offset_mm"):
        replace(in_process_run, offset_mm=np.zeros((12, 2)))


# --- summary ---------------------------------------------------------------


def test_summary_of_hand_values() -> None:
    summary = summarize_totals(np.array([0.1, 0.2, 0.3, 0.4, 1.0]), 0.95)

    assert summary.sample_count == 5
    assert summary.mean_mm == pytest.approx(0.4, rel=0.0, abs=ROUND_OFF)
    # Sample variance: (0.09 + 0.04 + 0.01 + 0 + 0.36) / 4 = 0.125.
    assert summary.sd_mm == pytest.approx(0.125**0.5, rel=0.0, abs=ROUND_OFF)
    assert summary.median_mm == pytest.approx(0.3, rel=0.0, abs=ROUND_OFF)
    # The 95th percentile lies 0.8 of the way from 0.4 to 1.0.
    assert summary.upper_percentile_mm == pytest.approx(0.88, rel=0.0, abs=ROUND_OFF)
    assert summary.tolerance_mm == 0.95
    assert summary.fraction_above == pytest.approx(0.2, rel=0.0, abs=ROUND_OFF)


def test_offset_on_the_tolerance_is_not_above_it() -> None:
    summary = summarize_totals(np.array([0.5, 0.95, 0.96, 2.0]), 0.95)

    assert summary.fraction_above == 0.5


def test_rms_and_root_sum_of_squares_of_hand_values() -> None:
    comparison = RssComparison(
        sample_count=9,
        sources=(ErrorSource.TOOL_POSE, ErrorSource.CAMERA_TILT),
        source_rms_mm=np.array([3.0, 4.0]),
        full_rms_mm=5.5,
    )

    assert rms(np.array([1.0, 7.0])) == pytest.approx(5.0, rel=0.0, abs=ROUND_OFF)
    assert comparison.rss_mm == pytest.approx(5.0, rel=0.0, abs=ROUND_OFF)
    with pytest.raises(ValueError, match="source_rms_mm"):
        replace(comparison, source_rms_mm=np.array([3.0, 4.0, 5.0]))


# --- sources one at a time against all together ----------------------------


def test_comparison_is_made_of_the_runs_of_each_source_and_of_all(
    simulator: Simulator,
    small_samples: tuple[ErrorSample, ...],
    small_budget: ErrorBudget,
    small_runs: dict[str, E2ERun],
) -> None:
    count = 5

    comparison = rss_comparison(
        simulator, small_samples[:count], small_budget, IN_PROCESS
    )

    assert comparison.sample_count == count
    assert comparison.sources == ALL_SOURCES
    expected = [
        rms(small_runs[source.value].total_mm[:count]) for source in ErrorSource
    ]
    np.testing.assert_allclose(
        comparison.source_rms_mm, expected, rtol=0.0, atol=ROUND_OFF
    )
    assert comparison.full_rms_mm == pytest.approx(
        rms(small_runs["all"].total_mm[:count]), rel=0.0, abs=ROUND_OFF
    )
    assert comparison.rss_mm == pytest.approx(
        float(np.linalg.norm(expected)), rel=0.0, abs=ROUND_OFF
    )


def test_small_errors_add_as_vectors(small_runs: dict[str, E2ERun]) -> None:
    alone = sum(small_runs[source.value].offset_mm for source in ErrorSource)

    np.testing.assert_allclose(
        small_runs["all"].offset_mm,
        alone,
        rtol=0.0,
        atol=SUPERPOSITION_TOLERANCE_MM,
    )
    # The offsets themselves are many times larger than that tolerance.
    assert rms(small_runs["all"].total_mm) > 10 * SUPERPOSITION_TOLERANCE_MM


def test_small_independent_errors_agree_with_root_sum_square(
    small_runs: dict[str, E2ERun],
) -> None:
    # Milestone check. For small errors the offset of a delivery is the sum
    # of the offsets v_s that each source causes alone, so the mean square of
    # all together is the sum of the mean squares of each alone plus twice
    # the mean of every cross product v_s . v_t. For independent sources of
    # zero mean each cross product has zero expectation and a variance of at
    # most r_s^2 r_t^2 per sample, r being the root-mean-square offsets, with
    # equality when both vectors keep to one line. The tolerance is two
    # standard errors of the sum of the cross terms at that upper bound,
    # which is about three and a half where the vectors point every way.
    square = {name: rms(run.total_mm) ** 2 for name, run in small_runs.items()}
    full_square = square.pop("all")
    alone = np.array(list(square.values()))
    pairs = (np.sum(alone) ** 2 - np.sum(alone**2)) / 2.0
    standard_error = np.sqrt(4.0 * pairs / SMALL_SAMPLE_COUNT)

    assert len(alone) == len(ErrorSource)
    assert abs(full_square - np.sum(alone)) < 2.0 * standard_error
    # The check has teeth: the tolerance is a fraction of what it bounds, and
    # the sources are far from adding linearly.
    assert 2.0 * standard_error < 0.3 * full_square
    assert np.sum(np.sqrt(alone)) > 1.5 * np.sqrt(full_square)
