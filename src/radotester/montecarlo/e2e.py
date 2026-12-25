"""Monte Carlo of the end-to-end test: many simulated deliveries, run in parallel.

Each delivery is one machine state with the noise of its localisations,
delivered to a phantom at its planned pose. Lengths in mm; the offsets are in
the ``target`` frame.
"""

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial

import numpy as np

from radotester.dose.e2e import SPACE_DIMENSIONS
from radotester.errors.imaging import LocalizationNoise
from radotester.errors.sources import ErrorSource
from radotester.errors.state import MachineState
from radotester.montecarlo.budget import (
    ErrorBudget,
    ErrorSample,
    draw_error_sample,
    machine_state,
)
from radotester.simulation import Simulator, planned_target_pose, simulate_e2e
from radotester.transforms import FloatArray, freeze_fields

# With this many workers the deliveries run in the calling process.
IN_PROCESS_WORKER_COUNT = 1

# The percentage of deliveries that the upper percentile of a summary bounds.
UPPER_PERCENTILE = 95.0


@dataclass(frozen=True)
class RunSettings:
    """How a batch of deliveries is spread over processes.

    Neither value changes a result.

    Attributes
    ----------
    worker_count
        Number of worker processes; with one, the batch runs in the calling
        process.
    chunk_size
        Number of deliveries handed to a worker at a time.

    Raises
    ------
    ValueError
        If either value is less than one.
    """

    worker_count: int
    chunk_size: int

    def __post_init__(self) -> None:
        """Check that both counts are positive."""
        if min(self.worker_count, self.chunk_size) < 1:
            raise ValueError(
                "worker_count and chunk_size must be at least one, got "
                f"{self.worker_count} and {self.chunk_size}"
            )


@dataclass(frozen=True, eq=False)
class Delivery:
    """One simulated delivery: the machine and the noise of its localisations.

    Attributes
    ----------
    state
        How the real machine differs from the nominal one.
    noise
        Unit-variance draws of the localisations, one acquisition per node.
    """

    state: MachineState
    noise: LocalizationNoise


@dataclass(frozen=True, eq=False)
class E2ERun:
    """End-to-end results of a batch of deliveries, in the order of the batch.

    Attributes
    ----------
    offset_mm
        Displacement of the delivered dose from the planned dose in the
        target frame, shape (n, 3).
    total_mm
        Length of each offset, shape (n,).
    penumbra_mm
        Blur of the delivered films of each delivery, shape (n,).
    """

    offset_mm: FloatArray
    total_mm: FloatArray
    penumbra_mm: FloatArray

    def __post_init__(self) -> None:
        """Freeze the arrays and check that they describe the same deliveries."""
        freeze_fields(self, {"offset_mm": (-1, SPACE_DIMENSIONS)})
        per_delivery = (len(self.offset_mm),)
        freeze_fields(self, dict.fromkeys(("total_mm", "penumbra_mm"), per_delivery))

    def __len__(self) -> int:
        """Return the number of deliveries."""
        return len(self.offset_mm)


def _measure_chunk(simulator: Simulator, deliveries: Sequence[Delivery]) -> FloatArray:
    """Return the offset and the blur of each delivery, shape (n, 4), mm.

    The first three columns are the offset in the target frame, the last is
    the blur of the films.
    """
    T_room_target = planned_target_pose()
    results = [
        simulate_e2e(simulator, delivery.state, delivery.noise, T_room_target)
        for delivery in deliveries
    ]
    return np.array([[*result.offset_mm, result.penumbra_mm] for result in results])


def run_deliveries(
    simulator: Simulator, deliveries: Sequence[Delivery], settings: RunSettings
) -> E2ERun:
    """Return the end-to-end result of every delivery, the phantom as planned.

    Each result depends on its own delivery alone, so the run is the same,
    bit for bit, for any number of workers and any chunk size.

    Raises
    ------
    ValueError
        If ``deliveries`` is empty, or a delivery cannot be simulated or read,
        as ``simulate_e2e`` states.
    """
    if not deliveries:
        raise ValueError("there is no delivery to run")
    step = settings.chunk_size
    chunks = [deliveries[i : i + step] for i in range(0, len(deliveries), step)]
    measure = partial(_measure_chunk, simulator)
    if settings.worker_count == IN_PROCESS_WORKER_COUNT:
        measured = [measure(chunk) for chunk in chunks]
    else:
        with ProcessPoolExecutor(max_workers=settings.worker_count) as pool:
            measured = list(pool.map(measure, chunks))
    table = np.concatenate(measured)
    offset_mm = table[:, :SPACE_DIMENSIONS]
    total_mm = np.linalg.norm(offset_mm, axis=1)
    return E2ERun(offset_mm, total_mm, table[:, SPACE_DIMENSIONS])


def draw_error_samples(
    rng: np.random.Generator, simulator: Simulator, count: int
) -> tuple[ErrorSample, ...]:
    """Return ``count`` independent draws of every error source.

    Each sample is drawn from its own child of ``rng``, spawned through the
    seed sequence of ``rng``: sample i of a freshly seeded generator depends
    only on the seed and on i, not on ``count``. Nothing is drawn from
    ``rng`` itself.
    """
    return tuple(draw_error_sample(child, simulator) for child in rng.spawn(count))


def sample_deliveries(
    samples: Sequence[ErrorSample],
    budget: ErrorBudget,
    sources: Sequence[ErrorSource],
) -> list[Delivery]:
    """Return the delivery of each sample with only ``sources`` active.

    The standard deviations of ``budget`` are in mm, rad and px.
    """
    return [
        Delivery(machine_state(sample, budget, sources), sample.noise)
        for sample in samples
    ]


def nominal_run(
    simulator: Simulator,
    samples: Sequence[ErrorSample],
    budget: ErrorBudget,
    settings: RunSettings,
) -> E2ERun:
    """Return the end-to-end results of ``samples`` with every error source active."""
    deliveries = sample_deliveries(samples, budget, tuple(ErrorSource))
    return run_deliveries(simulator, deliveries, settings)


def rms(values: FloatArray) -> float:
    """Return the root mean square of ``values``, in their unit."""
    return float(np.sqrt(np.mean(np.square(values))))


@dataclass(frozen=True, eq=False)
class RssComparison:
    """Per-source contributions to the end-to-end offset against the full run.

    Every run uses the same samples. All values are root-mean-square total
    offsets in mm.

    Attributes
    ----------
    sample_count
        Number of samples behind every value.
    sources
        The error sources, in the order of ``source_rms_mm``.
    source_rms_mm
        With each source alone active, shape (n_sources,).
    full_rms_mm
        With every source active.
    """

    sample_count: int
    sources: tuple[ErrorSource, ...]
    source_rms_mm: FloatArray
    full_rms_mm: float

    def __post_init__(self) -> None:
        """Freeze the contributions and check that there is one per source."""
        freeze_fields(self, {"source_rms_mm": (len(self.sources),)})

    @property
    def rss_mm(self) -> float:
        """Root sum of squares of the per-source contributions, mm."""
        return float(np.sqrt(np.sum(np.square(self.source_rms_mm))))


def rss_comparison(
    simulator: Simulator,
    samples: Sequence[ErrorSample],
    budget: ErrorBudget,
    settings: RunSettings,
) -> RssComparison:
    """Return the contribution of each error source alone and of all together.

    ``samples`` are delivered once per error source, with that source alone
    active, and once with every source active, at the standard deviations of
    ``budget`` (mm, rad, px).
    """
    sources = tuple(ErrorSource)
    cases = [*((source,) for source in sources), sources]
    deliveries = [
        delivery
        for active in cases
        for delivery in sample_deliveries(samples, budget, active)
    ]
    run = run_deliveries(simulator, deliveries, settings)
    per_case = [rms(totals) for totals in np.split(run.total_mm, len(cases))]
    return RssComparison(len(samples), sources, np.array(per_case[:-1]), per_case[-1])


@dataclass(frozen=True)
class E2ESummary:
    """Summary of the total end-to-end offsets of a run, in mm.

    Attributes
    ----------
    sample_count
        Number of deliveries summarised.
    mean_mm, sd_mm, median_mm
        Mean, sample standard deviation and median of the total offset.
    upper_percentile_mm
        The 95th percentile of the total offset.
    tolerance_mm
        The end-to-end tolerance the run is held against.
    fraction_above
        Fraction of the deliveries whose total offset exceeds the tolerance.
    """

    sample_count: int
    mean_mm: float
    sd_mm: float
    median_mm: float
    upper_percentile_mm: float
    tolerance_mm: float
    fraction_above: float


def summarize_totals(total_mm: FloatArray, tolerance_mm: float) -> E2ESummary:
    """Return the summary of total offsets, shape (n,) in mm, n at least two.

    ``tolerance_mm`` is the end-to-end tolerance in mm.
    """
    return E2ESummary(
        sample_count=len(total_mm),
        mean_mm=float(np.mean(total_mm)),
        sd_mm=float(np.std(total_mm, ddof=1)),
        median_mm=float(np.median(total_mm)),
        upper_percentile_mm=float(np.percentile(total_mm, UPPER_PERCENTILE)),
        tolerance_mm=tolerance_mm,
        fraction_above=float(np.mean(total_mm > tolerance_mm)),
    )
