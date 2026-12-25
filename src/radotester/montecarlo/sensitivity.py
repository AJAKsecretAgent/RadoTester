"""Variance-based sensitivity of the end-to-end test to each error source.

Sobol indices, estimated by SALib on a Saltelli design in which all inputs of
one error source form one group. The inputs of the simulator are the scalar
draws of an error sample, each a standard normal number, and one input per
noise source, uniform on the unit interval, from which the noise arrays of
that source are generated. Lengths in mm.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import sobol as sobol_sample

from radotester.errors.imaging import LocalizationNoise
from radotester.errors.sources import ErrorSource
from radotester.montecarlo.budget import (
    ErrorBudget,
    ErrorSample,
    sample_from_scalars,
    scalar_sources,
)
from radotester.montecarlo.e2e import (
    RssComparison,
    draw_error_samples,
    nominal_run,
    rss_comparison,
)
from radotester.montecarlo.parallel import RunSettings
from radotester.simulation import Simulator
from radotester.transforms import FloatArray, freeze_fields

# Distributions of an input, as SALib names them, each with the two numbers
# that SALib takes as its bounds: the mean and the standard deviation of a
# standard normal input, and the ends of the unit interval of a uniform one.
NORMAL = "norm"
UNIFORM = "unif"
UNIT_BOUNDS = (0.0, 1.0)

# The noise sources, in the order of their inputs after the scalar draws.
NOISE_SOURCES = (ErrorSource.DETECTOR_NOISE, ErrorSource.REGISTRATION_NOISE)


@dataclass(frozen=True)
class SobolSettings:
    """How the Sobol indices are estimated.

    Attributes
    ----------
    base_sample_count
        Size of the base sample, a power of two; the design holds this many
        rows times the number of groups plus two.
    resample_count
        Number of bootstrap resamples behind each confidence interval.
    confidence_level
        Level of the confidence intervals, between zero and one.
    """

    base_sample_count: int
    resample_count: int
    confidence_level: float


@dataclass(frozen=True, eq=False)
class SobolIndices:
    """Sobol indices of one output, one value per group of inputs.

    Attributes
    ----------
    first_order
        Share of the variance of the output explained by each group alone,
        shape (n_groups,).
    first_order_conf
        Half-width of the confidence interval of ``first_order``, shape
        (n_groups,).
    total_order
        Share of the variance in which each group takes part, alone or in
        interaction with others, shape (n_groups,).
    total_order_conf
        Half-width of the confidence interval of ``total_order``, shape
        (n_groups,).
    """

    first_order: FloatArray
    first_order_conf: FloatArray
    total_order: FloatArray
    total_order_conf: FloatArray

    def __post_init__(self) -> None:
        """Freeze the arrays and check that they hold one value per group."""
        freeze_fields(self, {"first_order": (-1,)})
        others = ("first_order_conf", "total_order", "total_order_conf")
        freeze_fields(self, dict.fromkeys(others, self.first_order.shape))


@dataclass(frozen=True)
class GroupedInputs:
    """The inputs of a sensitivity analysis and the group of each.

    Attributes
    ----------
    groups
        Name of the group of each input, in input order.
    distributions
        Distribution of each input: ``NORMAL``, standard normal, or
        ``UNIFORM``, uniform on the unit interval.

    Raises
    ------
    ValueError
        If the two do not hold one entry per input.
    """

    groups: tuple[str, ...]
    distributions: tuple[str, ...]

    def __post_init__(self) -> None:
        """Check that every input has a group and a distribution."""
        if len(self.groups) != len(self.distributions):
            raise ValueError(
                f"{len(self.groups)} groups for {len(self.distributions)} inputs"
            )

    @property
    def group_names(self) -> tuple[str, ...]:
        """The groups, each once, in the order of their first input."""
        return tuple(dict.fromkeys(self.groups))


def _problem(inputs: GroupedInputs) -> dict[str, Any]:
    """Return the problem definition of ``inputs`` as SALib takes it."""
    count = len(inputs.groups)
    return {
        "num_vars": count,
        "names": [f"input_{index}" for index in range(count)],
        "groups": list(inputs.groups),
        "dists": list(inputs.distributions),
        "bounds": [list(UNIT_BOUNDS)] * count,
    }


def sobol_design(
    inputs: GroupedInputs, settings: SobolSettings, rng: np.random.Generator
) -> FloatArray:
    """Return the input values at which the model is to be evaluated.

    Returns
    -------
    One row per evaluation and one column per input, shape
    (base_sample_count * (n_groups + 2), n_inputs): every value follows the
    distribution of its input. The scrambling of the sequence is drawn from
    ``rng``.
    """
    design: FloatArray = sobol_sample.sample(
        _problem(inputs),
        settings.base_sample_count,
        calc_second_order=False,
        seed=rng,
    )
    return design


def sobol_indices(
    inputs: GroupedInputs,
    outputs: FloatArray,
    settings: SobolSettings,
    rng: np.random.Generator,
) -> SobolIndices:
    """Return the Sobol indices of one output for each group of ``inputs``.

    Parameters
    ----------
    inputs
        The inputs and their groups, as given to ``sobol_design``.
    outputs
        The output at each row of that design, shape (n_rows,).
    settings
        The settings the design was made with.
    rng
        Source of the bootstrap resamples behind the confidence intervals.

    Returns
    -------
    The indices in the order of ``inputs.group_names``.
    """
    analysis: dict[str, FloatArray] = sobol_analyze.analyze(
        _problem(inputs),
        outputs,
        calc_second_order=False,
        num_resamples=settings.resample_count,
        conf_level=settings.confidence_level,
        seed=rng,
    )
    return SobolIndices(
        analysis["S1"], analysis["S1_conf"], analysis["ST"], analysis["ST_conf"]
    )


def simulator_inputs(simulator: Simulator) -> GroupedInputs:
    """Return the inputs of ``simulator``, grouped by error source.

    The scalar draws of an error sample come first, in the order of
    ``scalar_sources`` and each standard normal; one uniform input per noise
    source follows, in the order of ``NOISE_SOURCES``.
    """
    scalars = scalar_sources(len(simulator.room.imaging.cameras))
    return GroupedInputs(
        groups=tuple(source.value for source in (*scalars, *NOISE_SOURCES)),
        distributions=(NORMAL,) * len(scalars) + (UNIFORM,) * len(NOISE_SOURCES),
    )


def _noise_generator(value: float) -> np.random.Generator:
    """Return the generator that the uniform input ``value`` stands for.

    It is seeded with the bit pattern of ``value``, so equal inputs give
    equal noise and different inputs give unrelated noise.
    """
    return np.random.default_rng(int(np.float64(value).view(np.uint64)))


def design_sample(simulator: Simulator, row: FloatArray) -> ErrorSample:
    """Return the error sample that one row of the design of ``simulator`` holds.

    ``row`` has shape (n_inputs,), in the order of ``simulator_inputs``. The
    detector noise is generated from the first noise input and the two
    registration noises from the second, so the two sources stay independent.
    """
    detector_input, registration_input = row[-len(NOISE_SOURCES) :]
    detector = simulator.draw_noise(_noise_generator(detector_input))
    registration = simulator.draw_noise(_noise_generator(registration_input))
    noise = LocalizationNoise(
        detector.detector, registration.position, registration.rotation
    )
    return sample_from_scalars(row[: -len(NOISE_SOURCES)], noise)


@dataclass(frozen=True)
class StudySettings:
    """What the error budget study runs.

    Attributes
    ----------
    sobol
        How the Sobol indices are estimated.
    comparison_sample_count
        Number of samples behind the root-sum-square comparison.
    run
        How the deliveries are spread over processes.
    """

    sobol: SobolSettings
    comparison_sample_count: int
    run: RunSettings


@dataclass(frozen=True, eq=False)
class SourceSensitivity:
    """Sobol indices of the end-to-end test, one value per error source.

    Attributes
    ----------
    sources
        The error sources, in the order of the indices.
    evaluation_count
        Number of simulated deliveries behind the indices.
    confidence_level
        Level of the confidence intervals of the indices.
    offset
        Indices of the total end-to-end offset in mm.
    penumbra
        Indices of the blur of the films in mm.
    """

    sources: tuple[ErrorSource, ...]
    evaluation_count: int
    confidence_level: float
    offset: SobolIndices
    penumbra: SobolIndices


def source_sensitivity(
    simulator: Simulator,
    budget: ErrorBudget,
    settings: StudySettings,
    rng: np.random.Generator,
) -> SourceSensitivity:
    """Return the Sobol indices of each error source at ``budget`` (mm, rad, px).

    The design, then the resamples of the offset and of the blur, are drawn
    from ``rng`` in this order.
    """
    sobol = settings.sobol
    inputs = simulator_inputs(simulator)
    design = sobol_design(inputs, sobol, rng)
    samples = [design_sample(simulator, row) for row in design]
    run = nominal_run(simulator, samples, budget, settings.run)
    return SourceSensitivity(
        sources=tuple(ErrorSource(name) for name in inputs.group_names),
        evaluation_count=len(run),
        confidence_level=sobol.confidence_level,
        offset=sobol_indices(inputs, run.total_mm, sobol, rng),
        penumbra=sobol_indices(inputs, run.penumbra_mm, sobol, rng),
    )


@dataclass(frozen=True, eq=False)
class BudgetStudy:
    """The error budget: who causes the end-to-end error, in two readings.

    Attributes
    ----------
    sensitivity
        Sobol indices of each error source, for the offset and for the blur.
    comparison
        Each source alone against all together, as root-mean-square offsets.
    """

    sensitivity: SourceSensitivity
    comparison: RssComparison


def budget_study(
    simulator: Simulator,
    budget: ErrorBudget,
    settings: StudySettings,
    rng: np.random.Generator,
) -> BudgetStudy:
    """Return the sensitivity and the root-sum-square comparison at ``budget``.

    The standard deviations of ``budget`` are in mm, rad and px. The Sobol
    design and its resamples are drawn from ``rng``; the samples of the
    comparison are spawned from it as ``draw_error_samples`` states.
    """
    sensitivity = source_sensitivity(simulator, budget, settings, rng)
    samples = draw_error_samples(rng, simulator, settings.comparison_sample_count)
    comparison = rss_comparison(simulator, samples, budget, settings.run)
    return BudgetStudy(sensitivity, comparison)
