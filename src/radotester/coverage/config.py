"""Settings of the coverage analysis: the schema of ``configs/coverage.yaml``.

Nothing in the file is a property of the machine: it says how many trials
are run, how finely each fault is swept and what counts as detected.
"""

from pathlib import Path
from typing import Annotated, Self

from pydantic import Field, NonNegativeInt, PositiveInt, model_validator

from radotester.configio import ConfigModel, load_config
from radotester.coverage.detection import TrialCounts
from radotester.montecarlo.parallel import RunSettings


class CoverageRunConfig(ConfigModel):
    """The Monte Carlo run behind the coverage matrix.

    Every fault is tried at every magnitude of its grid: ``magnitude_steps``
    evenly spaced steps from zero, which is always part of the grid, up to
    the largest magnitude of interest of the fault. The first
    ``paired_trial_count`` trials run all five tests on the same machine and
    noise; the trials after them, up to ``film_free_trial_count`` in all, run
    only the tests that need no film. A test detects a fault at a magnitude
    when it fails in at least the fraction ``detection_level`` of its trials,
    and that result counts as undecided when the interval of confidence
    ``confidence_level`` of the fraction contains the detection level.
    ``root_seed`` seeds every random draw. ``worker_count`` processes each
    take ``chunk_size`` trials at a time; neither changes a result.
    """

    paired_trial_count: PositiveInt
    film_free_trial_count: PositiveInt
    magnitude_steps: PositiveInt
    detection_level: Annotated[float, Field(gt=0.0, le=1.0)]
    confidence_level: Annotated[float, Field(gt=0.0, lt=1.0)]
    root_seed: NonNegativeInt
    worker_count: PositiveInt
    chunk_size: PositiveInt

    @model_validator(mode="after")
    def _paired_trials_are_part_of_the_film_free_ones(self) -> Self:
        """Check that the film-free tests have no fewer trials than the others."""
        if self.film_free_trial_count < self.paired_trial_count:
            raise ValueError(
                "film_free_trial_count counts the paired trials too and must "
                f"not be below paired_trial_count, got {self.film_free_trial_count} "
                f"and {self.paired_trial_count}"
            )
        return self

    def trial_counts(self) -> TrialCounts:
        """Return the number of paired trials and of trials of the film-free tests."""
        return TrialCounts(self.paired_trial_count, self.film_free_trial_count)

    def run_settings(self) -> RunSettings:
        """Return how the trials are spread over processes."""
        return RunSettings(self.worker_count, self.chunk_size)


class CoverageConfig(ConfigModel):
    """Schema of ``configs/coverage.yaml``."""

    run: CoverageRunConfig


def load_coverage_config(path: Path) -> CoverageConfig:
    """Read and validate the coverage analysis file at ``path``."""
    return load_config(path, CoverageConfig)
