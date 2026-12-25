"""Settings of the coverage analysis: the schema of ``configs/coverage.yaml``.

Nothing in the file is a property of the machine: it says how many trials
are run, how finely each fault is swept and what counts as detected.
"""

from pathlib import Path
from typing import Annotated

from pydantic import Field, NonNegativeInt, PositiveInt

from radotester.configio import ConfigModel, load_config
from radotester.montecarlo.parallel import RunSettings


class CoverageRunConfig(ConfigModel):
    """The Monte Carlo run behind the coverage matrix.

    ``trial_count`` trials are run for every fault at every magnitude of its
    grid: ``magnitude_steps`` evenly spaced steps from zero, which is always
    part of the grid, up to the largest magnitude of interest of the fault.
    A test detects a fault at a magnitude when it fails in at least the
    fraction ``detection_level`` of the trials. ``root_seed`` seeds every
    random draw. ``worker_count`` processes each take ``chunk_size`` trials
    at a time; neither changes a result.
    """

    trial_count: PositiveInt
    magnitude_steps: PositiveInt
    detection_level: Annotated[float, Field(gt=0.0, le=1.0)]
    root_seed: NonNegativeInt
    worker_count: PositiveInt
    chunk_size: PositiveInt

    def run_settings(self) -> RunSettings:
        """Return how the trials are spread over processes."""
        return RunSettings(self.worker_count, self.chunk_size)


class CoverageConfig(ConfigModel):
    """Schema of ``configs/coverage.yaml``."""

    run: CoverageRunConfig


def load_coverage_config(path: Path) -> CoverageConfig:
    """Read and validate the coverage analysis file at ``path``."""
    return load_config(path, CoverageConfig)
