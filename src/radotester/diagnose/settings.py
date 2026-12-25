"""Settings of the fault classifier: the schema of ``configs/diagnosis.yaml``.

Lengths in mm. Nothing in the file is a property of the machine: it holds the
sizes of the data sets, the candidates of the model and the levels of the
evaluation.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Self

import numpy as np
from pydantic import (
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

from radotester.configio import ConfigModel, load_config
from radotester.errors.faults import FaultsConfig, load_faults_config
from radotester.montecarlo.budget import (
    ErrorBudget,
    error_budget,
    load_error_budget_config,
)
from radotester.montecarlo.parallel import RunSettings

DIAGNOSIS_FILE = "diagnosis.yaml"
ERRORS_FILE = "errors.yaml"
FAULTS_FILE = "faults.yaml"

# Fewest edges that bound one bin.
MIN_EDGE_COUNT = 2

OpenFraction = Annotated[float, Field(gt=0.0, lt=1.0)]


class SurveyConfig(ConfigModel):
    """The measurement: its noise in mm and whether the stereo gaps are read."""

    measurement_noise_mm: NonNegativeFloat
    include_stereo: bool


class SetSizesConfig(ConfigModel):
    """Samples per class of the training, the validation and the test set."""

    train_per_class: PositiveInt
    validation_per_class: PositiveInt
    test_per_class: PositiveInt


class DataConfig(ConfigModel):
    """How the data sets are drawn and on how many processes.

    ``lower_fraction`` is the smallest magnitude of a fault as a fraction of
    its largest magnitude of interest. ``full`` holds the sizes behind the
    reported evaluation and ``interactive`` those of the model the dashboard
    trains; ``worker_count`` processes each take ``chunk_size`` samples at a
    time, and neither changes a result.
    """

    lower_fraction: OpenFraction
    full: SetSizesConfig
    interactive: SetSizesConfig
    worker_count: PositiveInt
    chunk_size: PositiveInt


class CandidateConfig(ConfigModel):
    """One candidate network: its hidden layers and its L2 penalty."""

    hidden_layer_sizes: Annotated[tuple[PositiveInt, ...], Field(min_length=1)]
    alpha: PositiveFloat


class ModelConfig(ConfigModel):
    """The candidates of the network, the one shipped and how each is fitted.

    ``selected`` is the index in ``candidates`` of the network that is
    shipped. ``max_iter`` bounds the epochs of a fit, which stops earlier once
    ``patience`` epochs in a row have not improved the score on
    ``early_stopping_fraction`` of the training set, held out by the fit
    itself. ``logistic_max_iter`` bounds the iterations of each of the two
    logistic regression baselines. ``random_state`` seeds every fit.
    """

    candidates: Annotated[tuple[CandidateConfig, ...], Field(min_length=1)]
    selected: NonNegativeInt
    max_iter: PositiveInt
    patience: PositiveInt
    early_stopping_fraction: OpenFraction
    logistic_max_iter: PositiveInt
    random_state: NonNegativeInt

    @model_validator(mode="after")
    def _selected_is_a_candidate(self) -> Self:
        if self.selected >= len(self.candidates):
            raise ValueError("selected must be the index of a candidate")
        return self


class EvaluationConfig(ConfigModel):
    """Levels and counts of the evaluation.

    ``confidence_level`` is that of every Wilson interval.
    ``group_confusion_level`` is the rate above which two classes that the
    network mistakes for each other are merged into one group.
    ``abstention_target_accuracy`` is the accuracy asked of the answers given
    on the validation set. ``fraction_bin_edges`` bound the bins of fault
    size, as fractions of the largest magnitude, in increasing order.
    ``node_counts`` are the numbers of nodes measured, in increasing order,
    to which the whole node set is added; ``random_draw_count`` random
    choices of nodes are tried for each. ``calibration_bin_count`` is the
    number of bins of the reliability curve and ``signature_draw_count`` the
    number of ways each fault is drawn for the comparison of signatures.
    """

    confidence_level: OpenFraction
    group_confusion_level: OpenFraction
    abstention_target_accuracy: OpenFraction
    fraction_bin_edges: Annotated[
        tuple[NonNegativeFloat, ...], Field(min_length=MIN_EDGE_COUNT)
    ]
    node_counts: Annotated[tuple[PositiveInt, ...], Field(min_length=1)]
    random_draw_count: PositiveInt
    calibration_bin_count: PositiveInt
    signature_draw_count: PositiveInt

    @model_validator(mode="after")
    def _lists_increase(self) -> Self:
        for name in ("fraction_bin_edges", "node_counts"):
            if np.any(np.diff(getattr(self, name)) <= 0):
                raise ValueError(f"{name} must be strictly increasing")
        return self


class DiagnosisConfig(ConfigModel):
    """Schema of ``configs/diagnosis.yaml``; ``seed`` is the root of all randomness."""

    seed: NonNegativeInt
    survey: SurveyConfig
    data: DataConfig
    model: ModelConfig
    evaluation: EvaluationConfig


def load_diagnosis_config(path: Path) -> DiagnosisConfig:
    """Read and validate the fault classifier file at ``path``."""
    return load_config(path, DiagnosisConfig)


@dataclass(frozen=True)
class DiagnosisSettings:
    """Everything the classifier needs besides the simulator.

    Attributes
    ----------
    config
        Sizes, candidates and levels of ``diagnosis.yaml``.
    budget
        Standard deviations of the nominal error budget (mm, rad, px): the
        background of every sample.
    faults
        Sweep ranges and model settings of the fault catalogue.
    """

    config: DiagnosisConfig
    budget: ErrorBudget
    faults: FaultsConfig

    @property
    def run(self) -> RunSettings:
        """How a batch of samples or of fits is spread over processes."""
        return RunSettings(self.config.data.worker_count, self.config.data.chunk_size)


def load_diagnosis_settings(config_dir: Path) -> DiagnosisSettings:
    """Read the classifier, error budget and fault files of ``config_dir``."""
    return DiagnosisSettings(
        load_diagnosis_config(config_dir / DIAGNOSIS_FILE),
        error_budget(load_error_budget_config(config_dir / ERRORS_FILE)),
        load_faults_config(config_dir / FAULTS_FILE),
    )
