"""Tolerances and intervals of the QA tests: the schema of ``qa_tolerances.yaml``.

Lengths in mm and intervals in days. The file holds the dose criterion of the
gamma index in per cent; the criteria built from it hold a fraction.
"""

from pathlib import Path
from typing import Annotated, Self

from pydantic import (
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

from radotester.configio import ConfigModel, load_config
from radotester.qa.gamma import PERCENT, GammaCriteria

Fraction = Annotated[float, Field(ge=0.0, lt=1.0)]
PassPercent = Annotated[float, Field(gt=0.0, lt=PERCENT)]


class BallTargetConfig(ConfigModel):
    """Daily targeting check on a ball target: limit from baseline, mm."""

    interval_days: PositiveFloat
    tolerance_mm: PositiveFloat
    candidate_count: PositiveInt


class EndToEndConfig(ConfigModel):
    """Static end-to-end test: limit of the total offset, mm."""

    interval_days: PositiveFloat
    tolerance_mm: PositiveFloat


class LaserCoincidenceConfig(ConfigModel):
    """Laser-to-radiation coincidence: both levels in mm and the node used."""

    interval_days: PositiveFloat
    preferred_mm: PositiveFloat
    acceptable_mm: PositiveFloat
    node: NonNegativeInt

    @model_validator(mode="after")
    def _preferred_is_tighter(self) -> Self:
        if self.preferred_mm > self.acceptable_mm:
            raise ValueError("preferred_mm must not exceed acceptable_mm")
        return self


class PathVerificationConfig(ConfigModel):
    """Path verification: limit of each node and both levels of the RMS, mm."""

    interval_days: PositiveFloat
    node_mm: PositiveFloat
    preferred_rms_mm: PositiveFloat
    acceptable_rms_mm: PositiveFloat

    @model_validator(mode="after")
    def _preferred_is_tighter(self) -> Self:
        if self.preferred_rms_mm > self.acceptable_rms_mm:
            raise ValueError("preferred_rms_mm must not exceed acceptable_rms_mm")
        return self


class GammaConfig(ConfigModel):
    """Gamma index settings as written in YAML: dose criterion in per cent."""

    dose_percent: PositiveFloat
    distance_mm: PositiveFloat
    low_dose_threshold: Fraction
    search_step_mm: PositiveFloat

    @model_validator(mode="after")
    def _step_within_distance(self) -> Self:
        if self.search_step_mm > self.distance_mm:
            raise ValueError("search_step_mm must not exceed distance_mm")
        return self

    def criteria(self) -> GammaCriteria:
        """Return the criteria with the dose criterion as a fraction; mm kept."""
        return GammaCriteria(
            dose_fraction=self.dose_percent / PERCENT,
            distance_mm=self.distance_mm,
            low_dose_threshold=self.low_dose_threshold,
            search_step_mm=self.search_step_mm,
        )


class DeliveryQAConfig(ConfigModel):
    """Delivery QA: gamma settings and the passing rate to exceed, in per cent."""

    interval_days: PositiveFloat
    gamma: GammaConfig
    pass_percent: PassPercent


class QAConfig(ConfigModel):
    """Schema of ``configs/qa_tolerances.yaml``: the five tests in suite order."""

    ball_target: BallTargetConfig
    end_to_end: EndToEndConfig
    laser_coincidence: LaserCoincidenceConfig
    path_verification: PathVerificationConfig
    delivery_qa: DeliveryQAConfig


def load_qa_config(path: Path) -> QAConfig:
    """Read and validate the QA tolerance file at ``path``."""
    return load_config(path, QAConfig)
