"""YAML configuration loading and validation.

Files hold mm and degrees, except where a field name states another unit.
"""

from pathlib import Path
from typing import TypeVar

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict

from radotester.transforms import FloatArray, make_transform, rotation_from_vector

Vector3 = tuple[float, float, float]


class ConfigModel(BaseModel):
    """Base for configuration schemas: immutable, finite, unknown keys rejected."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class PoseConfig(ConfigModel):
    """Pose of a child frame in its parent: translation in mm, axis-angle in deg."""

    translation_mm: Vector3
    rotation_vector_deg: Vector3

    def transform(self) -> FloatArray:
        """Return the pose as a 4x4 transform (mm, rad)."""
        rotation = rotation_from_vector(np.deg2rad(self.rotation_vector_deg))
        return make_transform(rotation, np.array(self.translation_mm))


ConfigT = TypeVar("ConfigT", bound=ConfigModel)


def load_config(path: Path, schema: type[ConfigT]) -> ConfigT:
    """Read the YAML file at ``path`` and validate it against ``schema``."""
    with path.open(encoding="utf-8") as stream:
        return schema.model_validate(yaml.safe_load(stream))
