"""The explorer: settings and encodings of the data behind the static page.

The page of ``docs/explorer/`` shows numbers that the script
``scripts/export_explorer.py`` computes from the configuration files and
writes as JSON. This module holds what that script needs and no other module
provides: the schema of ``configs/explorer.yaml``, and the compact forms in
which numbers and arrays are written, so that two runs give the same bytes.
Lengths in mm; a probability is a fraction of one.
"""

import base64
import json
from pathlib import Path
from typing import Annotated, Literal, Self

import numpy as np
from pydantic import (
    Field,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)

from radotester.configio import ConfigModel, load_config
from radotester.diagnose.evaluate import Proportion
from radotester.dose.model import FilmPlane
from radotester.qa.result import QATest
from radotester.transforms import FloatArray

# Largest value of one byte: a film is written with one byte per pixel.
MAX_BYTE = 255

# The scenario of the machine without a fault, and what joins the key of a
# fault to the step of its magnitude in the name of every other scenario.
NO_FAULT_SCENARIO = "no_fault"
STEP_SEPARATOR = "-"

# How the answer of the classifier compares with the injected fault: the
# values of ``Verdict`` in ``app/dashboard_diagnosis.py``.
VerdictName = Literal["right", "same_group", "wrong", "no_answer"]

Text = Annotated[str, Field(min_length=1)]
Passages = Annotated[tuple[Text, ...], Field(min_length=1)]

# A value of a JSON document, before and after rounding.
JsonValue = dict[str, "JsonValue"] | list["JsonValue"] | str | float | int | bool | None


class FilmExportConfig(ConfigModel):
    """How a film is written: the part shown and the dose of one count.

    The pixels whose centres lie within ``view_half_width_mm`` of the target
    centre along both film axes are written, one byte each, and
    ``levels_per_unit`` counts stand for the largest planned dose in the
    target.
    """

    view_half_width_mm: PositiveFloat
    levels_per_unit: Annotated[int, Field(ge=1, le=MAX_BYTE)]


class SurveyExportConfig(ConfigModel):
    """How the misses of a node survey are written: as whole steps of this size, mm."""

    miss_step_mm: PositiveFloat


class ReportConfig(ConfigModel):
    """One cited report: the name it goes by in the sources, and its citation."""

    name: Text
    citation: Text


class StoryExpectation(ConfigModel):
    """What a story says about its scenario, checked when the data are exported.

    ``failed_tests`` are the QA tests that fail on the machine of the
    scenario, in the order of ``QATest``, and ``verdict`` how the answer of
    the classifier compares with the injected fault.
    """

    failed_tests: tuple[QATest, ...]
    verdict: VerdictName


class StoryConfig(ConfigModel):
    """One scenario picked out for the page, with the reason in plain words.

    ``fault`` is the key of the injected fault, or ``None`` for the machine
    without a fault, and ``step`` the place of its magnitude on the grid of
    the fault, counted from one; the machine without a fault has step zero.
    ``expect`` is what the story claims about the scenario, if anything.
    """

    fault: str | None
    step: NonNegativeInt
    title: Text
    why: Text
    expect: StoryExpectation | None = None

    @model_validator(mode="after")
    def _step_goes_with_fault(self) -> Self:
        if (self.fault is None) != (self.step == 0):
            raise ValueError(
                "a story without a fault has step zero, and a story with a "
                f"fault a step of at least one, got {self.fault} and {self.step}"
            )
        return self

    @property
    def scenario(self) -> str:
        """Name of the scenario of this story, as ``scenario_id`` returns it."""
        return scenario_id(self.fault, self.step)


class StatementConfig(ConfigModel):
    """One statement of the model card on what the classifier cannot tell apart.

    ``passages`` are quoted word for word from ``docs/model_card.md`` and
    ``classes`` are the keys of the classes that the statement is about, none
    for a statement about the classifier as a whole.
    """

    title: Text
    classes: tuple[str, ...] = ()
    passages: Passages


class ExplorerConfig(ConfigModel):
    """Schema of ``configs/explorer.yaml``.

    ``scenario_seed`` seeds the one machine of the scenarios and
    ``figure_seed`` the studies that the project's figures show too.
    ``float_decimals`` is the number of decimal places every real number is
    written with, and ``top_class_count`` the number of classes kept of each
    answer of the classifier. ``test_sources`` holds, for every QA test, the
    passages of ``configs/qa_tolerances.yaml`` that give the source of its
    tolerance and interval, and ``interval_note`` the passage on the day
    counts.
    """

    scenario_seed: NonNegativeInt
    figure_seed: NonNegativeInt
    float_decimals: PositiveInt
    top_class_count: PositiveInt
    films: FilmExportConfig
    survey: SurveyExportConfig
    reports: Annotated[tuple[ReportConfig, ...], Field(min_length=1)]
    interval_note: Text
    test_sources: dict[QATest, Passages]
    stories: tuple[StoryConfig, ...]
    classifier_statements: tuple[StatementConfig, ...]

    @model_validator(mode="after")
    def _every_test_has_a_source(self) -> Self:
        missing = [test.value for test in QATest if test not in self.test_sources]
        if missing:
            raise ValueError(f"test_sources holds no entry for {missing}")
        return self

    @model_validator(mode="after")
    def _stories_differ(self) -> Self:
        scenarios = [story.scenario for story in self.stories]
        if len(set(scenarios)) != len(scenarios):
            raise ValueError(f"two stories name the same scenario: {scenarios}")
        return self


def load_explorer_config(path: Path) -> ExplorerConfig:
    """Read and validate the explorer file at ``path``."""
    return load_config(path, ExplorerConfig)


def scenario_id(fault_key: str | None, step: int) -> str:
    """Return the name of the scenario of one fault at one step of its grid.

    The machine without a fault, ``fault_key`` of ``None``, has one name
    whatever the step; every other scenario is named by the key of its fault
    and the two-digit step of its magnitude, counted from one.
    """
    if fault_key is None:
        return NO_FAULT_SCENARIO
    return f"{fault_key}{STEP_SEPARATOR}{step:02d}"


def rounded(value: object, decimals: int | None) -> JsonValue:
    """Return ``value`` as a JSON value with every real number rounded.

    Mappings, lists and tuples are walked; numpy numbers become Python
    numbers; a real number is rounded to ``decimals`` decimal places, or left
    as it is when ``decimals`` is ``None``, and a negative zero is written as
    zero.

    Raises
    ------
    ValueError
        If a number is NaN or infinite, a key is not a string, or a value is
        of a type that JSON does not hold.
    """
    if value is None or isinstance(value, str):
        return value
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, int | np.integer):
        return int(value)
    if isinstance(value, float | np.floating):
        number = float(value)
        if not np.isfinite(number):
            raise ValueError(f"a number that is not finite cannot be written: {number}")
        return (number if decimals is None else round(number, decimals)) + 0.0
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise ValueError("every key of a mapping must be a string")
        return {key: rounded(item, decimals) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [rounded(item, decimals) for item in value]
    raise ValueError(f"a value of type {type(value).__name__} cannot be written")


def canonical_json(document: object, decimals: int | None) -> str:
    """Return ``document`` as one line of JSON that depends on its content alone.

    The keys are sorted, nothing is padded and every real number is rounded
    as ``rounded`` states, so equal documents give equal text; the text ends
    with a line break.

    Raises
    ------
    ValueError
        As ``rounded``.
    """
    text = json.dumps(
        rounded(document, decimals),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        ensure_ascii=False,
    )
    return text + "\n"


def film_window(film: FilmPlane, view_half_width_mm: float) -> slice:
    """Return the rows, and the columns, of ``film`` that lie within a square view.

    The view holds the pixels whose centres are at most
    ``view_half_width_mm`` from the target centre along a film axis.

    Raises
    ------
    ValueError
        If the view is wider than the film or holds no whole number of pixels.
    """
    centres_mm = film.pixel_centres_mm
    inside = np.flatnonzero(np.abs(centres_mm) <= view_half_width_mm)
    reached_mm = float(centres_mm[inside[-1]])
    if view_half_width_mm > film.half_width_mm or reached_mm != view_half_width_mm:
        raise ValueError(
            f"a view of half width {view_half_width_mm} mm does not fit film "
            f"{film.name}: half width {film.half_width_mm} mm, pixels of "
            f"{film.pixel_mm} mm"
        )
    return slice(int(inside[0]), int(inside[-1]) + 1)


def encode_film(fraction: FloatArray, levels_per_unit: int) -> str:
    """Return a film dose as base64 text of one byte per pixel, row after row.

    ``fraction``, shape (rows, cols), is the dose as a fraction of a
    reference dose; a pixel is written as that fraction times
    ``levels_per_unit``, rounded to the nearest whole number.

    Raises
    ------
    ValueError
        If a pixel is negative or does not fit one byte.
    """
    counts = np.rint(np.asarray(fraction, dtype=np.float64) * levels_per_unit)
    if np.min(counts) < 0 or np.max(counts) > MAX_BYTE:
        raise ValueError(
            f"a film dose between {np.min(fraction):.3f} and {np.max(fraction):.3f} "
            f"of its reference does not fit one byte at {levels_per_unit} counts "
            "per unit"
        )
    return base64.b64encode(counts.astype(np.uint8).tobytes()).decode("ascii")


def encode_misses(miss_mm: FloatArray, step_mm: float) -> list[int]:
    """Return the misses of a survey as whole steps, node after node.

    ``miss_mm`` has shape (n, 2) in mm; the result holds the x and then the
    y component of each node in units of ``step_mm``, rounded to the nearest
    whole number: 2 n values.
    """
    steps = np.rint(np.asarray(miss_mm, dtype=np.float64) / step_mm)
    whole: list[int] = steps.astype(np.int64).reshape(-1).tolist()
    return whole


def proportion_entry(value: Proportion) -> dict[str, float | int | None]:
    """Return a proportion as plain data: its counts, its value and its interval.

    The value and the ends of the interval are ``None`` when there was no
    trial.
    """
    if not value.total:
        return {"successes": 0, "total": 0, "value": None, "low": None, "high": None}
    return {
        "successes": value.successes,
        "total": value.total,
        "value": value.value,
        "low": value.low,
        "high": value.high,
    }
