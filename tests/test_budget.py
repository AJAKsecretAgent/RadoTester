"""The nominal error budget: its file, one draw of every source, and the state built.

Lengths in mm, angles in rad, detector coordinates in px; the file holds the
small angles in mrad. Every comparison states its absolute tolerance and
switches the relative one off.
"""

import dataclasses
import itertools
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from radotester.errors.imaging import ImagingError
from radotester.errors.kinematic import KinematicError
from radotester.montecarlo.budget import (
    BUDGET_SOURCES,
    SCALAR_SOURCES,
    ErrorBudget,
    ErrorBudgetConfig,
    ErrorSample,
    draw_error_sample,
    error_budget,
    load_error_budget_config,
    machine_state,
    restricted_budget,
    sample_from_scalars,
    scalar_count,
    scalar_shapes,
    scalar_sources,
    scaled_budget,
)
from radotester.simulation import Simulator
from radotester.viz.style import ErrorSource

# Round-off of one product or one division of numbers of order one.
ROUND_OFF = 1e-15

SEED = 4021

# The error source of each quantity of the two error models, decided by hand.
SOURCE_OF_QUANTITY = {
    "encoder_offset_rad": "encoder_offset",
    "link_length_delta_mm": "link_geometry",
    "link_twist_delta_rad": "link_geometry",
    "link_offset_delta_mm": "link_geometry",
    "tool_offset_mm": "tool_pose",
    "tool_tilt_rad": "tool_pose",
    "camera_rotation_rad": "camera_tilt",
    "camera_translation_mm": "camera_shift",
    "pixel_noise_px": "detector_noise",
    "registration_noise_mm": "registration_noise",
    "registration_noise_rad": "registration_noise",
}

# The sample array and the budget entry behind each quantity that is a draw
# times a standard deviation, decided by hand.
DRAW_AND_SIGMA = {
    "encoder_offset_rad": ("encoder_offset", "encoder_offset_rad"),
    "link_length_delta_mm": ("link_length", "link_length_mm"),
    "link_twist_delta_rad": ("link_twist", "link_twist_rad"),
    "link_offset_delta_mm": ("link_offset", "link_offset_mm"),
    "tool_offset_mm": ("tool_offset", "tool_offset_mm"),
    "tool_tilt_rad": ("tool_tilt", "tool_tilt_rad"),
    "camera_rotation_rad": ("camera_tilt", "camera_tilt_rad"),
    "camera_translation_mm": ("camera_shift", "camera_shift_mm"),
}

# The shape of each array of scalar draws for two cameras, written by hand.
EXPECTED_SHAPES = {
    "encoder_offset": (6,),
    "link_length": (6,),
    "link_twist": (6,),
    "link_offset": (6,),
    "tool_offset": (3,),
    "tool_tilt": (2,),
    "camera_tilt": (2, 3),
    "camera_shift": (2, 3),
}
EXPECTED_SCALAR_COUNT = 41

# A budget whose eleven standard deviations all differ, so that a mix-up of
# two of them shows.
HAND_BUDGET = ErrorBudget(
    encoder_offset_rad=1e-4,
    link_length_mm=0.02,
    link_twist_rad=3e-5,
    link_offset_mm=0.04,
    tool_offset_mm=0.5,
    tool_tilt_rad=6e-4,
    camera_tilt_rad=7e-5,
    camera_shift_mm=0.08,
    pixel_noise_px=0.9,
    registration_noise_mm=0.11,
    registration_noise_rad=1.2e-3,
)

ALL_SOURCES = tuple(ErrorSource)
SOURCE_SUBSETS = [
    (),
    *((source,) for source in ErrorSource),
    (ErrorSource.TOOL_POSE, ErrorSource.CAMERA_SHIFT, ErrorSource.DETECTOR_NOISE),
    ALL_SOURCES,
]


@pytest.fixture(scope="module")
def errors_yaml(config_dir: Path) -> dict[str, Any]:
    with (config_dir / "errors.yaml").open(encoding="utf-8") as stream:
        loaded: dict[str, Any] = yaml.safe_load(stream)
    return loaded


@pytest.fixture(scope="module")
def sample(simulator: Simulator) -> ErrorSample:
    return draw_error_sample(np.random.default_rng(SEED), simulator)


def quantities(state_part: KinematicError | ImagingError) -> dict[str, Any]:
    """Return every quantity of one error model by name."""
    return {
        field.name: getattr(state_part, field.name)
        for field in dataclasses.fields(state_part)
    }


def with_entry(
    document: dict[str, Any], source: str, field: str, value: Any
) -> dict[str, Any]:
    """Return a deep copy of ``document`` with one entry of one source replaced."""
    copy: dict[str, Any] = yaml.safe_load(yaml.safe_dump(document))
    copy[source][field] = value
    return copy


# --- the file --------------------------------------------------------------


def test_shipped_budget_has_one_entry_per_error_source(
    errors_yaml: dict[str, Any],
) -> None:
    assert set(errors_yaml) == {source.value for source in ErrorSource}
    assert set(ErrorBudgetConfig.model_fields) == set(errors_yaml)


def test_shipped_budget_loads_with_every_standard_deviation_positive(
    config_dir: Path,
) -> None:
    budget = error_budget(load_error_budget_config(config_dir / "errors.yaml"))

    values = [getattr(budget, field.name) for field in dataclasses.fields(budget)]
    assert len(values) == 11
    assert all(value > 0.0 for value in values)


def test_budget_keeps_mm_and_px_and_turns_mrad_into_rad() -> None:
    config = ErrorBudgetConfig.model_validate(
        {
            "encoder_offset": {"joint_mrad": 0.25},
            "link_geometry": {"length_mm": 0.5, "offset_mm": 0.75, "twist_mrad": 1.5},
            "tool_pose": {"offset_mm": 2.0, "tilt_mrad": 3.0},
            "camera_tilt": {"tilt_mrad": 4.0},
            "camera_shift": {"shift_mm": 5.0},
            "detector_noise": {"noise_px": 6.0},
            "registration_noise": {"position_mm": 7.0, "rotation_mrad": 8.0},
        }
    )

    budget = error_budget(config)

    expected = {
        "encoder_offset_rad": 0.00025,
        "link_length_mm": 0.5,
        "link_twist_rad": 0.0015,
        "link_offset_mm": 0.75,
        "tool_offset_mm": 2.0,
        "tool_tilt_rad": 0.003,
        "camera_tilt_rad": 0.004,
        "camera_shift_mm": 5.0,
        "pixel_noise_px": 6.0,
        "registration_noise_mm": 7.0,
        "registration_noise_rad": 0.008,
    }
    assert {field.name for field in dataclasses.fields(budget)} == set(expected)
    for name, value in expected.items():
        assert getattr(budget, name) == pytest.approx(value, rel=0.0, abs=ROUND_OFF)


@pytest.mark.parametrize(
    ("source", "field"),
    [
        ("encoder_offset", "joint_mrad"),
        ("link_geometry", "length_mm"),
        ("link_geometry", "offset_mm"),
        ("link_geometry", "twist_mrad"),
        ("tool_pose", "offset_mm"),
        ("tool_pose", "tilt_mrad"),
        ("camera_tilt", "tilt_mrad"),
        ("camera_shift", "shift_mm"),
        ("detector_noise", "noise_px"),
        ("registration_noise", "position_mm"),
        ("registration_noise", "rotation_mrad"),
    ],
)
@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf"), "large", None])
def test_bad_standard_deviation_is_rejected(
    errors_yaml: dict[str, Any], source: str, field: str, value: Any
) -> None:
    with pytest.raises(ValidationError, match=field):
        ErrorBudgetConfig.model_validate(with_entry(errors_yaml, source, field, value))


def test_standard_deviation_of_zero_is_accepted(errors_yaml: dict[str, Any]) -> None:
    document = with_entry(errors_yaml, "detector_noise", "noise_px", 0.0)

    assert error_budget(ErrorBudgetConfig.model_validate(document)).pixel_noise_px == 0


@pytest.mark.parametrize("source", [source.value for source in ErrorSource])
def test_missing_error_source_is_rejected(
    errors_yaml: dict[str, Any], source: str
) -> None:
    document = {key: value for key, value in errors_yaml.items() if key != source}

    with pytest.raises(ValidationError, match=source):
        ErrorBudgetConfig.model_validate(document)


def test_unknown_entries_are_rejected(errors_yaml: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="registration_bias"):
        ErrorBudgetConfig.model_validate(
            errors_yaml | {"registration_bias": {"bias_mm": 1.0}}
        )
    with pytest.raises(ValidationError, match="joint_deg"):
        ErrorBudgetConfig.model_validate(
            with_entry(errors_yaml, "encoder_offset", "joint_deg", 0.1)
        )


def test_loading_reports_an_invalid_budget_file(
    errors_yaml: dict[str, Any], tmp_path: Path
) -> None:
    path = tmp_path / "errors.yaml"
    document = with_entry(errors_yaml, "camera_shift", "shift_mm", -1.0)
    path.write_text(yaml.safe_dump(document), encoding="utf-8")

    with pytest.raises(ValidationError, match="shift_mm"):
        load_error_budget_config(path)


# --- the budget ------------------------------------------------------------


def test_every_standard_deviation_belongs_to_the_source_of_its_quantity() -> None:
    names = {field.name for field in dataclasses.fields(ErrorBudget)}

    assert set(BUDGET_SOURCES) == names
    assert set(BUDGET_SOURCES.values()) == set(ErrorSource)
    assert BUDGET_SOURCES["link_twist_rad"] is ErrorSource.LINK_GEOMETRY
    assert BUDGET_SOURCES["tool_tilt_rad"] is ErrorSource.TOOL_POSE
    assert BUDGET_SOURCES["registration_noise_rad"] is ErrorSource.REGISTRATION_NOISE


@pytest.mark.parametrize("value", [-1e-9, float("nan"), float("inf")])
def test_budget_rejects_a_standard_deviation_that_is_not_one(value: float) -> None:
    with pytest.raises(ValueError, match="camera_shift_mm"):
        replace(HAND_BUDGET, camera_shift_mm=value)


def test_scaled_budget_multiplies_every_standard_deviation() -> None:
    scaled = scaled_budget(HAND_BUDGET, 0.2)

    for field in dataclasses.fields(ErrorBudget):
        assert getattr(scaled, field.name) == pytest.approx(
            0.2 * getattr(HAND_BUDGET, field.name), rel=0.0, abs=ROUND_OFF
        )


def test_restricted_budget_keeps_the_listed_sources_and_zeroes_the_rest() -> None:
    kept = restricted_budget(HAND_BUDGET, [ErrorSource.LINK_GEOMETRY])

    values = {
        field.name: getattr(kept, field.name) for field in dataclasses.fields(kept)
    }
    assert {name for name, value in values.items() if value != 0.0} == {
        "link_length_mm",
        "link_twist_rad",
        "link_offset_mm",
    }
    assert kept.link_twist_rad == HAND_BUDGET.link_twist_rad


# --- the sample ------------------------------------------------------------


def test_scalar_draws_have_their_documented_shapes(sample: ErrorSample) -> None:
    assert scalar_shapes(2) == EXPECTED_SHAPES
    assert list(scalar_shapes(2)) == list(SCALAR_SOURCES)
    for name, shape in EXPECTED_SHAPES.items():
        assert getattr(sample, name).shape == shape


def test_noise_of_a_sample_is_that_of_one_delivery(
    sample: ErrorSample, simulator: Simulator
) -> None:
    nodes = len(simulator.room.nodes)
    fiducials = len(simulator.room.imaging.fiducials_mm)

    assert sample.noise.detector.shape == (nodes, 2, fiducials, 2)
    assert sample.noise.position.shape == (nodes, 3)
    assert sample.noise.rotation.shape == (nodes, 3)


def test_sample_arrays_are_read_only(sample: ErrorSample) -> None:
    for name in EXPECTED_SHAPES:
        with pytest.raises(ValueError, match="read-only"):
            getattr(sample, name)[...] = 0.0


def test_sample_rejects_an_array_of_the_wrong_shape(sample: ErrorSample) -> None:
    with pytest.raises(ValueError, match=r"tool_tilt: expected shape \(2,\)"):
        replace(sample, tool_tilt=np.zeros(3))
    with pytest.raises(ValueError, match="camera_shift"):
        replace(sample, camera_shift=np.zeros((3, 3)))


def test_draws_of_a_sample_depend_on_the_seed_alone(simulator: Simulator) -> None:
    first = draw_error_sample(np.random.default_rng(SEED), simulator)
    again = draw_error_sample(np.random.default_rng(SEED), simulator)
    other = draw_error_sample(np.random.default_rng(SEED + 1), simulator)

    for name in EXPECTED_SHAPES:
        assert np.array_equal(getattr(first, name), getattr(again, name))
        assert not np.array_equal(getattr(first, name), getattr(other, name))
    assert np.array_equal(first.noise.detector, again.noise.detector)
    assert not np.array_equal(first.noise.position, other.noise.position)


def test_every_draw_is_standard_normal(simulator: Simulator) -> None:
    # 600 samples give at least 1200 numbers per array. The variance of n
    # standard normal numbers has a standard error of sqrt(2 / n), 0.041 for
    # the smallest array, and their mean one of sqrt(1 / n), 0.029: the
    # tolerances are four of each.
    rng = np.random.default_rng(SEED)
    samples = [draw_error_sample(rng, simulator) for _ in range(600)]

    for name in EXPECTED_SHAPES:
        draws = np.concatenate([getattr(drawn, name).ravel() for drawn in samples])
        assert draws.size >= 1200
        assert np.mean(draws) == pytest.approx(0.0, rel=0.0, abs=0.12)
        assert np.var(draws) == pytest.approx(1.0, rel=0.0, abs=0.17)
    # Different arrays of one sample are different draws, not copies.
    lengths = np.array([drawn.link_length for drawn in samples])
    twists = np.array([drawn.link_twist for drawn in samples])
    assert abs(np.corrcoef(lengths.ravel(), twists.ravel())[0, 1]) < 0.1


def test_scalars_fill_the_arrays_in_the_documented_order(sample: ErrorSample) -> None:
    scalars = np.arange(EXPECTED_SCALAR_COUNT, dtype=np.float64)

    built = sample_from_scalars(scalars, sample.noise)

    assert scalar_count(2) == EXPECTED_SCALAR_COUNT
    assert np.array_equal(built.encoder_offset, [0, 1, 2, 3, 4, 5])
    assert np.array_equal(built.link_offset, [18, 19, 20, 21, 22, 23])
    assert np.array_equal(built.tool_offset, [24, 25, 26])
    assert np.array_equal(built.tool_tilt, [27, 28])
    assert np.array_equal(built.camera_tilt, [[29, 30, 31], [32, 33, 34]])
    assert np.array_equal(built.camera_shift, [[35, 36, 37], [38, 39, 40]])
    assert built.noise is sample.noise


def test_source_of_each_scalar_follows_the_same_order() -> None:
    sources = scalar_sources(2)

    assert len(sources) == EXPECTED_SCALAR_COUNT
    assert [
        (source.value, len(list(run))) for source, run in itertools.groupby(sources)
    ] == [
        ("encoder_offset", 6),
        ("link_geometry", 18),
        ("tool_pose", 5),
        ("camera_tilt", 6),
        ("camera_shift", 6),
    ]


@pytest.mark.parametrize(
    "count", [EXPECTED_SCALAR_COUNT - 1, EXPECTED_SCALAR_COUNT + 1]
)
def test_wrong_number_of_scalars_is_rejected(sample: ErrorSample, count: int) -> None:
    with pytest.raises(ValueError, match=r"expected shape \(41,\)"):
        sample_from_scalars(np.zeros(count), sample.noise)


# --- the machine state -----------------------------------------------------


@pytest.mark.parametrize("sources", SOURCE_SUBSETS)
def test_state_activates_exactly_the_listed_sources(
    sample: ErrorSample, sources: tuple[ErrorSource, ...]
) -> None:
    state = machine_state(sample, HAND_BUDGET, sources)

    found = quantities(state.arm) | quantities(state.imaging)
    bias = found.pop("registration_bias_mm")
    assert set(found) == set(SOURCE_OF_QUANTITY)
    listed = {source.value for source in sources}
    for name, value in found.items():
        if SOURCE_OF_QUANTITY[name] in listed:
            assert np.all(np.asarray(value) != 0.0), name
        else:
            assert np.all(np.asarray(value) == 0.0), name
    assert np.all(bias == 0.0)


def test_state_was_calibrated_on_an_arm_free_of_error(sample: ErrorSample) -> None:
    state = machine_state(sample, HAND_BUDGET, ALL_SOURCES)

    assert state.arm_at_calibration is not None
    for value in quantities(state.arm_at_calibration).values():
        assert np.all(value == 0.0)


def test_every_quantity_is_its_draw_times_its_standard_deviation(
    sample: ErrorSample,
) -> None:
    state = machine_state(sample, HAND_BUDGET, ALL_SOURCES)

    found = quantities(state.arm) | quantities(state.imaging)
    for name, (draw, sigma) in DRAW_AND_SIGMA.items():
        np.testing.assert_allclose(
            found[name],
            getattr(sample, draw) * getattr(HAND_BUDGET, sigma),
            rtol=0.0,
            atol=ROUND_OFF,
        )
    assert state.imaging.pixel_noise_px == 0.9
    assert state.imaging.registration_noise_mm == 0.11
    assert state.imaging.registration_noise_rad == 1.2e-3


def test_state_scales_with_the_budget(sample: ErrorSample) -> None:
    full = machine_state(sample, HAND_BUDGET, ALL_SOURCES)
    fifth = machine_state(sample, scaled_budget(HAND_BUDGET, 0.2), ALL_SOURCES)

    whole = quantities(full.arm) | quantities(full.imaging)
    part = quantities(fifth.arm) | quantities(fifth.imaging)
    for name in SOURCE_OF_QUANTITY:
        np.testing.assert_allclose(
            part[name], 0.2 * np.asarray(whole[name]), rtol=0.0, atol=ROUND_OFF
        )
        assert np.any(np.asarray(whole[name]) != 0.0)
