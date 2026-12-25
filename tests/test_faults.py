"""The fault catalogue: what each fault changes, by how much, and which test sees it.

Inside the machine state lengths are in mm and angles in rad; a fault takes
its magnitude in its own unit (mrad, mm, K or a fraction). References are
hand calculations and the numbers of the YAML files read here without the
library; every comparison states its absolute tolerance.
"""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from radotester.errors.faults import (
    Fault,
    FaultsConfig,
    apply,
    fault_catalogue,
    load_faults_config,
)
from radotester.errors.imaging import ImagingError
from radotester.errors.kinematic import KinematicError
from radotester.errors.state import MachineState
from radotester.qa.checks import (
    QAProgram,
    SuiteNoise,
    ball_target_check,
    draw_suite_noise,
    path_verification_check,
    qa_program,
    run_suite,
)
from radotester.qa.result import QAResult, QATest
from radotester.qa.tolerances import load_qa_config
from radotester.room import Room
from radotester.simulation import Simulator
from radotester.viz.style import ErrorSource

SEED = 90210

Suite = Callable[[MachineState], tuple[QAResult, ...]]

# Round-off of adding and scaling numbers of the order of one.
ROUND_OFF = 1e-12

KEYS = [
    "encoder_offset_joint_1",
    "encoder_offset_joint_2",
    "encoder_offset_joint_3",
    "encoder_offset_joint_4",
    "encoder_offset_joint_5",
    "encoder_offset_joint_6",
    "thermal_expansion",
    "link_length",
    "tool_offset",
    "tool_tilt",
    "stale_calibration",
    "imager_shift_one",
    "imager_shift_both",
    "imager_tilt_one",
    "imager_tilt_both",
    "registration_noise",
    "registration_bias",
]

# Faults that leave nothing to chance: the generator is not used.
WITHOUT_DRAW = {"thermal_expansion", "registration_noise"}

ARM_FIELDS = (
    "encoder_offset_rad",
    "link_length_delta_mm",
    "link_twist_delta_rad",
    "link_offset_delta_mm",
    "tool_offset_mm",
    "tool_tilt_rad",
)
IMAGING_FIELDS = (
    "camera_translation_mm",
    "camera_rotation_rad",
    "pixel_noise_px",
    "registration_noise_mm",
    "registration_noise_rad",
    "registration_bias_mm",
)
LINK_FIELDS = ARM_FIELDS[:4]

# The fields each fault may change, and no other. The mechanical change of
# one link touches either a link length or a link offset, never both.
ENCODER = [{"arm.encoder_offset_rad"}]
CHANGED_FIELDS: dict[str, list[set[str]]] = {
    **dict.fromkeys(KEYS[:6], ENCODER),
    "thermal_expansion": [{"arm.link_length_delta_mm", "arm.link_offset_delta_mm"}],
    "link_length": [{"arm.link_length_delta_mm"}, {"arm.link_offset_delta_mm"}],
    "tool_offset": [{"arm.tool_offset_mm"}],
    "tool_tilt": [{"arm.tool_tilt_rad"}],
    "stale_calibration": [
        {f"{part}.{name}" for part in ("arm", "calibration") for name in LINK_FIELDS}
    ],
    "imager_shift_one": [{"imaging.camera_translation_mm"}],
    "imager_shift_both": [{"imaging.camera_translation_mm"}],
    "imager_tilt_one": [{"imaging.camera_rotation_rad"}],
    "imager_tilt_both": [{"imaging.camera_rotation_rad"}],
    "registration_noise": [{"imaging.registration_noise_mm"}],
    "registration_bias": [{"imaging.registration_bias_mm"}],
}

# The test designed to find each fault. The path verification reads the
# pointing of the arm at every node; the coincidence test compares the
# radiation axis with the laser; the end-to-end test is the one that includes
# the imaging chain. Random registration noise is a special case: see
# test_registration_noise_is_seen_by_the_two_beam_check_only.
ARM_TEST = QATest.PATH_VERIFICATION
DESIGNED_TEST: dict[str, QATest] = {
    **dict.fromkeys(KEYS[:6], ARM_TEST),
    "thermal_expansion": ARM_TEST,
    "link_length": ARM_TEST,
    "tool_offset": QATest.LASER_COINCIDENCE,
    "tool_tilt": QATest.LASER_COINCIDENCE,
    "stale_calibration": ARM_TEST,
    "imager_shift_one": QATest.END_TO_END,
    "imager_shift_both": QATest.END_TO_END,
    "imager_tilt_one": QATest.END_TO_END,
    "imager_tilt_both": QATest.END_TO_END,
    "registration_noise": QATest.BALL_TARGET,
    "registration_bias": QATest.END_TO_END,
}

# Generator seeds of the milestone check. A fault with a drawn direction is
# not seen from every direction (a camera moved along its own line of sight
# changes almost nothing), so the check states the seeds it holds for.
MILESTONE_SEEDS = (0, 1, 2)

# Random registration noise has no direction to draw: whether it is found
# depends on the noise of the run, so it has a milestone check of its own.
FOUND_IN_EVERY_RUN = [key for key in KEYS if key != "registration_noise"]


@pytest.fixture(scope="module")
def faults_config(config_dir: Path) -> FaultsConfig:
    return load_faults_config(config_dir / "faults.yaml")


@pytest.fixture(scope="module")
def catalogue(faults_config: FaultsConfig, room: Room) -> dict[str, Fault]:
    return {fault.key: fault for fault in fault_catalogue(faults_config, room.arm)}


@pytest.fixture(scope="module")
def nominal(room: Room) -> MachineState:
    return MachineState.nominal(len(room.imaging.cameras))


@pytest.fixture(scope="module")
def loaded() -> MachineState:
    """Return a state that already holds an error in every field."""
    rng = np.random.default_rng(SEED)

    def arm() -> KinematicError:
        return KinematicError(
            1e-3 * rng.standard_normal(6),
            0.4 * rng.standard_normal(6),
            1e-3 * rng.standard_normal(6),
            0.4 * rng.standard_normal(6),
            0.3 * rng.standard_normal(3),
            1e-3 * rng.standard_normal(2),
        )

    imaging = ImagingError(
        0.5 * rng.standard_normal((2, 3)),
        1e-3 * rng.standard_normal((2, 3)),
        0.2,
        0.6,
        1e-3,
        0.4 * rng.standard_normal(3),
    )
    return MachineState(arm(), arm(), imaging)


@pytest.fixture(scope="module")
def program(simulator: Simulator, config_dir: Path) -> QAProgram:
    return qa_program(simulator, load_qa_config(config_dir / "qa_tolerances.yaml"))


@pytest.fixture(scope="module")
def noise(program: QAProgram) -> SuiteNoise:
    return draw_suite_noise(program, np.random.default_rng(SEED))


@pytest.fixture(scope="module")
def suite(program: QAProgram, noise: SuiteNoise) -> Suite:
    """Return the suite as a function of the state: fixed draws, zero baseline."""

    def run(state: MachineState) -> tuple[QAResult, ...]:
        return run_suite(program, state, noise, np.zeros(3))

    return run


@pytest.fixture
def faults_yaml(config_dir: Path) -> dict[str, Any]:
    document: dict[str, Any] = yaml.safe_load(
        (config_dir / "faults.yaml").read_text(encoding="utf-8")
    )
    return document


def fields(state: MachineState) -> dict[str, Any]:
    """Return every field of ``state`` under the name ``part.field``."""
    assert state.arm_at_calibration is not None
    parts = {
        "arm": (state.arm, ARM_FIELDS),
        "calibration": (state.arm_at_calibration, ARM_FIELDS),
        "imaging": (state.imaging, IMAGING_FIELDS),
    }
    return {
        f"{part}.{name}": np.array(getattr(holder, name))
        for part, (holder, names) in parts.items()
        for name in names
    }


def difference(before: MachineState, after: MachineState) -> dict[str, Any]:
    old, new = fields(before), fields(after)
    return {name: new[name] - old[name] for name in old}


def changed(before: MachineState, after: MachineState) -> set[str]:
    return {name for name, delta in difference(before, after).items() if np.any(delta)}


def rng_for(seed: int = SEED) -> np.random.Generator:
    return np.random.default_rng(seed)


# --- The catalogue and its file -----------------------------------------------


def test_catalogue_lists_every_fault_in_a_fixed_order(
    faults_config: FaultsConfig, room: Room
) -> None:
    faults = fault_catalogue(faults_config, room.arm)

    assert [fault.key for fault in faults] == KEYS
    assert len({fault.label for fault in faults}) == len(KEYS)
    assert set(KEYS) == set(CHANGED_FIELDS) == set(DESIGNED_TEST)


def test_faults_carry_the_unit_range_and_source_of_the_file(
    catalogue: dict[str, Fault], faults_yaml: dict[str, Any]
) -> None:
    expected = {
        **dict.fromkeys(
            KEYS[:6],
            ("mrad", faults_yaml["encoder_offset"]["max_mrad"], "encoder_offset"),
        ),
        "thermal_expansion": (
            "K",
            faults_yaml["thermal_expansion"]["max_kelvin"],
            "link_geometry",
        ),
        "link_length": ("mm", faults_yaml["link_length"]["max_mm"], "link_geometry"),
        "tool_offset": ("mm", faults_yaml["tool_offset"]["max_mm"], "tool_pose"),
        "tool_tilt": ("mrad", faults_yaml["tool_tilt"]["max_mrad"], "tool_pose"),
        "stale_calibration": (
            "fraction",
            faults_yaml["stale_calibration"]["max_fraction"],
            "encoder_offset",
        ),
        "imager_shift_one": (
            "mm",
            faults_yaml["imager_shift_one"]["max_mm"],
            "camera_shift",
        ),
        "imager_shift_both": (
            "mm",
            faults_yaml["imager_shift_both"]["max_mm"],
            "camera_shift",
        ),
        "imager_tilt_one": (
            "mrad",
            faults_yaml["imager_tilt_one"]["max_mrad"],
            "camera_tilt",
        ),
        "imager_tilt_both": (
            "mrad",
            faults_yaml["imager_tilt_both"]["max_mrad"],
            "camera_tilt",
        ),
        "registration_noise": (
            "mm",
            faults_yaml["registration_noise"]["max_mm"],
            "registration_noise",
        ),
        "registration_bias": (
            "mm",
            faults_yaml["registration_bias"]["max_mm"],
            "registration_noise",
        ),
    }

    for key, (unit, largest, source) in expected.items():
        fault = catalogue[key]
        assert (fault.unit, fault.max_magnitude) == (unit, largest)
        assert fault.source is ErrorSource(source)
        assert fault.max_magnitude > 0.0


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("encoder_offset", "max_mrad"), 0.0),
        (("encoder_offset", "max_mrad"), -1.0),
        (("thermal_expansion", "expansion_per_kelvin"), 0.0),
        (("thermal_expansion", "max_kelvin"), float("inf")),
        (("link_length", "max_mm"), "long"),
        (("tool_offset", "max_deg"), 1.0),
        (("stale_calibration", "max_fraction"), 1.5),
        (("stale_calibration", "max_fraction"), 0.0),
        (("stale_calibration", "as_built", "link_dimension_mm"), -0.5),
        (("stale_calibration", "as_built", "link_twist_mrad"), float("nan")),
    ],
)
def test_bad_fault_settings_are_rejected(
    faults_yaml: dict[str, Any], tmp_path: Path, path: tuple[str, ...], value: Any
) -> None:
    section = faults_yaml
    for key in path[:-1]:
        section = section[key]
    section[path[-1]] = value
    written = tmp_path / "faults.yaml"
    written.write_text(yaml.safe_dump(faults_yaml), encoding="utf-8")

    with pytest.raises(ValidationError):
        load_faults_config(written)


def test_a_missing_fault_is_rejected(faults_yaml: dict[str, Any]) -> None:
    del faults_yaml["registration_bias"]

    with pytest.raises(ValidationError):
        FaultsConfig.model_validate(faults_yaml)


# --- Properties every fault has -----------------------------------------------


@pytest.mark.parametrize("key", KEYS)
def test_magnitude_zero_changes_nothing(
    catalogue: dict[str, Fault], loaded: MachineState, key: str
) -> None:
    rng = rng_for()

    after = apply(catalogue[key], loaded, 0.0, rng)

    assert changed(loaded, after) == set()
    assert rng.bit_generator.state == rng_for().bit_generator.state


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("magnitude", [-0.5, float("nan"), float("inf")])
def test_a_magnitude_that_is_not_a_size_is_rejected(
    catalogue: dict[str, Fault], nominal: MachineState, key: str, magnitude: float
) -> None:
    with pytest.raises(ValueError, match=key):
        apply(catalogue[key], nominal, magnitude, rng_for())


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_fault_changes_only_its_own_fields(
    catalogue: dict[str, Fault], nominal: MachineState, key: str, seed: int
) -> None:
    fault = catalogue[key]

    after = apply(fault, nominal, 0.5 * fault.max_magnitude, rng_for(seed))

    assert changed(nominal, after) in CHANGED_FIELDS[key]


@pytest.mark.parametrize("key", KEYS)
def test_fault_adds_on_top_of_an_existing_error(
    catalogue: dict[str, Fault],
    nominal: MachineState,
    loaded: MachineState,
    key: str,
) -> None:
    fault = catalogue[key]
    magnitude = 0.5 * fault.max_magnitude

    alone = difference(nominal, apply(fault, nominal, magnitude, rng_for()))
    on_top = difference(loaded, apply(fault, loaded, magnitude, rng_for()))

    for name, added in alone.items():
        if name == "imaging.registration_noise_mm":
            continue
        assert on_top[name] == pytest.approx(added, abs=ROUND_OFF), name
    assert changed(loaded, apply(fault, loaded, magnitude, rng_for())) != set()


@pytest.mark.parametrize("key", KEYS)
def test_same_generator_state_gives_the_same_state(
    catalogue: dict[str, Fault], loaded: MachineState, key: str
) -> None:
    fault = catalogue[key]

    first = apply(fault, loaded, fault.max_magnitude, rng_for(11))
    again = apply(fault, loaded, fault.max_magnitude, rng_for(11))
    other = apply(fault, loaded, fault.max_magnitude, rng_for(12))

    assert changed(first, again) == set()
    assert (changed(first, other) == set()) is (key in WITHOUT_DRAW)


def angle_mrad(vector_rad: Any) -> float:
    return float(np.linalg.norm(vector_rad)) * 1e3


def length_mm(vector_mm: Any) -> float:
    return float(np.linalg.norm(vector_mm))


def encoder_size(joint: int) -> Callable[[MachineState], float]:
    def size(state: MachineState) -> float:
        offset = state.arm.encoder_offset_rad
        assert np.count_nonzero(offset) == 1
        return abs(float(offset[joint])) * 1e3

    return size


def one_camera(rows: Any, scale: float) -> float:
    lengths = np.linalg.norm(rows, axis=1) * scale
    assert np.count_nonzero(lengths) == 1
    return float(np.max(lengths))


def both_cameras(rows: Any, scale: float) -> float:
    assert np.array_equal(rows[0], rows[1])
    return float(np.linalg.norm(rows[0])) * scale


def stale_fraction(state: MachineState) -> float:
    assert state.arm_at_calibration is not None
    now, recorded = state.arm, state.arm_at_calibration
    shares = [
        np.linalg.norm(getattr(now, name) - getattr(recorded, name))
        / np.linalg.norm(getattr(now, name))
        for name in LINK_FIELDS
    ]
    assert shares == pytest.approx([shares[0]] * 4, abs=ROUND_OFF)
    return float(shares[0])


def one_link_mm(state: MachineState) -> float:
    change = np.concatenate(
        [state.arm.link_length_delta_mm, state.arm.link_offset_delta_mm]
    )
    assert np.count_nonzero(change) == 1
    return float(np.max(np.abs(change)))


# The size of each fault read back from the state, in the unit of the fault.
# The thermal fault is read from the upper arm, 1150 mm long, with the
# coefficient of 1.2e-5 per K typed here.
SIZE: dict[str, Callable[[MachineState], float]] = {
    **{key: encoder_size(joint) for joint, key in enumerate(KEYS[:6])},
    "thermal_expansion": lambda s: s.arm.link_length_delta_mm[2] / 1150.0 / 1.2e-5,
    "link_length": one_link_mm,
    "tool_offset": lambda s: length_mm(s.arm.tool_offset_mm[:2]),
    "tool_tilt": lambda s: angle_mrad(s.arm.tool_tilt_rad),
    "stale_calibration": stale_fraction,
    "imager_shift_one": lambda s: one_camera(s.imaging.camera_translation_mm, 1.0),
    "imager_shift_both": lambda s: both_cameras(s.imaging.camera_translation_mm, 1.0),
    "imager_tilt_one": lambda s: one_camera(s.imaging.camera_rotation_rad, 1e3),
    "imager_tilt_both": lambda s: both_cameras(s.imaging.camera_rotation_rad, 1e3),
    "registration_noise": lambda s: s.imaging.registration_noise_mm,
    "registration_bias": lambda s: length_mm(s.imaging.registration_bias_mm),
}


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("share", [0.25, 0.5, 1.0])
def test_size_of_the_fault_is_its_magnitude(
    catalogue: dict[str, Fault], nominal: MachineState, key: str, share: float
) -> None:
    fault = catalogue[key]
    magnitude = share * fault.max_magnitude

    after = apply(fault, nominal, magnitude, rng_for())

    assert SIZE[key](after) == pytest.approx(magnitude, abs=1e-9)


# --- What is drawn ------------------------------------------------------------


def test_sign_of_an_encoder_offset_is_drawn(
    catalogue: dict[str, Fault], nominal: MachineState
) -> None:
    fault = catalogue["encoder_offset_joint_3"]

    offsets = [
        apply(fault, nominal, 1.5, rng_for(seed)).arm.encoder_offset_rad[2]
        for seed in range(40)
    ]

    assert set(np.round(offsets, 12)) == {-0.0015, 0.0015}


def test_mechanical_change_hits_every_nonzero_link_dimension_and_no_other(
    catalogue: dict[str, Fault], nominal: MachineState, room: Room
) -> None:
    # robot.yaml: a = 300, 1150, 100 mm on rows 2 to 4, d = 650, 1200, 250 mm
    # on rows 1, 4 and 6; every other link dimension is zero.
    nonzero = {("a", 1), ("a", 2), ("a", 3), ("d", 0), ("d", 3), ("d", 5)}
    assert {("a", int(row)) for row in np.flatnonzero(room.arm.a_mm)} | {
        ("d", int(row)) for row in np.flatnonzero(room.arm.d_mm)
    } == nonzero
    hit = set()
    signs = set()

    for seed in range(200):
        arm = apply(catalogue["link_length"], nominal, 1.0, rng_for(seed)).arm
        for name, change in (
            ("a", arm.link_length_delta_mm),
            ("d", arm.link_offset_delta_mm),
        ):
            hit |= {(name, int(row)) for row in np.flatnonzero(change)}
            signs |= set(change[change != 0.0])

    assert hit == nonzero
    assert signs == {-1.0, 1.0}


def test_tool_offset_lies_across_the_beam_in_a_drawn_direction(
    catalogue: dict[str, Fault], nominal: MachineState
) -> None:
    offsets = np.array(
        [
            apply(
                catalogue["tool_offset"], nominal, 2.0, rng_for(seed)
            ).arm.tool_offset_mm
            for seed in range(100)
        ]
    )

    assert np.array_equal(offsets[:, 2], np.zeros(100))
    assert np.linalg.norm(offsets, axis=1) == pytest.approx(
        np.full(100, 2.0), abs=1e-12
    )
    # Every quadrant of the plane across the beam is reached.
    assert {(x > 0, y > 0) for x, y, _ in offsets} == {
        (True, True),
        (True, False),
        (False, True),
        (False, False),
    }


@pytest.mark.parametrize(
    ("key", "field"),
    [
        ("imager_shift_one", "camera_translation_mm"),
        ("imager_tilt_one", "camera_rotation_rad"),
    ],
)
def test_one_camera_fault_draws_its_camera(
    catalogue: dict[str, Fault], nominal: MachineState, key: str, field: str
) -> None:
    moved = set()

    for seed in range(40):
        after = apply(catalogue[key], nominal, 1.0, rng_for(seed))
        rows = np.flatnonzero(np.any(getattr(after.imaging, field), axis=1))
        assert rows.size == 1
        moved.add(int(rows[0]))

    assert moved == {0, 1}


def test_drawn_directions_cover_the_sphere(
    catalogue: dict[str, Fault], nominal: MachineState
) -> None:
    biases = np.array(
        [
            apply(
                catalogue["registration_bias"], nominal, 1.0, rng_for(seed)
            ).imaging.registration_bias_mm
            for seed in range(400)
        ]
    )

    # A uniform direction has zero mean and a variance of 1/3 per axis; with
    # 400 draws the standard error of the mean is 0.029.
    assert np.mean(biases, axis=0) == pytest.approx(np.zeros(3), abs=0.12)
    assert np.mean(biases**2, axis=0) == pytest.approx(np.full(3, 1 / 3), abs=0.06)


# --- Single faults against hand calculations ----------------------------------


def test_thermal_growth_against_a_hand_calculation(
    catalogue: dict[str, Fault], nominal: MachineState
) -> None:
    # 10 K at 1.2e-5 per K is a growth of 1.2e-4: the links of 300, 1150 and
    # 100 mm grow by 0.036, 0.138 and 0.012 mm, the offsets of 650, 1200 and
    # 250 mm by 0.078, 0.144 and 0.030 mm, and a dimension of zero stays zero.
    arm = apply(catalogue["thermal_expansion"], nominal, 10.0, rng_for()).arm

    assert arm.link_length_delta_mm == pytest.approx(
        [0.0, 0.036, 0.138, 0.012, 0.0, 0.0], abs=ROUND_OFF
    )
    assert arm.link_offset_delta_mm == pytest.approx(
        [0.078, 0.0, 0.0, 0.144, 0.0, 0.030], abs=ROUND_OFF
    )


def test_thermal_growth_uses_the_coefficient_of_the_file(
    faults_yaml: dict[str, Any], room: Room, nominal: MachineState
) -> None:
    assert faults_yaml["thermal_expansion"]["expansion_per_kelvin"] == 1.2e-5
    faults_yaml["thermal_expansion"]["expansion_per_kelvin"] = 2.3e-5
    doubled = fault_catalogue(FaultsConfig.model_validate(faults_yaml), room.arm)[6]

    arm = apply(doubled, nominal, 10.0, rng_for()).arm

    assert doubled.key == "thermal_expansion"
    assert arm.link_length_delta_mm[2] == pytest.approx(0.2645, abs=ROUND_OFF)


def test_registration_noise_is_added_in_quadrature(
    catalogue: dict[str, Fault], loaded: MachineState
) -> None:
    # The state holds 0.6 mm per axis; 0.8 mm more makes 1.0 mm.
    after = apply(catalogue["registration_noise"], loaded, 0.8, rng_for())

    assert loaded.imaging.registration_noise_mm == 0.6
    assert after.imaging.registration_noise_mm == pytest.approx(1.0, abs=ROUND_OFF)
    assert after.imaging.registration_noise_rad == loaded.imaging.registration_noise_rad


def test_stale_calibration_keeps_a_share_of_the_as_built_deviation_on_record(
    catalogue: dict[str, Fault], nominal: MachineState
) -> None:
    fault = catalogue["stale_calibration"]

    quarter = apply(fault, nominal, 0.25, rng_for())
    whole = apply(fault, nominal, 1.0, rng_for())

    assert quarter.arm_at_calibration is not None
    assert whole.arm_at_calibration is not None
    for name in LINK_FIELDS:
        deviation = getattr(whole.arm, name)
        assert np.all(deviation != 0.0)
        # The arm is the same as-built arm at any staleness ...
        assert np.array_equal(getattr(quarter.arm, name), deviation)
        # ... the record of a calibration a quarter stale holds three
        # quarters of its deviation, and a wholly stale one holds none.
        assert getattr(quarter.arm_at_calibration, name) == pytest.approx(
            0.75 * deviation, abs=ROUND_OFF
        )
        assert np.array_equal(getattr(whole.arm_at_calibration, name), np.zeros(6))


def test_as_built_deviation_has_the_spread_of_the_file(
    catalogue: dict[str, Fault], nominal: MachineState, faults_yaml: dict[str, Any]
) -> None:
    as_built = faults_yaml["stale_calibration"]["as_built"]
    assert as_built == {
        "encoder_offset_mrad": 1.0,
        "link_dimension_mm": 0.5,
        "link_twist_mrad": 0.5,
    }
    arms = [
        apply(catalogue["stale_calibration"], nominal, 1.0, rng_for(seed)).arm
        for seed in range(300)
    ]

    def spread(name: str) -> float:
        return float(np.std([getattr(arm, name) for arm in arms]))

    # 1800 draws each: the standard deviation is good to about 2 %.
    assert spread("encoder_offset_rad") == pytest.approx(1.0e-3, rel=0.08)
    assert spread("link_length_delta_mm") == pytest.approx(0.5, rel=0.08)
    assert spread("link_offset_delta_mm") == pytest.approx(0.5, rel=0.08)
    assert spread("link_twist_delta_rad") == pytest.approx(0.5e-3, rel=0.08)


def test_staleness_scales_the_pointing_error_left_by_the_calibration(
    catalogue: dict[str, Fault], nominal: MachineState, program: QAProgram
) -> None:
    fault = catalogue["stale_calibration"]

    def rms_mm(fraction: float) -> float:
        result = path_verification_check(
            program, apply(fault, nominal, fraction, rng_for())
        )
        assert result.rms_mm is not None
        return result.rms_mm

    whole = rms_mm(1.0)

    # The correction is linear in the recorded error to first order: a small
    # staleness leaves that share of the uncorrected pointing error.
    assert whole > 0.5
    assert rms_mm(0.1) == pytest.approx(0.1 * whole, rel=0.02)
    assert rms_mm(0.5) == pytest.approx(0.5 * whole, rel=0.02)
    assert rms_mm(1e-9) == pytest.approx(0.0, abs=1e-6)


def test_a_path_that_was_never_calibrated_cannot_go_stale(
    catalogue: dict[str, Fault], nominal: MachineState
) -> None:
    uncalibrated = replace(nominal, arm_at_calibration=None)

    with pytest.raises(ValueError, match="never calibrated"):
        apply(catalogue["stale_calibration"], uncalibrated, 0.5, rng_for())
    after = apply(catalogue["encoder_offset_joint_1"], uncalibrated, 1.0, rng_for())
    assert after.arm_at_calibration is None


# --- Milestone: every fault is found at its largest magnitude ------------------


@pytest.mark.parametrize("key", FOUND_IN_EVERY_RUN)
@pytest.mark.parametrize("seed", MILESTONE_SEEDS)
def test_each_fault_at_its_largest_magnitude_fails_the_test_designed_for_it(
    catalogue: dict[str, Fault],
    nominal: MachineState,
    suite: Suite,
    key: str,
    seed: int,
) -> None:
    fault = catalogue[key]
    state = apply(fault, nominal, fault.max_magnitude, rng_for(seed))

    results = suite(state)

    failed = {result.test for result in results if not result.passed}
    assert failed, f"{key} at {fault.max_magnitude} {fault.unit} passes every test"
    assert DESIGNED_TEST[key] in failed


@pytest.mark.parametrize(
    ("key", "blind"),
    [
        # An arm error is the same for the laser and for the radiation axis.
        ("encoder_offset_joint_1", {QATest.LASER_COINCIDENCE}),
        ("thermal_expansion", {QATest.LASER_COINCIDENCE}),
        ("link_length", {QATest.LASER_COINCIDENCE}),
        ("stale_calibration", {QATest.LASER_COINCIDENCE}),
        # The laser does not carry the tool error.
        ("tool_offset", {QATest.PATH_VERIFICATION}),
        ("tool_tilt", {QATest.PATH_VERIFICATION}),
        # Neither test without imaging sees the imaging chain.
        ("imager_shift_one", {QATest.LASER_COINCIDENCE, QATest.PATH_VERIFICATION}),
        ("imager_shift_both", {QATest.LASER_COINCIDENCE, QATest.PATH_VERIFICATION}),
        ("imager_tilt_one", {QATest.LASER_COINCIDENCE, QATest.PATH_VERIFICATION}),
        ("imager_tilt_both", {QATest.LASER_COINCIDENCE, QATest.PATH_VERIFICATION}),
        ("registration_noise", {QATest.LASER_COINCIDENCE, QATest.PATH_VERIFICATION}),
        ("registration_bias", {QATest.LASER_COINCIDENCE, QATest.PATH_VERIFICATION}),
    ],
)
def test_tests_that_cannot_see_a_fault_by_construction_read_zero(
    catalogue: dict[str, Fault],
    nominal: MachineState,
    suite: Suite,
    key: str,
    blind: set[QATest],
) -> None:
    fault = catalogue[key]
    state = apply(fault, nominal, fault.max_magnitude, rng_for())

    results = suite(state)

    for result in results:
        if result.test in blind:
            assert result.value == pytest.approx(0.0, abs=1e-9)
            assert result.passed


def test_registration_noise_is_found_by_the_two_beam_check_only_and_by_chance(
    catalogue: dict[str, Fault], nominal: MachineState, program: QAProgram
) -> None:
    # A finding, stated here so that it is not hidden. Random registration
    # noise of 2 mm per axis, the end of its range, blurs the dose but moves
    # its centroid little, because the errors of the 140 beams average out:
    # the end-to-end test and the delivery QA pass (measured over 30 runs:
    # offset at most 0.83 mm, passing rate at least 97 %). Only the
    # ball-target check, whose two beams do not average, fails, and it does
    # so by chance: in 96.8 % of 400 runs, not in every run.
    fault = catalogue["registration_noise"]
    assert DESIGNED_TEST[fault.key] is QATest.BALL_TARGET
    state = apply(fault, nominal, fault.max_magnitude, rng_for())
    by_test: dict[QATest, list[bool]] = {test: [] for test in QATest}

    for seed in range(8):
        run_noise = draw_suite_noise(program, rng_for(seed))
        for result in run_suite(program, state, run_noise, np.zeros(3)):
            by_test[result.test].append(result.passed)
    ball_target_failures = [
        not ball_target_check(
            program,
            state,
            program.simulator.draw_noise(rng_for(seed)),
            np.zeros(3),
        ).passed
        for seed in range(100)
    ]

    assert all(by_test[QATest.END_TO_END])
    assert all(by_test[QATest.DELIVERY_QA])
    assert all(by_test[QATest.LASER_COINCIDENCE])
    assert all(by_test[QATest.PATH_VERIFICATION])
    # 100 runs: the standard error of a rate of 0.97 is 0.017.
    assert 0.88 < np.mean(ball_target_failures) < 1.0
