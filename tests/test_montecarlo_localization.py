"""The localisation sweeps: target position error against each imaging error.

Also the layering that keeps the sweeps usable without any plotting code.
Lengths in mm, angles in rad, detector coordinates in px. Every comparison
states its absolute tolerance and switches the relative one off.
"""

import ast
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import radotester.montecarlo
from radotester.errors.imaging import ImagingError
from radotester.imaging.model import ImagingModel
from radotester.montecarlo.localization import (
    LocalizationSweep,
    RoomAxis,
    SweepSettings,
    axis_vector,
    camera_rows,
    localization_sweep,
    position_error_mm,
    rms_length_mm,
    shift_error,
    tilt_error,
)
from radotester.transforms import rotation_from_vector
from radotester.viz.figures_config import (
    FiguresConfig,
    load_figures_config,
    sweep_settings,
)

# Round-off of a position that went through projection, triangulation and
# registration. No length in that chain exceeds the source-to-detector
# distance, so one rounding moves a point by at most eps times that distance;
# the chain is allowed this many of them.
ROUNDINGS = 20
EPSILON = float(np.finfo(np.float64).eps)

# Round-off of sums and products of a few numbers of order one.
ROUND_OFF = 1e-12

# Shipped geometry, restated by hand: each X-ray source is 1500 mm to the side
# of and 1500 mm above the target, the first on the +x side, and looks at the
# target, so the two central rays are perpendicular and lie in the x-z plane.
SOURCE_TO_TARGET_MM = 1500.0 * np.sqrt(2.0)

# Size at the target of one detector pixel: 0.4 mm demagnified by 3300 mm over
# the source-to-target distance, about 0.257 mm.
PIXEL_AT_TARGET_MM = 0.4 * SOURCE_TO_TARGET_MM / 3300.0
FIDUCIAL_COUNT = 4

# Position error per radian of camera tilt about each room axis, in mm,
# derived by hand for a target point at the room origin.
#
# The software reads the image of a camera tilted by the rotation vector r as
# if the camera were not tilted, so it reconstructs that camera's ray to the
# target turned by -r about the source: the ray direction a becomes a - r x a
# and, the target being 2121 mm away, the ray passes the origin at the offset
# p = -2121 (r x a). The other camera still pins the target to its own central
# ray, which is perpendicular to the first, so the estimate takes the whole of
# p along that ray and half of p along y, where both cameras measure.
#
# First camera, a = (-1, 0, -1) / sqrt 2:
#   r = y: p = 1500 (1, 0, -1), along the second central ray: all of it.
#   r = x: p = 1500 (0, -1, 0), along y: half, (0, -750, 0).
#   r = z: p = 1500 (0, 1, 0), along y: half, (0, 750, 0).
# Second camera, a = (1, 0, -1) / sqrt 2:
#   r = y: p = 1500 (1, 0, 1); r = x: (0, -750, 0); r = z: (0, -750, 0).
# Both alike is the sum of the two.
ONE_CAMERA_TILT_MM_PER_RAD: dict[RoomAxis, tuple[float, float, float]] = {
    "x": (0.0, -750.0, 0.0),
    "y": (1500.0, 0.0, -1500.0),
    "z": (0.0, 750.0, 0.0),
}
BOTH_CAMERAS_TILT_MM_PER_RAD: dict[RoomAxis, tuple[float, float, float]] = {
    "x": (0.0, -1500.0, 0.0),
    "y": (3000.0, 0.0, 0.0),
    "z": (0.0, 0.0, 0.0),
}

# Position error per mm of shift of the first camera along each room axis.
# A camera moved by d sees the target displaced by -d. The part of -d along
# its own central ray, (-1, 0, -1) / sqrt 2, is invisible to it; the part
# along the second central ray, (1, 0, -1) / sqrt 2, becomes position error in
# full and the part along y by half, since the other camera still sees the
# target in place:
#   d = x: -(1 / sqrt 2) (1, 0, -1) / sqrt 2 = (-0.5, 0, 0.5)
#   d = y: (0, -0.5, 0)
#   d = z: (1 / sqrt 2) (1, 0, -1) / sqrt 2 = (0.5, 0, -0.5)
ONE_CAMERA_SHIFT_MM_PER_MM: dict[RoomAxis, tuple[float, float, float]] = {
    "x": (-0.5, 0.0, 0.5),
    "y": (0.0, -0.5, 0.0),
    "z": (0.5, 0.0, -0.5),
}

# Magnitudes at which the hand-derived slopes are checked.
ANCHOR_TILT_RAD = 1e-4
ANCHOR_SHIFT_MM = 0.5

# Trials of the test that compares the noise curve with its predicted slope.
# The squared length of the error is a sum of three normal components with
# variances in the ratio 1 : 1 : 1/2 (see the test), so the relative standard
# error of its mean over n trials is sqrt(2 (1 + 1 + 1/4)) / 2.5 / sqrt(n) and
# that of the root-mean-square half as much: 0.95 % here. The test allows four
# of those plus 2 % for what the prediction leaves out. The seed is fixed, so
# the test cannot flicker.
STATISTICS_TRIAL_COUNT = 2000
RMS_TOLERANCE = 4.0 * 0.5 * np.sqrt(4.5) / 2.5 / np.sqrt(STATISTICS_TRIAL_COUNT) + 0.02

SEED = 20241

# What importing the sweeps must not bring in: the plotting library and the
# drawing package. The probe runs in a child process, where nothing else has
# been imported.
IMPORT_PROBE = (
    "import sys\n"
    "import radotester.montecarlo.localization\n"
    "loaded = [name for name in sys.modules\n"
    "          if name.split('.')[0] == 'matplotlib'\n"
    "          or name.startswith('radotester.viz')]\n"
    "assert not loaded, loaded\n"
)
IMPORT_PROBE_TIMEOUT_S = 120

# The only module outside the drawing package that may import it: the room
# assembly, which measures clearance on the drawn solids.
MAY_IMPORT_VIZ = {"room.py"}


@pytest.fixture(scope="module")
def figures(config_dir: Path) -> FiguresConfig:
    return load_figures_config(config_dir / "figures.yaml")


@pytest.fixture(scope="module")
def shipped_sweep(imaging: ImagingModel, figures: FiguresConfig) -> LocalizationSweep:
    settings = sweep_settings(figures.localization)
    return localization_sweep(imaging, settings, np.random.default_rng(SEED))


def settings_with(**changes: Any) -> SweepSettings:
    """Return small sweep settings that differ from a default only where given.

    The default runs three noise trials at 0 and 1 px, tilts about room y by 0
    and the anchor angle, and shifts along room x by 0 and the anchor distance.
    """
    default = SweepSettings(
        trial_count=3,
        pixel_noise_px=np.array([0.0, 1.0]),
        tilt_axis="y",
        camera_tilt_rad=np.array([0.0, ANCHOR_TILT_RAD]),
        shift_axis="x",
        camera_shift_mm=np.array([0.0, ANCHOR_SHIFT_MM]),
    )
    return replace(default, **changes)


def blank_sweep() -> LocalizationSweep:
    """Return sweep data of three noise levels, three tilts and two shifts, all zero."""
    return LocalizationSweep(
        trial_count=1,
        pixel_noise_px=np.zeros(3),
        noise_rms_error_mm=np.zeros(3),
        tilt_axis="y",
        camera_tilt_rad=np.zeros(3),
        one_camera_tilt_error_mm=np.zeros((3, 3)),
        both_cameras_tilt_error_mm=np.zeros((3, 3)),
        shift_axis="x",
        camera_shift_mm=np.zeros(2),
        one_camera_shift_error_mm=np.zeros((2, 3)),
        both_cameras_shift_error_mm=np.zeros((2, 3)),
    )


def position_round_off_mm(model: ImagingModel) -> float:
    """Return the round-off allowed on a localised position, in mm."""
    largest_mm = max(camera.source_to_detector_mm for camera in model.cameras)
    return ROUNDINGS * EPSILON * largest_mm


def fiducial_reach_mm(model: ImagingModel) -> float:
    """Return the distance in mm of the farthest fiducial from the target."""
    return float(np.linalg.norm(model.fiducials_mm, axis=1).max())


def tilt_tolerance_mm(model: ImagingModel, tilt_rad: float, camera_count: int) -> float:
    """Return what the hand-derived tilt slopes leave out, in mm.

    The slopes hold for a point at the target centre and to first order. A
    fiducial off the centre moves by up to the tilt times its distance from
    the centre more or less than the centre does, and the second-order term is
    the source-to-target distance times the tilt squared; each tilted camera
    adds both.
    """
    first_order_mm = abs(tilt_rad) * fiducial_reach_mm(model)
    second_order_mm = SOURCE_TO_TARGET_MM * tilt_rad**2
    return camera_count * (first_order_mm + second_order_mm)


def shift_tolerance_mm(model: ImagingModel, shift_mm: float) -> float:
    """Return what the hand-derived one-camera shift slopes leave out, in mm.

    Seen from a shifted source, a fiducial off the target centre is displaced
    by the shift scaled by its depth, which differs from that of the centre by
    at most its distance from the centre over the source-to-target distance.
    """
    relative = fiducial_reach_mm(model) / SOURCE_TO_TARGET_MM
    return abs(shift_mm) * relative + position_round_off_mm(model)


# --- layering ------------------------------------------------------------


def imported_modules(source: Path) -> set[str]:
    """Return the name of every module that a source file imports, anywhere in it."""
    imported: set[str] = set()
    for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
    return imported


def test_importing_the_sweeps_loads_no_plotting_code() -> None:
    probe = subprocess.run(
        [sys.executable, "-c", IMPORT_PROBE],
        capture_output=True,
        text=True,
        timeout=IMPORT_PROBE_TIMEOUT_S,
        check=False,
    )

    assert probe.returncode == 0, probe.stderr


def test_the_montecarlo_package_imports_no_plotting_module() -> None:
    imported: set[str] = set()
    for directory in radotester.montecarlo.__path__:
        for source in sorted(Path(directory).glob("*.py")):
            imported |= imported_modules(source)

    assert "radotester.errors.imaging" in imported
    assert not [
        name
        for name in imported
        if name.split(".")[0] == "matplotlib" or name.startswith("radotester.viz")
    ]


def test_only_the_room_assembly_imports_the_drawing_package() -> None:
    importers = set()
    for directory in radotester.__path__:
        package = Path(directory)
        for source in sorted(package.rglob("*.py")):
            inside = source.relative_to(package)
            uses_viz = any(
                name.startswith("radotester.viz") for name in imported_modules(source)
            )
            if uses_viz and inside.parts[0] != "viz":
                importers.add(inside.as_posix())

    assert importers == MAY_IMPORT_VIZ


# --- sweep building blocks -----------------------------------------------


@pytest.mark.parametrize(
    ("axis", "expected"),
    [("x", (1.0, 0.0, 0.0)), ("y", (0.0, 1.0, 0.0)), ("z", (0.0, 0.0, 1.0))],
)
def test_axis_vector_is_the_named_room_axis(
    axis: RoomAxis, expected: tuple[float, float, float]
) -> None:
    np.testing.assert_array_equal(axis_vector(axis), expected)


def test_camera_rows_hold_the_vector_for_the_first_camera_or_for_both() -> None:
    vector = np.array([1.0, -2.0, 3.0])

    np.testing.assert_array_equal(
        camera_rows(vector, both=False), [[1.0, -2.0, 3.0], [0.0, 0.0, 0.0]]
    )
    np.testing.assert_array_equal(
        camera_rows(vector, both=True), [[1.0, -2.0, 3.0], [1.0, -2.0, 3.0]]
    )


@pytest.mark.parametrize(
    ("vectors_mm", "expected_mm"),
    [
        # Squared lengths 25 and 0: mean 12.5. The mean length would be 2.5.
        ([[3.0, 4.0, 0.0], [0.0, 0.0, 0.0]], np.sqrt(12.5)),
        # Squared lengths 9, 0, 0, 0: mean 2.25.
        ([[1.0, -2.0, 2.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], 1.5),
        ([[0.0, 0.0, -7.0]], 7.0),
    ],
)
def test_rms_length_is_the_root_of_the_mean_squared_length(
    vectors_mm: list[list[float]], expected_mm: float
) -> None:
    assert rms_length_mm(np.array(vectors_mm)) == pytest.approx(
        expected_mm, rel=0.0, abs=ROUND_OFF
    )


@pytest.mark.parametrize("both", [False, True])
def test_tilt_error_turns_cameras_and_nothing_else(both: bool) -> None:
    tilt_rad = np.array([1e-3, -2e-3, 3e-3])

    error = tilt_error(tilt_rad, both=both)

    np.testing.assert_array_equal(
        error.camera_rotation_rad, camera_rows(tilt_rad, both=both)
    )
    np.testing.assert_array_equal(error.camera_translation_mm, np.zeros((2, 3)))
    assert error.pixel_noise_px == 0.0
    assert error.registration_noise_mm == 0.0
    assert error.registration_noise_rad == 0.0


@pytest.mark.parametrize("both", [False, True])
def test_shift_error_moves_cameras_and_nothing_else(both: bool) -> None:
    shift_mm = np.array([0.5, -1.5, 2.5])

    error = shift_error(shift_mm, both=both)

    np.testing.assert_array_equal(
        error.camera_translation_mm, camera_rows(shift_mm, both=both)
    )
    np.testing.assert_array_equal(error.camera_rotation_rad, np.zeros((2, 3)))
    assert error.pixel_noise_px == 0.0
    assert error.registration_noise_mm == 0.0
    assert error.registration_noise_rad == 0.0


def test_position_error_is_the_estimate_minus_the_truth(imaging: ImagingModel) -> None:
    # Every camera moved by t sees the target displaced by -t.
    shift_mm = np.array([1.0, -2.0, 3.0])

    error_mm = position_error_mm(
        imaging, shift_error(shift_mm, both=True), np.random.default_rng(SEED)
    )

    np.testing.assert_allclose(
        error_mm, [-1.0, 2.0, -3.0], rtol=0.0, atol=position_round_off_mm(imaging)
    )


def test_position_error_is_measured_at_the_planned_target(
    imaging: ImagingModel,
) -> None:
    # Both cameras turned as one rigid body about the room origin: the system
    # then sees everything turned back about that point, so the estimated
    # position of a target there, and only there, stays where it is.
    turn_rad = np.array([0.01, -0.02, 0.015])
    source_mm = np.stack([camera.T_room_camera[:3, 3] for camera in imaging.cameras])
    carried_mm = source_mm @ rotation_from_vector(turn_rad).T
    error = replace(
        tilt_error(turn_rad, both=True), camera_translation_mm=carried_mm - source_mm
    )

    error_mm = position_error_mm(imaging, error, np.random.default_rng(SEED))

    np.testing.assert_allclose(
        error_mm, np.zeros(3), rtol=0.0, atol=position_round_off_mm(imaging)
    )


def test_position_error_takes_its_noise_from_the_generator(
    imaging: ImagingModel,
) -> None:
    # The localisation draws its detector noise first, one number per detector
    # coordinate of each fiducial in each camera, and then the three numbers of
    # its position noise, which it scales by the standard deviation.
    sigma_mm = 0.3
    error = replace(ImagingError.none(2), registration_noise_mm=sigma_mm)
    reference = np.random.default_rng(SEED)
    reference.standard_normal((2, FIDUCIAL_COUNT, 2))
    expected_mm = sigma_mm * reference.standard_normal(3)

    error_mm = position_error_mm(imaging, error, np.random.default_rng(SEED))

    np.testing.assert_allclose(
        error_mm, expected_mm, rtol=0.0, atol=position_round_off_mm(imaging)
    )


# --- the sweep -----------------------------------------------------------


def test_sweep_repeats_what_was_swept(
    shipped_sweep: LocalizationSweep, figures: FiguresConfig
) -> None:
    config = figures.localization

    assert shipped_sweep.trial_count == config.trial_count
    assert shipped_sweep.tilt_axis == config.tilt_axis
    assert shipped_sweep.shift_axis == config.shift_axis
    np.testing.assert_array_equal(shipped_sweep.pixel_noise_px, config.pixel_noise_px)
    np.testing.assert_allclose(
        shipped_sweep.camera_tilt_rad * 1000.0,
        config.camera_tilt_mrad,
        rtol=0.0,
        atol=ROUND_OFF,
    )
    np.testing.assert_array_equal(shipped_sweep.camera_shift_mm, config.camera_shift_mm)


def test_position_error_is_zero_at_zero_magnitude(
    shipped_sweep: LocalizationSweep, imaging: ImagingModel
) -> None:
    # The shipped sweeps all start at zero (checked with the configuration),
    # and a perfect chain returns the true position to round-off.
    tolerance_mm = position_round_off_mm(imaging)

    assert shipped_sweep.noise_rms_error_mm[0] <= tolerance_mm
    for name in (
        "one_camera_tilt_error_mm",
        "both_cameras_tilt_error_mm",
        "one_camera_shift_error_mm",
        "both_cameras_shift_error_mm",
    ):
        np.testing.assert_allclose(
            getattr(shipped_sweep, name)[0], np.zeros(3), rtol=0.0, atol=tolerance_mm
        )


def test_round_off_allowance_is_far_below_anything_drawn(
    imaging: ImagingModel,
) -> None:
    assert position_round_off_mm(imaging) == pytest.approx(1.47e-11, rel=0.01)


def test_noise_curve_is_reproducible_from_the_seed(imaging: ImagingModel) -> None:
    settings = settings_with(trial_count=5, pixel_noise_px=np.array([0.0, 1.0, 2.0]))

    first = localization_sweep(imaging, settings, np.random.default_rng(SEED))
    again = localization_sweep(imaging, settings, np.random.default_rng(SEED))
    other = localization_sweep(imaging, settings, np.random.default_rng(SEED + 1))

    np.testing.assert_array_equal(first.noise_rms_error_mm, again.noise_rms_error_mm)
    assert np.all(first.noise_rms_error_mm[1:] != other.noise_rms_error_mm[1:])


def test_every_noise_level_is_run_from_the_same_draws(imaging: ImagingModel) -> None:
    # The same trials at 1 px and at 2 px differ by the factor two up to the
    # second-order terms of the registration; trials drawn afresh for each
    # level would differ by about a quarter of the error itself.
    settings = settings_with(pixel_noise_px=np.array([1.0, 2.0]))

    sweep = localization_sweep(imaging, settings, np.random.default_rng(SEED))

    one_px_mm, two_px_mm = sweep.noise_rms_error_mm
    second_order_mm = two_px_mm**2 / fiducial_reach_mm(imaging)
    assert two_px_mm == pytest.approx(2.0 * one_px_mm, rel=0.0, abs=second_order_mm)
    assert second_order_mm < 0.05 * one_px_mm


def test_systematic_curves_do_not_depend_on_the_seed(imaging: ImagingModel) -> None:
    settings = settings_with()

    first = localization_sweep(imaging, settings, np.random.default_rng(SEED))
    other = localization_sweep(imaging, settings, np.random.default_rng(SEED + 1))

    for name in (
        "one_camera_tilt_error_mm",
        "both_cameras_tilt_error_mm",
        "one_camera_shift_error_mm",
        "both_cameras_shift_error_mm",
    ):
        np.testing.assert_array_equal(getattr(first, name), getattr(other, name))


def test_noise_curve_grows_in_proportion_to_the_noise(
    shipped_sweep: LocalizationSweep, imaging: ImagingModel
) -> None:
    sigma_px = shipped_sweep.pixel_noise_px
    rms_mm = shipped_sweep.noise_rms_error_mm

    assert np.all(np.diff(rms_mm) > 0.0)
    # The same draws serve every noise level, so the curve is a straight line
    # up to the second-order terms of the registration, which are of the size
    # of the squared error over the distance between fiducials.
    in_proportion_mm = rms_mm[1] * sigma_px / sigma_px[1]
    np.testing.assert_allclose(
        rms_mm,
        in_proportion_mm,
        rtol=0.0,
        atol=rms_mm[-1] ** 2 / fiducial_reach_mm(imaging),
    )
    assert rms_mm[-1] ** 2 / fiducial_reach_mm(imaging) < 0.05 * rms_mm[-1]


def test_noise_curve_matches_the_scatter_predicted_from_the_geometry(
    imaging: ImagingModel,
) -> None:
    # Along either central ray a fiducial is located by one detector coordinate
    # of the camera that looks across that ray, with a standard deviation of
    # one pixel at the target times the noise; along y by the mean of one
    # coordinate of each camera, with half that variance. The target position
    # follows the mean of the four fiducials, so its squared error has the
    # expectation (1 + 1 + 1/2) / 4 in units of that pixel squared.
    sigma_px = 0.5
    predicted_mm = sigma_px * PIXEL_AT_TARGET_MM * np.sqrt(2.5 / FIDUCIAL_COUNT)
    settings = settings_with(
        trial_count=STATISTICS_TRIAL_COUNT, pixel_noise_px=np.array([0.0, sigma_px])
    )

    sweep = localization_sweep(imaging, settings, np.random.default_rng(SEED))

    assert sweep.noise_rms_error_mm[1] == pytest.approx(predicted_mm, rel=RMS_TOLERANCE)
    assert RMS_TOLERANCE < 0.06


def test_more_trials_steady_the_noise_curve(imaging: ImagingModel) -> None:
    # The root-mean-square over n trials scatters from seed to seed as
    # 1 / sqrt(n): 14 times less with 200 trials than with one. Twelve seeds
    # estimate each scatter to about a fifth, so a ratio of four is safe.
    def scatter(trial_count: int) -> float:
        settings = settings_with(
            trial_count=trial_count, pixel_noise_px=np.array([0.0, 1.0])
        )
        rms_mm = [
            localization_sweep(
                imaging, settings, np.random.default_rng(seed)
            ).noise_rms_error_mm[1]
            for seed in range(SEED, SEED + 12)
        ]
        return float(np.std(rms_mm) / np.mean(rms_mm))

    assert scatter(1) > 4.0 * scatter(200)


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_one_tilted_camera_moves_the_estimate_as_derived(
    imaging: ImagingModel, axis: RoomAxis
) -> None:
    settings = settings_with(tilt_axis=axis)

    sweep = localization_sweep(imaging, settings, np.random.default_rng(SEED))

    np.testing.assert_allclose(
        sweep.one_camera_tilt_error_mm[1],
        np.array(ONE_CAMERA_TILT_MM_PER_RAD[axis]) * ANCHOR_TILT_RAD,
        rtol=0.0,
        atol=tilt_tolerance_mm(imaging, ANCHOR_TILT_RAD, 1),
    )


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_both_cameras_tilted_alike_move_the_estimate_as_derived(
    imaging: ImagingModel, axis: RoomAxis
) -> None:
    settings = settings_with(tilt_axis=axis)

    sweep = localization_sweep(imaging, settings, np.random.default_rng(SEED))

    np.testing.assert_allclose(
        sweep.both_cameras_tilt_error_mm[1],
        np.array(BOTH_CAMERAS_TILT_MM_PER_RAD[axis]) * ANCHOR_TILT_RAD,
        rtol=0.0,
        atol=tilt_tolerance_mm(imaging, ANCHOR_TILT_RAD, 2),
    )


def test_tilt_anchors_tell_the_derived_cases_apart(imaging: ImagingModel) -> None:
    # The smallest derived effect, 750 mm per rad, must stand well clear of
    # what the derivation leaves out, or the anchors above could not fail.
    smallest_effect_mm = 750.0 * ANCHOR_TILT_RAD

    assert tilt_tolerance_mm(imaging, ANCHOR_TILT_RAD, 2) < 0.1 * smallest_effect_mm


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_one_shifted_camera_moves_the_estimate_as_derived(
    imaging: ImagingModel, axis: RoomAxis
) -> None:
    settings = settings_with(shift_axis=axis)

    sweep = localization_sweep(imaging, settings, np.random.default_rng(SEED))

    np.testing.assert_allclose(
        sweep.one_camera_shift_error_mm[1],
        np.array(ONE_CAMERA_SHIFT_MM_PER_MM[axis]) * ANCHOR_SHIFT_MM,
        rtol=0.0,
        atol=shift_tolerance_mm(imaging, ANCHOR_SHIFT_MM),
    )
    assert shift_tolerance_mm(imaging, ANCHOR_SHIFT_MM) < 0.05 * ANCHOR_SHIFT_MM


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_both_cameras_shifted_alike_move_the_estimate_the_other_way(
    imaging: ImagingModel, axis: RoomAxis
) -> None:
    # A rigid translation of the imaging system by t displaces everything it
    # sees by exactly -t.
    settings = settings_with(shift_axis=axis)

    sweep = localization_sweep(imaging, settings, np.random.default_rng(SEED))

    np.testing.assert_allclose(
        sweep.both_cameras_shift_error_mm[1],
        -ANCHOR_SHIFT_MM * np.eye(3)["xyz".index(axis)],
        rtol=0.0,
        atol=position_round_off_mm(imaging),
    )


def test_shipped_curves_follow_the_derived_slopes_at_every_magnitude(
    shipped_sweep: LocalizationSweep, imaging: ImagingModel
) -> None:
    tilt_rad = shipped_sweep.camera_tilt_rad
    shift_mm = shipped_sweep.camera_shift_mm

    for row, angle_rad in zip(
        shipped_sweep.one_camera_tilt_error_mm, tilt_rad, strict=True
    ):
        np.testing.assert_allclose(
            row,
            np.array([1500.0, 0.0, -1500.0]) * angle_rad,
            rtol=0.0,
            atol=tilt_tolerance_mm(imaging, angle_rad, 1)
            + position_round_off_mm(imaging),
        )
    for row, angle_rad in zip(
        shipped_sweep.both_cameras_tilt_error_mm, tilt_rad, strict=True
    ):
        np.testing.assert_allclose(
            row,
            np.array([3000.0, 0.0, 0.0]) * angle_rad,
            rtol=0.0,
            atol=tilt_tolerance_mm(imaging, angle_rad, 2)
            + position_round_off_mm(imaging),
        )
    for row, distance_mm in zip(
        shipped_sweep.one_camera_shift_error_mm, shift_mm, strict=True
    ):
        np.testing.assert_allclose(
            row,
            np.array([-0.5, 0.0, 0.5]) * distance_mm,
            rtol=0.0,
            atol=shift_tolerance_mm(imaging, distance_mm),
        )
    np.testing.assert_allclose(
        shipped_sweep.both_cameras_shift_error_mm,
        np.outer(shift_mm, [-1.0, 0.0, 0.0]),
        rtol=0.0,
        atol=position_round_off_mm(imaging),
    )


@given(axis=st.sampled_from(["x", "y", "z"]), shift_mm=st.floats(-5.0, 5.0))
def test_a_common_shift_of_any_size_moves_the_estimate_the_other_way(
    imaging: ImagingModel, axis: RoomAxis, shift_mm: float
) -> None:
    settings = settings_with(
        trial_count=1, shift_axis=axis, camera_shift_mm=np.array([0.0, shift_mm])
    )

    sweep = localization_sweep(imaging, settings, np.random.default_rng(SEED))

    np.testing.assert_allclose(
        sweep.both_cameras_shift_error_mm[1],
        -shift_mm * np.eye(3)["xyz".index(axis)],
        rtol=0.0,
        atol=position_round_off_mm(imaging),
    )
    np.testing.assert_allclose(
        sweep.one_camera_shift_error_mm[1],
        np.array(ONE_CAMERA_SHIFT_MM_PER_MM[axis]) * shift_mm,
        rtol=0.0,
        atol=shift_tolerance_mm(imaging, shift_mm),
    )


@given(axis=st.sampled_from(["x", "y", "z"]), tilt_rad=st.floats(-2e-3, 2e-3))
def test_a_tilt_of_any_size_moves_the_estimate_along_the_derived_slope(
    imaging: ImagingModel, axis: RoomAxis, tilt_rad: float
) -> None:
    settings = settings_with(
        trial_count=1, tilt_axis=axis, camera_tilt_rad=np.array([0.0, tilt_rad])
    )
    round_off_mm = position_round_off_mm(imaging)

    sweep = localization_sweep(imaging, settings, np.random.default_rng(SEED))

    np.testing.assert_allclose(
        sweep.one_camera_tilt_error_mm[1],
        np.array(ONE_CAMERA_TILT_MM_PER_RAD[axis]) * tilt_rad,
        rtol=0.0,
        atol=tilt_tolerance_mm(imaging, tilt_rad, 1) + round_off_mm,
    )
    np.testing.assert_allclose(
        sweep.both_cameras_tilt_error_mm[1],
        np.array(BOTH_CAMERAS_TILT_MM_PER_RAD[axis]) * tilt_rad,
        rtol=0.0,
        atol=tilt_tolerance_mm(imaging, tilt_rad, 2) + round_off_mm,
    )


def test_sweep_needs_a_stereo_pair(imaging: ImagingModel) -> None:
    three_cameras = replace(imaging, cameras=(*imaging.cameras, imaging.cameras[0]))

    with pytest.raises(ValueError, match="cameras"):
        localization_sweep(three_cameras, settings_with(), np.random.default_rng(SEED))


@pytest.mark.parametrize(
    ("name", "shape"),
    [
        ("noise_rms_error_mm", (2,)),
        ("noise_rms_error_mm", (3, 1)),
        ("one_camera_tilt_error_mm", (3,)),
        ("one_camera_tilt_error_mm", (2, 3)),
        ("both_cameras_tilt_error_mm", (3, 2)),
        ("one_camera_shift_error_mm", (3, 3)),
        ("both_cameras_shift_error_mm", (2,)),
        ("camera_tilt_rad", (3, 1)),
    ],
)
def test_sweep_data_names_the_curve_of_the_wrong_shape(
    name: str, shape: tuple[int, ...]
) -> None:
    with pytest.raises(ValueError, match=name):
        replace(blank_sweep(), **{name: np.zeros(shape)})


def test_sweep_arrays_are_read_only(shipped_sweep: LocalizationSweep) -> None:
    arrays = [
        name
        for name, value in vars(shipped_sweep).items()
        if isinstance(value, np.ndarray)
    ]

    assert len(arrays) == 8
    for name in arrays:
        with pytest.raises(ValueError, match="read-only"):
            getattr(shipped_sweep, name)[...] = 1.0
