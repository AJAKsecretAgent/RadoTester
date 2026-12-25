"""The machine state: the three error models held together."""

import dataclasses

import numpy as np
import pytest

from radotester.errors.imaging import ImagingError
from radotester.errors.kinematic import KinematicError
from radotester.errors.state import MachineState


def assert_perfect_arm(error: KinematicError | None) -> None:
    assert isinstance(error, KinematicError)
    for field in dataclasses.fields(KinematicError):
        assert not np.any(getattr(error, field.name)), field.name


def test_machine_state_holds_the_arm_now_the_arm_at_calibration_and_the_imaging() -> (
    None
):
    names = [field.name for field in dataclasses.fields(MachineState)]

    assert names == ["arm", "arm_at_calibration", "imaging"]


@pytest.mark.parametrize("camera_count", [2, 3])
def test_nominal_state_is_free_of_error_and_calibrated_on_a_perfect_arm(
    camera_count: int,
) -> None:
    state = MachineState.nominal(camera_count)

    assert_perfect_arm(state.arm)
    assert_perfect_arm(state.arm_at_calibration)
    assert state.imaging.camera_translation_mm.shape == (camera_count, 3)
    for field in dataclasses.fields(ImagingError):
        assert not np.any(getattr(state.imaging, field.name)), field.name


def test_a_path_that_was_never_calibrated_is_stated_as_none() -> None:
    state = dataclasses.replace(MachineState.nominal(2), arm_at_calibration=None)

    assert state.arm_at_calibration is None
    assert_perfect_arm(state.arm)


def test_machine_state_cannot_be_changed_in_place() -> None:
    state = MachineState.nominal(2)

    with pytest.raises(dataclasses.FrozenInstanceError):
        state.__setattr__("arm", KinematicError.none())
