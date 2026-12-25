"""Everyday words for the dashboard: error sources, faults and QA tests.

Each entry pairs a label a non-physicist can read with a tooltip that gives
the technical term it stands for. The words describe this simulation only;
no entry is a statement about a real machine.
"""

from dataclasses import dataclass
from types import MappingProxyType

from radotester.errors.faults import (
    FRACTION,
    KELVIN,
    MILLIMETRES,
    MILLIRADIANS,
    Fault,
)
from radotester.errors.sources import ErrorSource
from radotester.kinematics.model import JOINT_COUNT
from radotester.montecarlo.budget import BUDGET_SOURCES, MRAD_PER_RAD, ErrorBudget
from radotester.qa.result import QATest

INTRODUCTION = (
    "A robot arm carries a radiation source around a patient and fires many "
    "thin beams that must all cross at one small target, which two X-ray "
    "cameras locate. Nothing in that chain is perfect. Move the sliders to "
    "make each part more or less accurate, or break one on purpose, and see "
    "where the dose lands and which routine checks notice."
)

DISCLAIMER = (
    "Research and teaching simulation. Not clinical software and not for "
    "treatment decisions. Every number is a statement about this model, not "
    "about any real machine."
)

# The plan fixes each beam's axis but not the roll of the tool about it, so
# the effect of a tool fault depends on the rolls the planner happened to use.
TOOL_ROLL_NOTE = (
    "How much of this appears as a shift of the whole dose rather than a "
    "blur depends on how the arm is rolled about each beam, which is "
    "specific to this plan."
)


@dataclass(frozen=True)
class Wording:
    """One thing of the dashboard in everyday words.

    Attributes
    ----------
    label
        The name shown on the page.
    tooltip
        The technical term and what it means, shown on demand.
    """

    label: str
    tooltip: str


SOURCE_WORDING: MappingProxyType[ErrorSource, Wording] = MappingProxyType(
    {
        ErrorSource.ENCODER_OFFSET: Wording(
            "Joint angle sensors",
            "Encoder offset: each of the six joints reports an angle that is "
            "slightly off.",
        ),
        ErrorSource.LINK_GEOMETRY: Wording(
            "Arm segment dimensions",
            "Link geometry: the length, offset and twist of each arm segment "
            "differ slightly from the values the controller assumes.",
        ),
        ErrorSource.TOOL_POSE: Wording(
            "Mounting of the radiation source",
            "Tool offset and tilt: the radiation source sits slightly shifted "
            f"and tilted on the end of the arm. {TOOL_ROLL_NOTE}",
        ),
        ErrorSource.CAMERA_TILT: Wording(
            "X-ray camera tilt",
            "Camera tilt: each X-ray camera is rotated slightly from where "
            "the software believes it points.",
        ),
        ErrorSource.CAMERA_SHIFT: Wording(
            "X-ray camera position",
            "Camera shift: each X-ray camera stands slightly away from where "
            "the software believes it is.",
        ),
        ErrorSource.DETECTOR_NOISE: Wording(
            "X-ray image noise",
            "Detector noise: random error on where each marker of the target "
            "is seen in each X-ray image.",
        ),
        ErrorSource.REGISTRATION_NOISE: Wording(
            "Target-finding jitter",
            "Registration noise: random error, new at every image, on the "
            "position and orientation computed for the target.",
        ),
    }
)

# What each standard deviation of the nominal budget is the spread of.
BUDGET_WORDING: MappingProxyType[str, str] = MappingProxyType(
    {
        "encoder_offset_rad": "encoder offset of each joint",
        "link_length_mm": "length of each link",
        "link_twist_rad": "twist of each link",
        "link_offset_mm": "offset of each link",
        "tool_offset_mm": "each component of the tool offset",
        "tool_tilt_rad": "each component of the tool tilt",
        "camera_tilt_rad": "tilt of each camera about each room axis",
        "camera_shift_mm": "shift of each camera along each room axis",
        "pixel_noise_px": "noise on each detector coordinate",
        "registration_noise_mm": "noise on each axis of the target position",
        "registration_noise_rad": "noise on each axis of the target orientation",
    }
)

# Unit in which a budget value is shown, by the unit its field name ends in,
# with the factor from the unit of the code.
SHOWN_UNITS: MappingProxyType[str, tuple[float, str]] = MappingProxyType(
    {"rad": (MRAD_PER_RAD, "mrad"), "mm": (1.0, "mm"), "px": (1.0, "px")}
)

FAULT_UNIT_WORDING: MappingProxyType[str, str] = MappingProxyType(
    {
        MILLIRADIANS: "milliradians (1 mrad is about 0.057 degrees)",
        MILLIMETRES: "millimetres",
        KELVIN: "kelvin of warming (the same step as a degree Celsius)",
        FRACTION: (
            "a fraction, from 0 (calibration up to date) to 1 (calibration "
            "corrects nothing of the change)"
        ),
    }
)

# Plain label and plain explanation of each fault, by the key of the fault.
FAULT_WORDING: MappingProxyType[str, Wording] = MappingProxyType(
    {
        **{
            f"encoder_offset_joint_{joint}": Wording(
                f"Joint {joint} angle sensor reads wrong",
                f"Joint {joint} of the arm, counted from the base, reports an "
                "angle that is off by a fixed amount.",
            )
            for joint in range(1, JOINT_COUNT + 1)
        },
        "thermal_expansion": Wording(
            "Arm warms up and grows",
            "Every arm segment grows in proportion to the warming.",
        ),
        "link_length": Wording(
            "One arm segment changes length",
            "One dimension of one arm segment changes, as after a knock or a repair.",
        ),
        "tool_offset": Wording(
            "Radiation source shifted on its mount",
            f"The radiation source is shifted sideways on the arm. {TOOL_ROLL_NOTE}",
        ),
        "tool_tilt": Wording(
            "Radiation source tilted on its mount",
            f"The radiation source is tilted on the arm. {TOOL_ROLL_NOTE}",
        ),
        "stale_calibration": Wording(
            "Arm calibration out of date",
            "The arm has changed since its beam directions were last "
            "calibrated, so the stored corrections no longer fit it.",
        ),
        "imager_shift_one": Wording(
            "One X-ray camera knocked out of place",
            "One of the two X-ray cameras has moved.",
        ),
        "imager_shift_both": Wording(
            "Both X-ray cameras moved together",
            "Both X-ray cameras have moved by the same amount the same way.",
        ),
        "imager_tilt_one": Wording(
            "One X-ray camera tilted",
            "One of the two X-ray cameras has turned about its X-ray source.",
        ),
        "imager_tilt_both": Wording(
            "Both X-ray cameras tilted together",
            "Both X-ray cameras have turned by the same amount the same way.",
        ),
        "registration_noise": Wording(
            "Target finding becomes jittery",
            "The software that finds the target in the X-ray images gives a "
            "different, randomly wrong, position at every image.",
        ),
        "registration_bias": Wording(
            "Target finding is consistently off",
            "The software that finds the target in the X-ray images is wrong "
            "by the same amount in the same direction at every image.",
        ),
    }
)

# What the model card found about the pairs of faults that the classifier
# confuses, by the keys of the two faults. Source: the table of the section
# "Groups: pairs of faults that this network confuses" of docs/model_card.md,
# whose numbers ``python -m radotester.diagnose.report configs`` prints.
# The two faults of each of the first two pairs are equivalent in kind in a
# node survey: a classifier given only the pattern of the stereo gaps is at
# the level of a coin for them, and one threshold on the size of the survey
# does as well as the network. The two faults of the third pair can be
# separated from a survey in principle: the same classifier on the gap
# pattern names the right one clearly more often than the network does.
SAME_IN_KIND_PAIRS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"tool_offset", "tool_tilt"}),
        frozenset({"imager_shift_both", "registration_bias"}),
    }
)
SEPARABLE_PAIRS: frozenset[frozenset[str]] = frozenset(
    {frozenset({"imager_shift_one", "imager_tilt_one"})}
)

# A machine with nothing broken, as the fault selector and the classifier name it.
NO_FAULT_WORDING = Wording(
    "No fault: normal working order",
    "Nothing is broken: the machine has only its everyday inaccuracies.",
)

TEST_WORDING: MappingProxyType[QATest, Wording] = MappingProxyType(
    {
        QATest.BALL_TARGET: Wording(
            "Quick aim check",
            "Ball-target targeting check: two beams are aimed under image "
            "guidance at a ball, and their offset from its centre is "
            "compared with the offset recorded on the error-free machine.",
        ),
        QATest.END_TO_END: Wording(
            "Full treatment rehearsal",
            "End-to-end test: the whole plan is delivered under image "
            "guidance to a test object holding two films. The value is the "
            "distance between the centre of the delivered dose and that of "
            "the planned dose.",
        ),
        QATest.LASER_COINCIDENCE: Wording(
            "Laser pointer check",
            "Laser-to-radiation coincidence: the distance at the target "
            "between the alignment laser and the radiation beam, at one "
            "position of the arm and without the cameras.",
        ),
        QATest.PATH_VERIFICATION: Wording(
            "Arm path check",
            "Path verification: without the cameras, the laser is pointed "
            "from every beam position and its miss of the target centre is "
            "measured. The value is the largest miss; the root mean square "
            "of the misses has a limit of its own.",
        ),
        QATest.DELIVERY_QA: Wording(
            "Dose pattern check",
            "Delivery QA: the delivered films are compared point by point "
            "with the planned films by the gamma index. The value is the "
            "share of points that agree, and it must exceed the limit.",
        ),
    }
)

EVERY_DAY = 1.0


def nominal_values(budget: ErrorBudget, source: ErrorSource) -> str:
    """Return the nominal standard deviations of ``source`` as a phrase.

    Each value of ``budget`` that belongs to the source is named and given in
    mm, mrad or px.
    """
    parts = []
    for name, owner in BUDGET_SOURCES.items():
        if owner is source:
            factor, unit = SHOWN_UNITS[name.rpartition("_")[2]]
            value = factor * getattr(budget, name)
            parts.append(f"{BUDGET_WORDING[name]} {value:g} {unit}")
    return "; ".join(parts)


def source_tooltip(budget: ErrorBudget, source: ErrorSource) -> str:
    """Return the tooltip of the slider of ``source``.

    It gives the technical term and what a slider value of one stands for:
    the nominal standard deviations of ``budget`` in mm, mrad or px.
    """
    return (
        f"{SOURCE_WORDING[source].tooltip} The slider is in multiples of the "
        f"nominal standard deviation: at 1, {nominal_values(budget, source)}."
    )


def fault_wording(fault: Fault) -> Wording:
    """Return the plain label of ``fault`` and its tooltip.

    The tooltip explains the fault, names its technical term and says in
    which unit, and up to which size, the fault is set.

    Raises
    ------
    KeyError
        If the fault has no plain wording here.
    """
    plain = FAULT_WORDING[fault.key]
    tooltip = (
        f"{plain.tooltip} Technical term: {fault.label}. Its size is set in "
        f"{FAULT_UNIT_WORDING[fault.unit]}, up to {fault.max_magnitude:g}."
    )
    return Wording(plain.label, tooltip)


def interval_text(interval_days: float) -> str:
    """Return how often a test is run, in words, from its interval in days."""
    if interval_days == EVERY_DAY:
        return "every day"
    return f"every {interval_days:g} days"
