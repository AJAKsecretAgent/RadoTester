"""What the diagnosis panel computes: one node survey and the classifier's answer.

The machine on the page is surveyed at every node of the plan, the trained
classifier of ``radotester.diagnose`` ranks the fault classes, and its answer
is put beside what the sidebar injected, as plain data. Nothing here draws or
touches the page. Lengths in mm; a probability is a fraction of one.
"""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from dashboard_model import NOMINAL_SCALE, PanelInputs, Summary, seed_streams
from dashboard_wording import FAULT_WORDING, NO_FAULT_WORDING, Wording

from radotester.diagnose.dataset import NO_FAULT_KEY
from radotester.diagnose.model import Diagnoser, Diagnosis, diagnose, train_diagnoser
from radotester.diagnose.settings import load_diagnosis_settings
from radotester.diagnose.survey import node_survey, survey_features
from radotester.simulation import Simulator

SURVEY_STREAM = "survey"
# Classes shown with their probabilities, the most probable first.
# Source: this project's choice for the dashboard.
RANKED_COUNT = 5

DIAGNOSIS_NOTE = (
    "Answer of a statistical classifier that reads a simulated node survey. "
    "It was trained and tested on simulated data only, on machines of normal "
    "accuracy with at most one fault; it is not a statement about any real "
    "machine."
)


class Verdict(StrEnum):
    """How the answer of the classifier compares with what was injected."""

    RIGHT = "right"
    SAME_GROUP = "same_group"
    WRONG = "wrong"
    NO_ANSWER = "no_answer"


@dataclass(frozen=True, eq=False)
class SurveyClassifier:
    """The trained classifier with what its survey and its training need.

    Attributes
    ----------
    diagnoser
        The fitted classifier, its groups and its abstention threshold.
    measurement_noise_mm
        Standard deviation in mm of the noise on every measured miss
        component of a survey, as in the training data.
    lower_fraction
        Smallest fault of the training data, as a fraction of the largest
        magnitude of the fault.
    """

    diagnoser: Diagnoser
    measurement_noise_mm: float
    lower_fraction: float


def train_classifier(simulator: Simulator, config_dir: Path) -> SurveyClassifier:
    """Return the classifier trained on simulated surveys of ``simulator``.

    The sizes, the seed and the model are those of ``diagnosis.yaml`` in
    ``config_dir`` for the interactive model; the surveys are simulated on
    the worker processes that file names.
    """
    settings = load_diagnosis_settings(config_dir)
    return SurveyClassifier(
        train_diagnoser(simulator, settings),
        settings.config.survey.measurement_noise_mm,
        settings.config.data.lower_fraction,
    )


def survey_diagnosis(classifier: SurveyClassifier, inputs: PanelInputs) -> Diagnosis:
    """Return the classifier's answer to a node survey of the machine of ``inputs``.

    The survey measures every node of the plan, in mm, with localisation and
    measurement noise drawn from the survey stream of the seed: the same
    settings always give the same survey, and its noise is independent of
    that of the deliveries on the page.

    Raises
    ------
    ValueError
        If the survey cannot be taken, as
        ``radotester.diagnose.survey.node_survey`` states.
    """
    rng = seed_streams(inputs.settings.seed)[SURVEY_STREAM]
    simulator = inputs.simulator
    noise = simulator.draw_noise(rng)
    survey = node_survey(
        simulator.room, inputs.state, noise, classifier.measurement_noise_mm, rng
    )
    return diagnose(classifier.diagnoser, survey_features(survey))


def class_wording(key: str) -> Wording:
    """Return the everyday name and explanation of the class ``key``.

    Raises
    ------
    KeyError
        If ``key`` is neither 'no fault' nor a fault of the catalogue.
    """
    return NO_FAULT_WORDING if key == NO_FAULT_KEY else FAULT_WORDING[key]


def injected_class(chosen: Summary) -> str:
    """Return the key of the class that the sidebar settings ``chosen`` stand for.

    ``chosen`` is the ``settings`` entry of the results. A fault of size zero
    leaves the machine as it was, so it counts as 'no fault'.
    """
    fault = chosen["fault"]
    if fault is None or not fault["magnitude"]:
        return NO_FAULT_KEY
    key: str = fault["key"]
    return key


def within_training(classifier: SurveyClassifier, chosen: Summary) -> bool:
    """Return whether the classifier was trained on machines like that of ``chosen``.

    It was trained with every error source at its nominal size and with no
    fault, or one fault of at least ``lower_fraction`` of its largest
    magnitude.
    """
    nominal = all(entry["scale"] == NOMINAL_SCALE for entry in chosen["error_sources"])
    fault = chosen["fault"]
    if fault is None or not fault["magnitude"]:
        return nominal
    fraction = fault["magnitude"] / fault["max_magnitude"]
    return nominal and fraction >= classifier.lower_fraction


def verdict(diagnosis: Diagnosis, injected_key: str) -> Verdict:
    """Return how ``diagnosis`` compares with the injected class ``injected_key``.

    An answer that names another class of the group of the injected one, the
    classes that the classifier confuses with it, is ``SAME_GROUP``; a
    classifier that abstains gives ``NO_ANSWER``.
    """
    if diagnosis.abstains:
        return Verdict.NO_ANSWER
    if diagnosis.keys[0] == injected_key:
        return Verdict.RIGHT
    if injected_key in diagnosis.group:
        return Verdict.SAME_GROUP
    return Verdict.WRONG


def _named(key: str, technical: str) -> Summary:
    """Return the class ``key`` with its everyday and its technical name."""
    return {"key": key, "label": class_wording(key).label, "technical": technical}


def diagnosis_summary(
    classifier: SurveyClassifier, diagnosis: Diagnosis, chosen: Summary
) -> Summary:
    """Return ``diagnosis`` as plain, JSON-serialisable data beside the truth.

    Keys: ``about`` (what the classifier is), ``abstains`` and the
    ``answer_threshold`` on ``group_probability`` below which it does,
    ``ranked`` (the ``RANKED_COUNT`` most probable classes, each with its
    probability), ``confused_with`` (the other classes of the group of the
    most probable one: those that the classifier often mistakes for it, which
    is a statement about the classifier and not about what a survey could
    separate), ``injected`` (the class that the settings
    ``chosen`` stand for), ``verdict`` (a ``Verdict``) and
    ``within_training_range``.
    """
    technical = dict(zip(diagnosis.keys, diagnosis.labels, strict=True))
    top = slice(RANKED_COUNT)
    ranked = [
        {**_named(key, label), "probability": probability}
        for key, label, probability in zip(
            diagnosis.keys[top],
            diagnosis.labels[top],
            diagnosis.probabilities[top],
            strict=True,
        )
    ]
    injected_key = injected_class(chosen)
    return {
        "about": DIAGNOSIS_NOTE,
        "abstains": diagnosis.abstains,
        "answer_threshold": float(classifier.diagnoser.threshold),
        "ranked": ranked,
        "confused_with": [
            _named(key, technical[key])
            for key in diagnosis.group
            if key != diagnosis.keys[0]
        ],
        "group_probability": diagnosis.group_probability,
        "injected": _named(injected_key, technical[injected_key]),
        "verdict": verdict(diagnosis, injected_key).value,
        "within_training_range": within_training(classifier, chosen),
    }


def with_diagnosis(results: Summary, diagnosis: Summary | None) -> Summary:
    """Return ``results`` with the entry ``diagnosis``: a summary or ``None``.

    ``None`` records that no survey has been run for these results.
    """
    return {**results, "diagnosis": diagnosis}
