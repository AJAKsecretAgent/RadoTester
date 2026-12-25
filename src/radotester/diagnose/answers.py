"""How the answers of one fitted classifier fall on a labelled data set.

Everything here is counted from the labels and the predicted probabilities of
the data set that is passed; nothing is fitted or drawn. The same counts are
taken for the model of the study and for the smaller model that the dashboard
trains, so that the two can be read side by side.
"""

from dataclasses import dataclass

import numpy as np

from radotester.diagnose.dataset import NO_FAULT_CLASS
from radotester.diagnose.evaluate import (
    Proportion,
    group_index,
    share_correct,
    top_group_confidence,
    within_group,
)
from radotester.diagnose.model import Diagnoser, iteration_count
from radotester.diagnose.survey import IntArray
from radotester.transforms import BoolArray, FloatArray


@dataclass(frozen=True)
class Abstention:
    """The answers given on a data set at the threshold of the validation set.

    Attributes
    ----------
    threshold
        Smallest group probability at which the classifier answers.
    answered
        Share of the samples that were answered.
    accuracy
        Share of the answered samples whose group was the right one.
    """

    threshold: float
    answered: Proportion
    accuracy: Proportion


@dataclass(frozen=True)
class ModelAnswers:
    """What one classifier with its groups and threshold does on a data set.

    Attributes
    ----------
    accuracy
        Share of the samples whose class was the most probable one.
    group_accuracy
        Share of the samples whose most probable class lies in the group of
        their own class: accuracy up to the classes this classifier confuses.
    abstention
        The answers given at the threshold of the classifier.
    unanswered
        Per class, the share of its samples that were not answered.
    no_fault_calls
        Share of the samples called 'no fault' that have no fault.
    no_fault_answers
        The same share among the answered samples.
    right_member
        Per group of several classes, in the order of the groups: among the
        samples of the group that are called a class of it, the share called
        their own class.
    epochs
        Number of epochs that the fit of the network ran.
    """

    accuracy: Proportion
    group_accuracy: Proportion
    abstention: Abstention
    unanswered: tuple[Proportion, ...]
    no_fault_calls: Proportion
    no_fault_answers: Proportion
    right_member: tuple[Proportion, ...]
    epochs: int


def model_answers(
    diagnoser: Diagnoser,
    labels: IntArray,
    probabilities: FloatArray,
    confidence_level: float,
) -> ModelAnswers:
    """Return what ``diagnoser`` does on samples with these labels and probabilities.

    ``probabilities`` are those of ``diagnoser`` for the samples, shape
    (n_samples, n_classes); every proportion carries its Wilson interval at
    ``confidence_level``.
    """
    groups = diagnoser.groups
    predicted = np.argmax(probabilities, axis=1)
    of_class = group_index(groups)
    group_correct: BoolArray = of_class[predicted] == of_class[labels]
    confidence = top_group_confidence(probabilities, groups)
    answered: BoolArray = confidence >= diagnoser.threshold
    fault_free: BoolArray = labels == NO_FAULT_CLASS
    called_fault_free: BoolArray = predicted == NO_FAULT_CLASS
    return ModelAnswers(
        accuracy=share_correct(predicted == labels, confidence_level),
        group_accuracy=share_correct(group_correct, confidence_level),
        abstention=Abstention(
            diagnoser.threshold,
            share_correct(answered, confidence_level),
            share_correct(group_correct[answered], confidence_level),
        ),
        unanswered=tuple(
            share_correct(~answered[labels == k], confidence_level)
            for k in range(len(diagnoser.class_keys))
        ),
        no_fault_calls=share_correct(fault_free[called_fault_free], confidence_level),
        no_fault_answers=share_correct(
            fault_free[called_fault_free & answered], confidence_level
        ),
        right_member=tuple(
            share_correct(within_group(labels, predicted, group), confidence_level)
            for group in groups
            if len(group) > 1
        ),
        epochs=iteration_count(diagnoser.model),
    )
