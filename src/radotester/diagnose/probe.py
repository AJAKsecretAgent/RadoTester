"""A check of whether a group that the network confuses is separable at all.

A group of the classifier is found from its confusion matrix, so it shows
what the network mistakes, not what a survey can separate. This module asks
the second question for one part of the survey: the stereo gaps. A small
classifier of its own is trained on the training samples of the classes of a
group and reads only the pattern of the gaps, each gap less the mean of the
gaps of its survey. Its accuracy on the test samples of the group is set
beside that of the network when the network is made to choose among the same
classes. A probe that does clearly better than the network shows that the
survey holds information on the member of the group that the network does
not use; a probe at the level of a guess shows nothing about the rest of the
survey.

Features in mm. The probe is scikit-learn's histogram-based gradient boosting
with its default settings and a fixed ``random_state``; it takes part in no
choice and in no other reported number.
"""

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from radotester.diagnose.dataset import DataSet
from radotester.diagnose.evaluate import Proportion, share_correct
from radotester.diagnose.survey import FeatureLayout, IntArray
from radotester.transforms import BoolArray, FloatArray


@dataclass(frozen=True)
class GroupProbe:
    """Accuracy within one group of the gap probe and of the network.

    Attributes
    ----------
    group
        The classes of the group.
    probe
        Share of the test samples of the group whose class the probe names.
    network
        Share of the same samples for which the class of the group that the
        network finds most probable is their own.
    """

    group: tuple[int, ...]
    probe: Proportion
    network: Proportion


def gap_pattern(features_mm: FloatArray, layout: FeatureLayout) -> FloatArray:
    """Return the stereo gaps of each survey less their mean, in mm.

    ``features_mm`` holds full feature rows, shape (n, n_features); the
    result has shape (n, n_fiducials).
    """
    no_node: IntArray = np.array([], dtype=np.int64)
    gaps_mm = features_mm[:, layout.columns(no_node, True)]
    pattern: FloatArray = gaps_mm - gaps_mm.mean(axis=1, keepdims=True)
    return pattern


def group_probe(
    data: tuple[DataSet, DataSet],
    group: tuple[int, ...],
    layout: FeatureLayout,
    probabilities: FloatArray,
    settings: tuple[int, float],
) -> GroupProbe:
    """Return the accuracy within ``group`` of the gap probe and of the network.

    Parameters
    ----------
    data
        The training set, whose samples of the group the probe is fitted on,
        and the test set, whose samples of the group are scored.
    group
        The classes to tell apart.
    layout
        Where the stereo gaps sit in a feature row.
    probabilities
        Class probabilities of the network for the test set, shape
        (n_test, n_classes).
    settings
        The ``random_state`` of the probe and the level of the Wilson
        intervals.
    """
    train, test = data
    random_state, confidence_level = settings
    members = np.array(group)
    fitted: BoolArray = np.isin(train.labels, members)
    scored: BoolArray = np.isin(test.labels, members)
    probe = HistGradientBoostingClassifier(random_state=random_state)
    probe.fit(gap_pattern(train.features_mm[fitted], layout), train.labels[fitted])
    named = probe.predict(gap_pattern(test.features_mm[scored], layout))
    chosen = members[np.argmax(probabilities[scored][:, members], axis=1)]
    labels = test.labels[scored]
    return GroupProbe(
        group,
        share_correct(named == labels, confidence_level),
        share_correct(chosen == labels, confidence_level),
    )
