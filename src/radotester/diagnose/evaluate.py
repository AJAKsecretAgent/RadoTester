"""Metrics of a classifier: proportions with intervals, confusion, groups, calibration.

Pure functions of labels and predicted probabilities; nothing here fits or
draws anything. A probability table has shape (n_samples, n_classes) with
rows that sum to one.

A group is a set of classes that one fitted classifier mistakes for each
other. It is an empirical property of that classifier on one data set, not a
proof that the classes cannot be told apart from the data.
"""

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from radotester.diagnose.survey import IntArray
from radotester.transforms import BoolArray, FloatArray, freeze_fields

# Two sides of an interval share the probability left outside it.
INTERVAL_SIDES = 2.0

# The classes of a top-two answer, and of a pair that may be confused.
TOP_TWO = 2
PAIR_SIZE = 2.0


def wilson_interval(
    successes: int, total: int, confidence_level: float
) -> tuple[float, float]:
    """Return the Wilson score interval of a proportion, as (low, high).

    Parameters
    ----------
    successes, total
        Number of successes among ``total`` trials, ``total`` at least one.
    confidence_level
        Level of the interval, between zero and one.

    Raises
    ------
    ValueError
        If the counts are not ``0 <= successes <= total`` with ``total >= 1``.
    """
    if not 0 <= successes <= total or total < 1:
        raise ValueError(
            f"need 0 <= successes <= total and total >= 1, got {successes}, {total}"
        )
    z = float(norm.ppf(1.0 - (1.0 - confidence_level) / INTERVAL_SIDES))
    share = successes / total
    spread = 1.0 + z**2 / total
    centre = (share + z**2 / (INTERVAL_SIDES * total)) / spread
    half_width = (
        z
        * np.sqrt(share * (1.0 - share) / total + (z / (INTERVAL_SIDES * total)) ** 2)
        / spread
    )
    low = 0.0 if successes == 0 else max(0.0, float(centre - half_width))
    high = 1.0 if successes == total else min(1.0, float(centre + half_width))
    return low, high


@dataclass(frozen=True)
class Proportion:
    """A proportion with its Wilson score interval.

    Attributes
    ----------
    successes, total
        The counts; a ``total`` of zero leaves ``value`` and the interval NaN.
    low, high
        Ends of the interval.
    """

    successes: int
    total: int
    low: float
    high: float

    @property
    def value(self) -> float:
        """The proportion itself, NaN when there was no trial."""
        return self.successes / self.total if self.total else float("nan")


def proportion(successes: int, total: int, confidence_level: float) -> Proportion:
    """Return ``successes`` out of ``total`` with its Wilson interval."""
    if total == 0:
        return Proportion(0, 0, float("nan"), float("nan"))
    low, high = wilson_interval(successes, total, confidence_level)
    return Proportion(int(successes), int(total), low, high)


def share_correct(correct: BoolArray, confidence_level: float) -> Proportion:
    """Return the share of true entries of ``correct`` with its Wilson interval."""
    return proportion(int(np.sum(correct)), int(np.size(correct)), confidence_level)


def confusion_counts(true: IntArray, predicted: IntArray, class_count: int) -> IntArray:
    """Return the confusion matrix: rows the true class, columns the predicted one.

    Entry (i, j) counts the samples of class i that were called class j,
    shape (class_count, class_count).
    """
    counts = np.zeros((class_count, class_count), dtype=np.int64)
    np.add.at(counts, (true, predicted), 1)
    return counts


def row_rates(counts: IntArray) -> FloatArray:
    """Return a confusion matrix with every row divided by its sum.

    A row without samples is left at zero.
    """
    totals = counts.sum(axis=1, keepdims=True)
    rates: FloatArray = counts / np.maximum(totals, 1)
    return rates


def balanced_accuracy(counts: IntArray) -> float:
    """Return the mean recall over the classes that have samples."""
    totals = counts.sum(axis=1)
    present = totals > 0
    return float(np.mean(np.diag(counts)[present] / totals[present]))


def recalls(counts: IntArray, confidence_level: float) -> tuple[Proportion, ...]:
    """Return, per class, the share of its samples that were called that class."""
    return tuple(
        proportion(int(counts[k, k]), int(counts[k].sum()), confidence_level)
        for k in range(len(counts))
    )


def precisions(counts: IntArray, confidence_level: float) -> tuple[Proportion, ...]:
    """Return, per class, the share of the calls of that class that were right."""
    return tuple(
        proportion(int(counts[k, k]), int(counts[:, k].sum()), confidence_level)
        for k in range(len(counts))
    )


def top_two_correct(probabilities: FloatArray, labels: IntArray) -> BoolArray:
    """Return which samples have their class among the two most probable."""
    best = np.argsort(-probabilities, axis=1, kind="stable")[:, :TOP_TWO]
    hit: BoolArray = np.any(best == np.asarray(labels)[:, None], axis=1)
    return hit


def mutual_confusion(rates: FloatArray) -> FloatArray:
    """Return the confusion of every pair of classes, shape (n_classes, n_classes).

    The confusion of two classes is the mean of the two off-diagonal entries
    that join them in the row-normalised confusion matrix ``rates``: with as
    many samples of each, the share of the samples of the pair that are
    called the other class of the pair.
    """
    mutual: FloatArray = (rates + rates.T) / PAIR_SIZE
    return mutual


def merge_groups(rates: FloatArray, level: float) -> tuple[tuple[int, ...], ...]:
    """Return the groups of classes that the classifier mistakes for each other.

    Two classes are joined when their ``mutual_confusion`` exceeds ``level``,
    also when the classifier calls both by the name of one. Groups are the
    classes connected by such pairs. A group is a statement about the
    classifier whose confusion matrix ``rates`` is: it does not show that the
    data cannot separate the classes.

    Returns
    -------
    Every class in exactly one group; each group in increasing class order
    and the groups in the order of their first class.
    """
    class_count = len(rates)
    group = list(range(class_count))
    mutual = mutual_confusion(rates)
    for first, second in zip(*np.nonzero(np.triu(mutual > level, 1)), strict=True):
        old, new = sorted((group[first], group[second]), reverse=True)
        group = [new if member == old else member for member in group]
    names = sorted(set(group))
    return tuple(
        tuple(k for k in range(class_count) if group[k] == name) for name in names
    )


@dataclass(frozen=True)
class PairConfusion:
    """How often two classes are called by each other's name.

    Attributes
    ----------
    first, second
        The two classes.
    forward, backward
        Share of the samples of ``first`` that are called ``second``, and of
        those of ``second`` that are called ``first``.
    """

    first: int
    second: int
    forward: float
    backward: float

    @property
    def mean(self) -> float:
        """The confusion of the pair: the mean of its two rates."""
        return (self.forward + self.backward) / PAIR_SIZE


@dataclass(frozen=True)
class GroupRule:
    """What the rule that forms the groups saw in one confusion matrix.

    Attributes
    ----------
    grouped
        Every pair of classes of one group, in class order.
    largest_other
        The pair of classes of two different groups with the largest
        confusion, the first such pair in class order winning a tie; ``None``
        when one group holds every class.
    largest_other_rate
        Largest single rate at which a class is called a class of another
        group; zero when one group holds every class.
    """

    grouped: tuple[PairConfusion, ...]
    largest_other: PairConfusion | None
    largest_other_rate: float


def group_rule(rates: FloatArray, groups: tuple[tuple[int, ...], ...]) -> GroupRule:
    """Return the confusion of the pairs inside and across ``groups``.

    ``rates`` is the row-normalised confusion matrix that the groups were
    formed on.
    """
    of_class = group_index(groups)
    pairs = [
        PairConfusion(
            first, second, float(rates[first, second]), float(rates[second, first])
        )
        for first in range(len(rates))
        for second in range(first + 1, len(rates))
    ]
    others = [pair for pair in pairs if of_class[pair.first] != of_class[pair.second]]
    largest = max(others, key=lambda pair: pair.mean, default=None)
    return GroupRule(
        tuple(pair for pair in pairs if of_class[pair.first] == of_class[pair.second]),
        largest,
        max((max(pair.forward, pair.backward) for pair in others), default=0.0),
    )


def within_group(
    labels: IntArray, predicted: IntArray, group: tuple[int, ...]
) -> BoolArray:
    """Return, for the samples of ``group`` called a class of it, which are right.

    Only the samples whose class and whose predicted class both belong to
    ``group`` are kept; an entry is true when the two are the same class.
    """
    members = np.array(group)
    inside = np.isin(labels, members) & np.isin(predicted, members)
    right: BoolArray = predicted[inside] == labels[inside]
    return right


def group_index(groups: tuple[tuple[int, ...], ...]) -> IntArray:
    """Return the index in ``groups`` of the group of every class, shape (n,)."""
    index = np.zeros(sum(len(group) for group in groups), dtype=np.int64)
    for number, group in enumerate(groups):
        index[list(group)] = number
    return index


def group_probabilities(
    probabilities: FloatArray, groups: tuple[tuple[int, ...], ...]
) -> FloatArray:
    """Return the probability of every group, shape (n_samples, n_groups).

    The probability of a group is the sum of those of its classes.
    """
    summed: FloatArray = np.stack(
        [probabilities[:, list(group)].sum(axis=1) for group in groups], axis=1
    )
    return summed


def top_group_confidence(
    probabilities: FloatArray, groups: tuple[tuple[int, ...], ...]
) -> FloatArray:
    """Return the probability of the group of each sample's most probable class."""
    top_group = group_index(groups)[np.argmax(probabilities, axis=1)]
    per_group = group_probabilities(probabilities, groups)
    confidence: FloatArray = per_group[np.arange(len(per_group)), top_group]
    return confidence


def abstention_threshold(
    confidence: FloatArray, correct: BoolArray, target_accuracy: float
) -> float:
    """Return the smallest confidence threshold whose answers reach the target.

    The candidates are the confidences of the samples themselves. With a
    threshold the classifier answers the samples whose confidence is at least
    that large; the smallest candidate whose answers are right at a rate of
    at least ``target_accuracy`` is returned.

    Returns
    -------
    The threshold, or one when no candidate reaches the target: the
    classifier then answers only when it is certain.
    """
    order = np.argsort(-confidence, kind="stable")
    answered = np.arange(1, len(order) + 1)
    accuracy = np.cumsum(correct[order]) / answered
    ranked = confidence[order]
    last_of_tie = np.append(ranked[1:] != ranked[:-1], True)
    reached = np.flatnonzero(last_of_tie & (accuracy >= target_accuracy))
    return float(ranked[reached[-1]]) if reached.size else 1.0


@dataclass(frozen=True, eq=False)
class Calibration:
    """How well the stated probabilities match the observed accuracy.

    The samples are sorted into bins of equal width of their largest class
    probability, from zero to one.

    Attributes
    ----------
    expected_error
        Expected calibration error: the mean over the samples of the gap
        between the mean confidence and the accuracy of their bin.
    confidence, accuracy
        Mean confidence and accuracy of each bin, zero for an empty bin,
        shape (n_bins,) each.
    counts
        Number of samples in each bin, shape (n_bins,).
    """

    expected_error: float
    confidence: FloatArray
    accuracy: FloatArray
    counts: FloatArray

    def __post_init__(self) -> None:
        """Freeze the arrays and check that they describe the same bins."""
        freeze_fields(self, {"confidence": (-1,)})
        per_bin = (len(self.confidence),)
        freeze_fields(self, dict.fromkeys(("accuracy", "counts"), per_bin))


def calibration(
    confidence: FloatArray, correct: BoolArray, bin_count: int
) -> Calibration:
    """Return the calibration of ``confidence`` against ``correct``.

    ``confidence`` is the largest class probability of each sample and
    ``correct`` whether that class was the right one.
    """
    bins = np.minimum((confidence * bin_count).astype(np.int64), bin_count - 1)
    counts = np.bincount(bins, minlength=bin_count).astype(np.float64)
    filled = np.maximum(counts, 1.0)
    mean_confidence = np.bincount(bins, confidence, bin_count) / filled
    accuracy = np.bincount(bins, correct.astype(np.float64), bin_count) / filled
    gap = np.abs(mean_confidence - accuracy)
    expected_error = float(np.sum(counts * gap) / np.sum(counts))
    return Calibration(expected_error, mean_confidence, accuracy, counts)


def accuracy_by_fraction(
    correct: BoolArray,
    fractions: FloatArray,
    edges: tuple[float, ...],
    confidence_level: float,
) -> tuple[Proportion, ...]:
    """Return the accuracy in each bin of fault size, with its Wilson interval.

    ``fractions`` is the size of the fault of each sample as a fraction of
    its largest magnitude and ``edges`` the increasing bin edges. A bin holds
    its lower edge; the last bin holds its upper edge too.
    """
    inner = np.array(edges[1:-1])
    bins = np.digitize(fractions, inner)
    inside = (fractions >= edges[0]) & (fractions <= edges[-1])
    return tuple(
        share_correct(correct[inside & (bins == number)], confidence_level)
        for number in range(len(edges) - 1)
    )
