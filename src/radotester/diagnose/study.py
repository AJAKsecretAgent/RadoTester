"""The evaluation of the fault classifier on held-out simulated surveys.

Lengths in mm. Everything that is chosen (the network among its candidates,
the groups of classes, the abstention threshold, the ranking of the nodes) is
chosen on the validation set; every reported number is measured on the test
set, which no fit and no choice has seen. The study is determined by the root
seed of its settings.

A group holds the classes that the shipped network mistakes for each other.
Accuracy "at group level" is therefore accuracy up to the pairs this network
confuses; it is not a statement that the survey cannot separate them. Two
further checks bear on that question and decide nothing: the comparison of
noise-free signatures, which is necessary and not sufficient for two faults
to be indistinguishable, and the gap probe of ``radotester.diagnose.probe``.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from radotester.diagnose.answers import Abstention, ModelAnswers, model_answers
from radotester.diagnose.dataset import (
    NO_FAULT_CLASS,
    SET_COUNT,
    DataSet,
    DataSource,
    DataSplits,
    data_source,
    generate_set,
    generate_splits,
    set_seeds,
)
from radotester.diagnose.evaluate import (
    Calibration,
    GroupRule,
    Proportion,
    accuracy_by_fraction,
    balanced_accuracy,
    calibration,
    confusion_counts,
    group_index,
    group_rule,
    precisions,
    proportion,
    recalls,
    row_rates,
    share_correct,
    top_two_correct,
)
from radotester.diagnose.model import (
    Diagnoser,
    FitTask,
    FittedModel,
    ModelKind,
    TrainingData,
    diagnoser_from_model,
    fit_models,
    iteration_count,
    predict_probabilities,
    train_diagnoser,
)
from radotester.diagnose.nodes import (
    farthest_point_order,
    importance_order,
    node_importances,
    random_nodes,
)
from radotester.diagnose.probe import GroupProbe, group_probe
from radotester.diagnose.settings import (
    DiagnosisConfig,
    DiagnosisSettings,
)
from radotester.diagnose.survey import (
    MISS_COMPONENTS,
    IntArray,
    exact_survey,
    survey_features,
)
from radotester.dose.e2e import SPACE_DIMENSIONS
from radotester.errors.faults import apply
from radotester.errors.imaging import LocalizationNoise
from radotester.errors.sources import ErrorSource
from radotester.errors.state import MachineState
from radotester.simulation import Simulator
from radotester.transforms import BoolArray, FloatArray, freeze_fields


@dataclass(frozen=True)
class ModelScore:
    """Accuracy of one model on one data set.

    Attributes
    ----------
    accuracy
        Share of the samples whose class was the most probable one.
    balanced_accuracy
        Mean over the classes of the recall of each.
    top_two
        Share of the samples whose class was among the two most probable.
    """

    accuracy: Proportion
    balanced_accuracy: float
    top_two: Proportion


def score_model(
    model: FittedModel, data: DataSet, confidence_level: float
) -> ModelScore:
    """Return the accuracy of ``model`` on ``data`` with its Wilson intervals."""
    probabilities = predict_probabilities(model, data.features_mm)
    predicted = np.argmax(probabilities, axis=1)
    counts = confusion_counts(data.labels, predicted, model.class_count)
    return ModelScore(
        share_correct(predicted == data.labels, confidence_level),
        balanced_accuracy(counts),
        share_correct(top_two_correct(probabilities, data.labels), confidence_level),
    )


@dataclass(frozen=True)
class Selection:
    """What was compared on the validation set, as accuracies there.

    Attributes
    ----------
    candidates
        Accuracy of the network of each candidate, in their order.
    with_stereo, without_stereo
        Accuracy of the selected candidate reading the stereo gaps or not.
    """

    candidates: tuple[float, ...]
    with_stereo: float
    without_stereo: float


@dataclass(frozen=True)
class HeldOutScores:
    """Scores on the test set of the shipped model and of what it is held against.

    Attributes
    ----------
    network
        The shipped network.
    other_stereo
        The same network with the other choice about the stereo gaps.
    logistic
        The logistic regression on the features of the shipped network. It is
        linear in the numbers of a survey, so it cannot use a fault that
        occurs with either sign: it explains why a linear model fails and is
        no yardstick for the network.
    logistic_absolute
        The same regression given every number followed by its absolute
        value: the simple non-linear baseline that the network is held
        against.
    majority
        The majority class, on the same features: the chance level.
    """

    network: ModelScore
    other_stereo: ModelScore
    logistic: ModelScore
    logistic_absolute: ModelScore
    majority: ModelScore


@dataclass(frozen=True)
class SignatureFit:
    """The least-squares fit of some signatures by combinations of others.

    Attributes
    ----------
    residual_mm
        Root mean square of what is left of the target signatures after the
        best linear combination of the basis signatures is removed.
    signature_mm
        Root mean square of the target signatures themselves.
    singular_values
        Singular values of the basis that the fit used, each divided by the
        largest, in decreasing order. The fit drops those below the round-off
        level of ``numpy.linalg.lstsq``. Values far below one that are still
        used mark an ill-conditioned fit, whose small residual is bought with
        large weights.
    largest_weight
        Largest absolute weight that the fit gave a basis signature.
    """

    residual_mm: float
    signature_mm: float
    singular_values: tuple[float, ...]
    largest_weight: float

    @property
    def relative(self) -> float:
        """The residual as a fraction of the signature, infinite for none."""
        if self.signature_mm == 0.0:
            return math.inf
        return self.residual_mm / self.signature_mm


@dataclass(frozen=True)
class Equivalence:
    """How well the signatures of one fault are built from those of another.

    A signature is the survey, free of noise, of an otherwise perfect machine
    with the fault at its largest magnitude, occurring in one way. A residual
    near zero says that the signatures of ``target`` lie in the space spanned
    by those of ``basis``. That is necessary for the two faults to be
    indistinguishable and does not show it: the fit may combine signatures
    with weights and signs that no single fault produces.

    Attributes
    ----------
    target, basis
        Class of the fault that is explained and of the fault that explains.
    fit
        The fit of the signatures of ``target`` by those of ``basis``.
    """

    target: int
    basis: int
    fit: SignatureFit


@dataclass(frozen=True)
class NodeCurve:
    """Test accuracy against the number of nodes measured, per way of choosing.

    Attributes
    ----------
    node_counts
        Numbers of nodes measured; the last is the whole node set.
    even, ranked
        Accuracy with the nodes spread evenly and with those the full model
        ranks highest, one per count.
    random
        Accuracy with nodes drawn at random, the correct answers averaged
        over the draws, one per count.
    random_low, random_high
        Smallest and largest accuracy among the random draws, one per count.
    chance
        Accuracy of a guess among equally frequent classes.
    """

    node_counts: tuple[int, ...]
    even: tuple[Proportion, ...]
    ranked: tuple[Proportion, ...]
    random: tuple[Proportion, ...]
    random_low: tuple[float, ...]
    random_high: tuple[float, ...]
    chance: float


@dataclass(frozen=True, eq=False)
class DiagnosisStudy:
    """Everything the evaluation of the classifier found.

    Attributes
    ----------
    diagnoser
        The shipped network with its groups and threshold.
    class_sources
        Error source of every class; 'no fault' has none.
    set_sizes
        Number of samples of the training, validation and test set.
    selection
        Validation accuracies behind the choices.
    scores
        Test scores of the network and of the baselines.
    logistic_iterations
        Iterations that the solver of the logistic regression ran, on the
        numbers and on the numbers with their absolute values.
    confusion
        Confusion matrix of the test set, rows the true class, shape
        (n_classes, n_classes), counts.
    recall, precision
        Per class, on the test set.
    group_accuracy
        Share of the test samples whose group was the right one: accuracy up
        to the classes that this network confuses.
    equivalences
        Signature comparison of every ordered pair of faults within a group.
    controls
        Signature comparison of the ordered pairs of faults of different
        groups that are fitted at least as closely, relative to the
        signature, as the worst-fitted pair within a group: pairs that pass
        the same test although the network tells them apart.
    group_rule
        Confusion on the validation set of the pairs inside and across the
        groups.
    probes
        Per group of several classes, the gap probe beside the network.
    abstention
        Answers given on the test set.
    validation_abstention
        Answers given on the validation set, on which the threshold was set.
    answers
        How the answers of the shipped network fall on the test set.
    by_fraction, by_fraction_group
        Test accuracy of the fault samples per bin of fault size, on the
        exact class and on the group.
    node_curve
        Test accuracy against the number of nodes measured.
    ranked_nodes
        Every node from the most to the least important to the full model.
    calibration
        Reliability of the stated probabilities on the test set.
    """

    diagnoser: Diagnoser
    class_sources: tuple[ErrorSource | None, ...]
    set_sizes: tuple[int, int, int]
    selection: Selection
    scores: HeldOutScores
    logistic_iterations: tuple[int, int]
    confusion: FloatArray
    recall: tuple[Proportion, ...]
    precision: tuple[Proportion, ...]
    group_accuracy: Proportion
    equivalences: tuple[Equivalence, ...]
    controls: tuple[Equivalence, ...]
    group_rule: GroupRule
    probes: tuple[GroupProbe, ...]
    abstention: Abstention
    validation_abstention: Abstention
    answers: ModelAnswers
    by_fraction: tuple[Proportion, ...]
    by_fraction_group: tuple[Proportion, ...]
    node_curve: NodeCurve
    ranked_nodes: tuple[int, ...]
    calibration: Calibration

    def __post_init__(self) -> None:
        """Freeze the confusion matrix and check that it is square."""
        class_count = len(self.diagnoser.class_keys)
        freeze_fields(self, {"confusion": (class_count, class_count)})


def study_generator(seed: int) -> np.random.Generator:
    """Return the generator of the draws of a study that belong to no data set.

    It is seeded by the child of the root seed that follows those of the
    three data sets. Every call returns a new generator at the start of the
    same stream. The study calls it three times: for the shuffle behind the
    ranking of the nodes, for the random choices of nodes and for the ways the
    faults of the signatures occur. Each of the three is a proper draw on its
    own, and each reported number depends on one of them only, so no number
    is biased by this; the three are not independent of each other, which
    would matter only to a claim about their joint behaviour, and none is
    made. The calls are left as they are because the reported numbers were
    produced with them.
    """
    return np.random.default_rng(np.random.SeedSequence(seed).spawn(SET_COUNT + 1)[-1])


def _columns(
    source: DataSource, nodes: Sequence[int], include_stereo: bool
) -> IntArray:
    """Return the feature columns of ``nodes``, with the stereo gaps if asked."""
    return source.layout.columns(np.array(nodes, dtype=np.int64), include_stereo)


def _first_tasks(source: DataSource, config: DiagnosisConfig) -> list[FitTask]:
    """Return the fits that need no other: candidates, ablation and baselines.

    In this order: the network of every candidate, the selected candidate
    with the other choice about the stereo gaps, the logistic regression, the
    majority class and the logistic regression on absolute values. Every fit
    is seeded by itself, so a further fit changes none of the others.
    """
    every_node = range(source.layout.node_count)
    stereo = config.survey.include_stereo
    shipped = _columns(source, every_node, stereo)
    selected = config.model.candidates[config.model.selected]
    return [
        *(
            FitTask(ModelKind.NETWORK, shipped, candidate)
            for candidate in config.model.candidates
        ),
        FitTask(ModelKind.NETWORK, _columns(source, every_node, not stereo), selected),
        FitTask(ModelKind.LOGISTIC, shipped, selected),
        FitTask(ModelKind.MAJORITY, shipped, selected),
        FitTask(ModelKind.LOGISTIC_ABSOLUTE, shipped, selected),
    ]


def _accuracy(model: FittedModel, data: DataSet) -> float:
    """Return the share of ``data`` whose class ``model`` finds most probable."""
    predicted = np.argmax(predict_probabilities(model, data.features_mm), axis=1)
    return float(np.mean(predicted == data.labels))


def _zero_noise(simulator: Simulator) -> LocalizationNoise:
    """Return localisation draws that are all zero, one acquisition per node."""
    model = simulator.room.imaging
    count = len(simulator.room.nodes)
    images = (count, len(model.cameras), len(model.fiducials_mm), MISS_COMPONENTS)
    per_acquisition = (count, SPACE_DIMENSIONS)
    return LocalizationNoise(
        np.zeros(images), np.zeros(per_acquisition), np.zeros(per_acquisition)
    )


def fault_signatures(
    source: DataSource, label: int, count: int, rng: np.random.Generator
) -> FloatArray:
    """Return ``count`` noise-free signatures of the fault of class ``label``, mm.

    Each is the full feature row of the exact survey of an otherwise perfect
    machine with the fault at its largest magnitude, occurring in a way drawn
    from ``rng``; shape (count, n_features). 'No fault' gives rows of zeros.
    """
    room = source.simulator.room
    perfect = MachineState.nominal(len(room.imaging.cameras))
    noise = _zero_noise(source.simulator)
    rows = []
    for _ in range(count):
        state = perfect
        if label != NO_FAULT_CLASS:
            fault = source.faults[label - 1]
            state = apply(fault, perfect, fault.max_magnitude, rng)
        rows.append(survey_features(exact_survey(room, state, noise)))
    return np.array(rows)


def signature_fit(target_mm: FloatArray, basis_mm: FloatArray) -> SignatureFit:
    """Return the fit of some target signatures by a basis of signatures, in mm.

    Each row of ``target_mm`` is fitted in least squares by a linear
    combination of the rows of ``basis_mm``. Nothing is truncated beyond the
    round-off level of ``numpy.linalg.lstsq``, so the fit also uses
    directions of the basis that are many orders of magnitude weaker than
    its strongest; the singular values and the largest weight returned show
    when it did.
    """
    weights, _, rank, singular = np.linalg.lstsq(basis_mm.T, target_mm.T, rcond=None)
    residual_mm = target_mm - weights.T @ basis_mm
    used = singular[:rank]
    return SignatureFit(
        float(np.sqrt(np.mean(np.square(residual_mm)))),
        float(np.sqrt(np.mean(np.square(target_mm)))),
        tuple(float(value) for value in used / used[:1]),
        float(np.max(np.abs(weights), initial=0.0)),
    )


def signature_comparison(
    source: DataSource, diagnoser: Diagnoser, config: DiagnosisConfig
) -> tuple[tuple[Equivalence, ...], tuple[Equivalence, ...]]:
    """Return the signature comparison within the groups, and its controls.

    The signatures hold the columns that the classifier reads. Every fault
    is drawn ``config.evaluation.signature_draw_count`` times from the
    generator of the study, the faults of the groups first.

    Returns
    -------
    The fit of every ordered pair of faults within a group; then, in class
    order, the fit of every ordered pair of faults of different groups whose
    residual, relative to the signature, is no larger than the largest
    relative residual within a group. The second list is empty when there is
    no group of several classes.
    """
    rng = study_generator(config.seed)
    count = config.evaluation.signature_draw_count
    columns = diagnoser.model.columns
    grouped = [k for group in diagnoser.groups if len(group) > 1 for k in group]
    faults = range(NO_FAULT_CLASS + 1, len(diagnoser.class_keys))
    drawn = [*grouped, *(k for k in faults if k not in grouped)]
    signatures = {k: fault_signatures(source, k, count, rng)[:, columns] for k in drawn}
    of_class = group_index(diagnoser.groups)
    fits = [
        Equivalence(target, basis, signature_fit(signatures[target], signatures[basis]))
        for target in drawn
        for basis in drawn
        if target != basis
    ]
    within = tuple(fit for fit in fits if of_class[fit.target] == of_class[fit.basis])
    worst = max((pair.fit.relative for pair in within), default=-math.inf)
    across = [
        pair
        for pair in fits
        if of_class[pair.target] != of_class[pair.basis] and pair.fit.relative <= worst
    ]
    return within, tuple(sorted(across, key=lambda pair: (pair.target, pair.basis)))


@dataclass(frozen=True, eq=False)
class _NodeChoices:
    """The node subsets of the curve: per count, per way of choosing."""

    counts: tuple[int, ...]
    even: tuple[tuple[int, ...], ...]
    ranked: tuple[tuple[int, ...], ...]
    random: tuple[tuple[tuple[int, ...], ...], ...]

    @property
    def subsets(self) -> list[tuple[int, ...]]:
        """Every subset: the even ones, the ranked ones, then the random ones."""
        drawn = [subset for draws in self.random for subset in draws]
        return [*self.even, *self.ranked, *drawn]


def _node_choices(
    source: DataSource, ranked: tuple[int, ...], config: DiagnosisConfig
) -> _NodeChoices:
    """Return the subsets to try for every count below the whole node set."""
    node_count = source.layout.node_count
    counts = tuple(k for k in config.evaluation.node_counts if k < node_count)
    even = farthest_point_order(source.simulator.room.nodes.direction)
    rng = study_generator(config.seed)
    draws = config.evaluation.random_draw_count
    return _NodeChoices(
        counts,
        tuple(tuple(sorted(even[:k])) for k in counts),
        tuple(tuple(sorted(ranked[:k])) for k in counts),
        tuple(
            tuple(random_nodes(node_count, k, rng) for _ in range(draws))
            for k in counts
        ),
    )


def _pooled(correct: Sequence[int], total: int, confidence_level: float) -> Proportion:
    """Return the mean of several counts of correct answers out of ``total`` each."""
    return proportion(round(float(np.mean(correct))), total, confidence_level)


def _node_curve(
    choices: _NodeChoices, correct: Sequence[int], full: Proportion, level: float
) -> NodeCurve:
    """Assemble the curve from the correct answers of every subset model.

    ``correct`` follows ``choices.subsets``; ``full`` is the accuracy with
    the whole node set, the last point of every line. The node count of that
    last point and the chance level are left at zero.
    """
    count = len(choices.counts)
    draws = np.array(correct[2 * count :]).reshape(count, -1)
    total = full.total
    return NodeCurve(
        (*choices.counts, 0),
        (*(proportion(c, total, level) for c in correct[:count]), full),
        (*(proportion(c, total, level) for c in correct[count : 2 * count]), full),
        (*(_pooled(list(row), total, level) for row in draws), full),
        (*(float(row.min()) / total for row in draws), full.value),
        (*(float(row.max()) / total for row in draws), full.value),
        0.0,
    )


def _curve(
    source: DataSource,
    splits: DataSplits,
    full_model: tuple[tuple[int, ...], Proportion],
    config: DiagnosisConfig,
) -> NodeCurve:
    """Return the node curve: one network refitted per subset of nodes.

    ``full_model`` holds the nodes as the full model ranks them and its
    accuracy on the test set.
    """
    ranked, full = full_model
    choices = _node_choices(source, ranked, config)
    selected = config.model.candidates[config.model.selected]
    stereo = config.survey.include_stereo
    tasks = [
        FitTask(ModelKind.NETWORK, _columns(source, subset, stereo), selected)
        for subset in choices.subsets
    ]
    class_count = len(source.class_keys)
    data = TrainingData(splits.train, config.model, class_count)
    models = fit_models(data, tasks, config.data.worker_count)
    test = splits.test
    correct = [round(_accuracy(model, test) * len(test)) for model in models]
    curve = _node_curve(choices, correct, full, config.evaluation.confidence_level)
    return replace(
        curve,
        node_counts=(*choices.counts, source.layout.node_count),
        chance=1.0 / class_count,
    )


@dataclass(frozen=True, eq=False)
class _Fitted:
    """The models of the first batch of fits."""

    diagnoser: Diagnoser
    other_stereo: FittedModel
    logistic: FittedModel
    majority: FittedModel
    logistic_absolute: FittedModel
    candidates: tuple[FittedModel, ...]


def _selection(
    fitted: _Fitted, validation: DataSet, config: DiagnosisConfig
) -> Selection:
    """Return the validation accuracies of the candidates and of the ablation."""
    candidates = tuple(_accuracy(model, validation) for model in fitted.candidates)
    shipped = candidates[config.model.selected]
    other = _accuracy(fitted.other_stereo, validation)
    stereo = config.survey.include_stereo
    return Selection(
        candidates, shipped if stereo else other, other if stereo else shipped
    )


def diagnosis_study(
    simulator: Simulator, settings: DiagnosisSettings
) -> DiagnosisStudy:
    """Return the evaluation of the classifier at the full sizes of ``settings``.

    The three data sets are drawn, the candidates, the ablation and the
    baselines fitted on the training set, the choices made on the validation
    set, and everything else measured on the test set.

    Raises
    ------
    ValueError
        If a survey cannot be made, as ``radotester.diagnose.dataset`` states.
    """
    config = settings.config
    source = data_source(simulator, settings)
    splits = generate_splits(source, config.seed, config.data.full, settings.run)
    class_count = len(source.class_keys)
    data = TrainingData(splits.train, config.model, class_count)
    models = fit_models(data, _first_tasks(source, config), config.data.worker_count)
    candidate_count = len(config.model.candidates)
    shipped = models[config.model.selected]
    other, logistic, majority, absolute = models[candidate_count:]
    diagnoser = diagnoser_from_model(shipped, source, splits.validation, config)
    candidates = tuple(models[:candidate_count])
    return _measure(
        source,
        splits,
        _Fitted(diagnoser, other, logistic, majority, absolute, candidates),
        settings,
    )


def _validation_record(
    diagnoser: Diagnoser, validation: DataSet, confidence_level: float
) -> tuple[GroupRule, Abstention]:
    """Return what the groups and the threshold of ``diagnoser`` were set on.

    The confusion of the pairs of classes on the validation set, and the
    answers given there at the threshold.
    """
    probabilities = predict_probabilities(diagnoser.model, validation.features_mm)
    predicted = np.argmax(probabilities, axis=1)
    counts = confusion_counts(validation.labels, predicted, len(diagnoser.class_keys))
    answers = model_answers(
        diagnoser, validation.labels, probabilities, confidence_level
    )
    return group_rule(row_rates(counts), diagnoser.groups), answers.abstention


def _measure(
    source: DataSource, splits: DataSplits, fitted: _Fitted, settings: DiagnosisSettings
) -> DiagnosisStudy:
    """Return the study of the fitted models: every number of the test set."""
    config = settings.config
    level = config.evaluation.confidence_level
    diagnoser, test = fitted.diagnoser, splits.test
    probabilities = predict_probabilities(diagnoser.model, test.features_mm)
    predicted = np.argmax(probabilities, axis=1)
    correct: BoolArray = predicted == test.labels
    of_class = group_index(diagnoser.groups)
    group_correct: BoolArray = of_class[predicted] == of_class[test.labels]
    counts = confusion_counts(test.labels, predicted, len(source.class_keys))
    answers = model_answers(diagnoser, test.labels, probabilities, level)
    rule, validation_abstention = _validation_record(
        diagnoser, splits.validation, level
    )
    equivalences, controls = signature_comparison(source, diagnoser, config)
    probe_settings = (config.model.random_state, level)
    faulted = test.labels != NO_FAULT_CLASS
    edges = config.evaluation.fraction_bin_edges
    network = score_model(diagnoser.model, test, level)
    importances = node_importances(
        diagnoser.model, splits.validation, source.layout, study_generator(config.seed)
    )
    ranked = importance_order(importances)
    return DiagnosisStudy(
        diagnoser=diagnoser,
        class_sources=source.class_sources,
        set_sizes=(len(splits.train), len(splits.validation), len(test)),
        selection=_selection(fitted, splits.validation, config),
        scores=HeldOutScores(
            network,
            score_model(fitted.other_stereo, test, level),
            score_model(fitted.logistic, test, level),
            score_model(fitted.logistic_absolute, test, level),
            score_model(fitted.majority, test, level),
        ),
        logistic_iterations=(
            iteration_count(fitted.logistic),
            iteration_count(fitted.logistic_absolute),
        ),
        confusion=counts.astype(np.float64),
        recall=recalls(counts, level),
        precision=precisions(counts, level),
        group_accuracy=answers.group_accuracy,
        equivalences=equivalences,
        controls=controls,
        group_rule=rule,
        probes=tuple(
            group_probe(
                (splits.train, test),
                group,
                source.layout,
                probabilities,
                probe_settings,
            )
            for group in diagnoser.groups
            if len(group) > 1
        ),
        abstention=answers.abstention,
        validation_abstention=validation_abstention,
        answers=answers,
        by_fraction=accuracy_by_fraction(
            correct[faulted], test.fractions[faulted], edges, level
        ),
        by_fraction_group=accuracy_by_fraction(
            group_correct[faulted], test.fractions[faulted], edges, level
        ),
        node_curve=_curve(source, splits, (ranked, network.accuracy), config),
        ranked_nodes=ranked,
        calibration=calibration(
            np.max(probabilities, axis=1),
            correct,
            config.evaluation.calibration_bin_count,
        ),
    )


@dataclass(frozen=True)
class InteractiveModel:
    """The model that the dashboard trains, scored on the test set of the study.

    Attributes
    ----------
    class_keys
        Short name of every class, 'no fault' first.
    groups
        The groups that this model was given by its own validation set.
    set_sizes
        Number of samples of its training and validation set, and of the
        test set of the study that it is scored on.
    answers
        How its answers fall on that test set.
    """

    class_keys: tuple[str, ...]
    groups: tuple[tuple[int, ...], ...]
    set_sizes: tuple[int, int, int]
    answers: ModelAnswers


def interactive_model(
    simulator: Simulator, settings: DiagnosisSettings
) -> InteractiveModel:
    """Return the evaluation of the model that the dashboard trains at start-up.

    The model is the one ``train_diagnoser`` returns: the selected network
    fitted on the interactive sizes of ``settings``, with its own groups and
    threshold. It is scored on the test set of ``diagnosis_study``, which is
    drawn again from the same seed and which that model has never seen.

    Raises
    ------
    ValueError
        If a survey cannot be made, as ``radotester.diagnose.dataset`` states.
    """
    config = settings.config
    source = data_source(simulator, settings)
    diagnoser = train_diagnoser(simulator, settings)
    test_seed = set_seeds(config.seed)[-1]
    test = generate_set(
        source, test_seed, config.data.full.test_per_class, settings.run
    )
    probabilities = predict_probabilities(diagnoser.model, test.features_mm)
    class_count = len(source.class_keys)
    sizes = config.data.interactive
    return InteractiveModel(
        diagnoser.class_keys,
        diagnoser.groups,
        (
            class_count * sizes.train_per_class,
            class_count * sizes.validation_per_class,
            len(test),
        ),
        model_answers(
            diagnoser, test.labels, probabilities, config.evaluation.confidence_level
        ),
    )
