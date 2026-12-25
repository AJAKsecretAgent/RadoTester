"""The fault classifier, its baselines and the fitted model the dashboard asks.

Features in mm. Every model is a scikit-learn pipeline fitted on a training
set alone: the features are standardised with the mean and the spread of the
training set and passed to the classifier. The network is a multilayer
perceptron. The baselines are the majority class, a multinomial logistic
regression on the numbers of the survey, and the same regression on those
numbers followed by their absolute values. The second regression is the
yardstick of the network: most faults occur with either sign, so they move
the spread of a survey and not its mean, which a model that is linear in the
numbers cannot use and one that also reads their sizes can. Every fit is
seeded, so a model is the same on one machine for the same data;
bit-identical results across platforms are not claimed.

The groups of a ``Diagnoser`` are the classes that its own network mistakes
for each other on the validation set. They describe that network; they do
not show that a survey cannot separate the classes.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from radotester.diagnose.dataset import (
    DataSet,
    DataSource,
    data_source,
    generate_set,
    set_seeds,
)
from radotester.diagnose.evaluate import (
    abstention_threshold,
    confusion_counts,
    group_index,
    merge_groups,
    row_rates,
    top_group_confidence,
)
from radotester.diagnose.settings import (
    CandidateConfig,
    DiagnosisConfig,
    DiagnosisSettings,
    ModelConfig,
)
from radotester.diagnose.survey import IntArray
from radotester.montecarlo.parallel import RunSettings, map_chunks
from radotester.simulation import Simulator
from radotester.transforms import FloatArray

# Every fit is one item of a parallel run.
FITS_PER_CHUNK = 1


class ModelKind(StrEnum):
    """The kinds of classifier that are fitted."""

    NETWORK = "network"
    LOGISTIC = "logistic"
    LOGISTIC_ABSOLUTE = "logistic_absolute"
    MAJORITY = "majority"


@dataclass(frozen=True, eq=False)
class FitTask:
    """One model to fit: its kind, its columns and, for a network, its shape.

    Attributes
    ----------
    kind
        Which classifier.
    columns
        Columns of the feature rows that the model reads, in its own order.
    candidate
        Hidden layers and L2 penalty of a network; unused by the baselines.
    """

    kind: ModelKind
    columns: IntArray
    candidate: CandidateConfig


@dataclass(frozen=True, eq=False)
class TrainingData:
    """What every fit of a batch shares.

    Attributes
    ----------
    train
        The training set: the only data a fit sees.
    config
        How each kind of model is fitted.
    class_count
        Number of classes of the problem.
    """

    train: DataSet
    config: ModelConfig
    class_count: int


@dataclass(frozen=True, eq=False)
class FittedModel:
    """A fitted pipeline with the columns it reads.

    Attributes
    ----------
    pipeline
        The fitted scaler and classifier.
    columns
        Columns of a full feature row that the pipeline reads.
    class_count
        Number of classes of the problem, whether or not the training set
        held them all.
    """

    pipeline: Pipeline
    columns: IntArray
    class_count: int


def with_absolute_values(features: FloatArray) -> FloatArray:
    """Return every row followed by the absolute values of its numbers.

    Shape (n, 2 * n_features) for rows of shape (n, n_features).
    """
    doubled: FloatArray = np.hstack([features, np.abs(features)])
    return doubled


def _classifier(task: FitTask, config: ModelConfig) -> object:
    """Return the unfitted classifier of ``task``."""
    if task.kind is ModelKind.MAJORITY:
        return DummyClassifier(strategy="most_frequent")
    if task.kind in (ModelKind.LOGISTIC, ModelKind.LOGISTIC_ABSOLUTE):
        return LogisticRegression(
            max_iter=config.logistic_max_iter, random_state=config.random_state
        )
    return MLPClassifier(
        hidden_layer_sizes=task.candidate.hidden_layer_sizes,
        alpha=task.candidate.alpha,
        max_iter=config.max_iter,
        early_stopping=True,
        validation_fraction=config.early_stopping_fraction,
        n_iter_no_change=config.patience,
        random_state=config.random_state,
    )


def _pipeline(task: FitTask, config: ModelConfig) -> Pipeline:
    """Return the unfitted pipeline of ``task``: a scaler, then its classifier.

    The regression on absolute values is given, before the scaler, every
    number followed by its absolute value.
    """
    steps = [StandardScaler(), _classifier(task, config)]
    if task.kind is ModelKind.LOGISTIC_ABSOLUTE:
        steps.insert(0, FunctionTransformer(with_absolute_values))
    return make_pipeline(*steps)


def fit_model(data: TrainingData, task: FitTask) -> FittedModel:
    """Return the model of ``task`` fitted on the training set of ``data`` alone.

    The scaler takes its mean and spread from the same training rows as the
    classifier. A network holds out a part of those rows to decide when to
    stop; no other data enter the fit.
    """
    pipeline = _pipeline(task, data.config)
    pipeline.fit(data.train.features_mm[:, task.columns], data.train.labels)
    return FittedModel(pipeline, task.columns, data.class_count)


def iteration_count(model: FittedModel) -> int:
    """Return the number of iterations that the fit of ``model`` ran.

    For a network these are epochs; for a logistic regression, the steps of
    its solver.
    """
    return int(np.max(model.pipeline[-1].n_iter_))


def _fit_chunk(data: TrainingData, tasks: Sequence[FitTask]) -> list[FittedModel]:
    """Return the fitted model of each task of a chunk."""
    return [fit_model(data, task) for task in tasks]


def fit_models(
    data: TrainingData, tasks: Sequence[FitTask], worker_count: int
) -> list[FittedModel]:
    """Return the fitted model of every task, one process per fit at a time."""
    run = RunSettings(min(worker_count, max(len(tasks), 1)), FITS_PER_CHUNK)
    return [
        model for chunk in map_chunks(_fit_chunk, data, tasks, run) for model in chunk
    ]


def predict_probabilities(model: FittedModel, features_mm: FloatArray) -> FloatArray:
    """Return the class probabilities of full feature rows, shape (n, n_classes).

    ``features_mm`` has shape (n, n_features), mm; the model reads its own
    columns. A class that the training set did not hold has probability zero.
    """
    stated = model.pipeline.predict_proba(features_mm[:, model.columns])
    table = np.zeros((len(features_mm), model.class_count))
    table[:, model.pipeline.classes_] = stated
    return table


@dataclass(frozen=True, eq=False)
class Diagnoser:
    """The fitted classifier with what is needed to read its answers.

    Attributes
    ----------
    model
        The fitted pipeline and the columns of a survey's features it reads.
    class_keys, class_labels
        Short and plain-language name of every class, 'no fault' first.
    groups
        Classes that this network mistakes for each other on the validation
        set: every class in exactly one group. A group is a property of the
        network, not a proof that a survey cannot separate its classes.
    threshold
        The classifier answers when the probability of the group of its most
        probable class is at least this large; chosen on the validation set.
    """

    model: FittedModel
    class_keys: tuple[str, ...]
    class_labels: tuple[str, ...]
    groups: tuple[tuple[int, ...], ...]
    threshold: float

    @property
    def pipeline(self) -> Pipeline:
        """The fitted scikit-learn pipeline."""
        return self.model.pipeline


def shipped_columns(source: DataSource, config: DiagnosisConfig) -> IntArray:
    """Return the feature columns of the shipped model: every node, in order.

    The stereo gaps follow when ``config.survey.include_stereo`` says so.
    """
    layout = source.layout
    return layout.columns(np.arange(layout.node_count), config.survey.include_stereo)


def diagnoser_from_model(
    model: FittedModel,
    source: DataSource,
    validation: DataSet,
    config: DiagnosisConfig,
) -> Diagnoser:
    """Return ``model`` with its groups and threshold, both from ``validation``.

    The groups are those of ``merge_groups`` on the confusion matrix of the
    validation set. The threshold is the smallest for which the answered
    validation samples have the right group at the target rate.
    """
    probabilities = predict_probabilities(model, validation.features_mm)
    predicted = np.argmax(probabilities, axis=1)
    counts = confusion_counts(validation.labels, predicted, model.class_count)
    levels = config.evaluation
    groups = merge_groups(row_rates(counts), levels.group_confusion_level)
    of_class = group_index(groups)
    threshold = abstention_threshold(
        top_group_confidence(probabilities, groups),
        of_class[predicted] == of_class[validation.labels],
        levels.abstention_target_accuracy,
    )
    return Diagnoser(model, source.class_keys, source.class_labels, groups, threshold)


def train_diagnoser(simulator: Simulator, settings: DiagnosisSettings) -> Diagnoser:
    """Return the classifier trained on freshly simulated surveys of ``simulator``.

    The training and the validation set of the interactive size of
    ``settings`` are drawn below the root seed; the selected network is
    fitted on the training set, and the groups and the abstention threshold
    are taken from the validation set. No test set is drawn.
    """
    config = settings.config
    source = data_source(simulator, settings)
    train_seed, validation_seed, _ = set_seeds(config.seed)
    sizes = config.data.interactive
    train = generate_set(source, train_seed, sizes.train_per_class, settings.run)
    validation = generate_set(
        source, validation_seed, sizes.validation_per_class, settings.run
    )
    task = FitTask(
        ModelKind.NETWORK,
        shipped_columns(source, config),
        config.model.candidates[config.model.selected],
    )
    data = TrainingData(train, config.model, len(source.class_keys))
    model = fit_model(data, task)
    return diagnoser_from_model(model, source, validation, config)


@dataclass(frozen=True)
class Diagnosis:
    """The answer of the classifier to one survey.

    Attributes
    ----------
    keys, labels
        Short and plain-language name of every class, the most probable
        first.
    probabilities
        Probability of each class in the same order; they sum to one.
    group
        Keys of the classes that the classifier confuses with the most
        probable one, that class included, in class order.
    group_probability
        Summed probability of the classes of ``group``.
    abstains
        Whether ``group_probability`` is below the threshold of the
        classifier: the answer should then not be relied on.
    """

    keys: tuple[str, ...]
    labels: tuple[str, ...]
    probabilities: tuple[float, ...]
    group: tuple[str, ...]
    group_probability: float
    abstains: bool


def diagnose(diagnoser: Diagnoser, survey_features: FloatArray) -> Diagnosis:
    """Return the classes of one survey ranked by probability.

    Parameters
    ----------
    diagnoser
        The fitted classifier.
    survey_features
        Feature vector of a survey of every node, mm, as
        ``radotester.diagnose.survey.survey_features`` returns it.

    Raises
    ------
    ValueError
        If ``survey_features`` is not one vector.
    """
    features_mm = np.asarray(survey_features, dtype=np.float64)
    if features_mm.ndim != 1:
        raise ValueError(
            f"survey_features: expected one vector, got shape {features_mm.shape}"
        )
    probabilities = predict_probabilities(diagnoser.model, features_mm[None, :])
    order = np.argsort(-probabilities[0], kind="stable")
    group = diagnoser.groups[int(group_index(diagnoser.groups)[order[0]])]
    confidence = float(top_group_confidence(probabilities, diagnoser.groups)[0])
    return Diagnosis(
        tuple(diagnoser.class_keys[k] for k in order),
        tuple(diagnoser.class_labels[k] for k in order),
        tuple(float(probabilities[0, k]) for k in order),
        tuple(diagnoser.class_keys[k] for k in group),
        confidence,
        confidence < diagnoser.threshold,
    )
