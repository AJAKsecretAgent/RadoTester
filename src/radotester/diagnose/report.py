"""The numbers of the fault classifier study as text: the source of the model card.

Run ``python -m radotester.diagnose.report <config directory>`` to simulate
the data sets, fit every model and print every number that
``docs/model_card.md`` quotes for the present study, those of the smaller
model that the dashboard trains included. All of them are measured on
simulated surveys.
"""

import sys
from pathlib import Path

import numpy as np

from radotester.diagnose.answers import ModelAnswers
from radotester.diagnose.dataset import NO_FAULT_CLASS
from radotester.diagnose.evaluate import PairConfusion, Proportion, row_rates
from radotester.diagnose.settings import load_diagnosis_settings
from radotester.diagnose.study import (
    DiagnosisStudy,
    Equivalence,
    InteractiveModel,
    ModelScore,
    diagnosis_study,
    interactive_model,
)
from radotester.simulation import load_simulator

PERCENT = 100.0

Groups = tuple[tuple[int, ...], ...]


def _share(value: Proportion) -> str:
    """Return a proportion as its per cent and its interval in brackets."""
    return (
        f"{PERCENT * value.value:.1f} % "
        f"[{PERCENT * value.low:.1f} to {PERCENT * value.high:.1f}]"
    )


def _counted(value: Proportion) -> str:
    """Return a proportion with its interval and the two counts behind it."""
    return f"{_share(value)} ({value.successes} of {value.total})"


def _score(name: str, score: ModelScore) -> str:
    """Return the three accuracies of one model as a line of text."""
    return (
        f"{name}: accuracy {_share(score.accuracy)}, balanced accuracy "
        f"{PERCENT * score.balanced_accuracy:.1f} %, top two {_share(score.top_two)}"
    )


def _members(keys: tuple[str, ...], group: tuple[int, ...]) -> str:
    """Return the names of the classes of ``group``, separated by commas."""
    return ", ".join(keys[k] for k in group)


def _several(groups: Groups) -> list[tuple[int, ...]]:
    """Return the groups that hold more than one class."""
    return [group for group in groups if len(group) > 1]


def _choices(study: DiagnosisStudy) -> list[str]:
    """Return the lines on what was chosen on the validation set."""
    selection = study.selection
    candidates = ", ".join(f"{PERCENT * value:.1f}" for value in selection.candidates)
    keys = study.diagnoser.class_keys
    return [
        f"validation accuracy of the candidates (%): {candidates}",
        "validation accuracy with the stereo gaps "
        f"{PERCENT * selection.with_stereo:.1f} %, without "
        f"{PERCENT * selection.without_stereo:.1f} %",
        *(
            f"group: {_members(keys, group)}"
            for group in _several(study.diagnoser.groups)
        ),
        *(_residual(keys, pair) for pair in study.equivalences),
    ]


def _residual(keys: tuple[str, ...], pair: Equivalence) -> str:
    """Return the residual of the signature fit of ``pair`` as a line of text."""
    return (
        f"signatures of {keys[pair.target]} from those of {keys[pair.basis]}: "
        f"residual {pair.fit.residual_mm:.1e} mm of {pair.fit.signature_mm:.2f} mm"
    )


def _per_class(study: DiagnosisStudy) -> list[str]:
    """Return one line per class: its recall and its precision."""
    return [
        f"{key}: recall {_share(recall)}, precision {_share(precision)}"
        for key, recall, precision in zip(
            study.diagnoser.class_keys, study.recall, study.precision, strict=True
        )
    ]


def _curves(study: DiagnosisStudy) -> list[str]:
    """Return the lines of accuracy against nodes measured and fault size."""
    curve = study.node_curve
    lines = [
        f"{count} nodes: even {_share(even)}, ranked {_share(ranked)}, random "
        f"{_share(random)} (draws from {PERCENT * low:.1f} to {PERCENT * high:.1f})"
        for count, even, ranked, random, low, high in zip(
            curve.node_counts,
            curve.even,
            curve.ranked,
            curve.random,
            curve.random_low,
            curve.random_high,
            strict=True,
        )
    ]
    sizes = [
        f"fault size bin {number + 1}: exact {_share(exact)}, group {_share(group)}"
        for number, (exact, group) in enumerate(
            zip(study.by_fraction, study.by_fraction_group, strict=True)
        )
    ]
    return [*lines, *sizes]


def _pair(keys: tuple[str, ...], pair: PairConfusion) -> str:
    """Return the two rates of ``pair`` and their mean as text."""
    return (
        f"{keys[pair.first]}, {keys[pair.second]}: "
        f"{PERCENT * pair.forward:.1f} % and {PERCENT * pair.backward:.1f} % "
        f"(mean {PERCENT * pair.mean:.2f} %)"
    )


def _group_rule(study: DiagnosisStudy) -> list[str]:
    """Return the lines on the confusion of pairs on the validation set."""
    keys = study.diagnoser.class_keys
    rule = study.group_rule
    lines = [
        f"validation confusion within a group, {_pair(keys, pair)}"
        for pair in rule.grouped
    ]
    if rule.largest_other is not None:
        lines.append(
            "largest validation confusion across groups, "
            f"{_pair(keys, rule.largest_other)}; largest single rate "
            f"{PERCENT * rule.largest_other_rate:.1f} %"
        )
    return lines


def _conditioning(keys: tuple[str, ...], pair: Equivalence) -> str:
    """Return how the signature fit of ``pair`` was conditioned as a line of text."""
    values = " ".join(f"{value:.1e}" for value in pair.fit.singular_values)
    return (
        f"fit of {keys[pair.target]} from {keys[pair.basis]}: largest weight "
        f"{pair.fit.largest_weight:.3g}, singular values used, relative to the "
        f"largest: {values}"
    )


def _signatures(study: DiagnosisStudy) -> list[str]:
    """Return the conditioning of the signature fits and their controls."""
    keys = study.diagnoser.class_keys
    rates = row_rates(study.confusion.astype(np.int64))
    controls = [
        f"control across groups, {_residual(keys, pair)}, largest weight "
        f"{pair.fit.largest_weight:.3g}; test confusion of the two "
        f"{PERCENT * rates[pair.target, pair.basis]:.1f} % and "
        f"{PERCENT * rates[pair.basis, pair.target]:.1f} %"
        for pair in study.controls
    ]
    return [*(_conditioning(keys, pair) for pair in study.equivalences), *controls]


def _probes(study: DiagnosisStudy) -> list[str]:
    """Return one line per group: the gap probe beside the network."""
    keys = study.diagnoser.class_keys
    return [
        f"gap probe within {_members(keys, probe.group)}: boosted trees on the "
        f"stereo gaps less their mean {_counted(probe.probe)}, network made to "
        f"choose within the group {_counted(probe.network)}"
        for probe in study.probes
    ]


def _answers(
    name: str, keys: tuple[str, ...], groups: Groups, answers: ModelAnswers
) -> list[str]:
    """Return the lines on how the answers of the model ``name`` fall on a test set."""
    abstention = answers.abstention
    no_fault = keys[NO_FAULT_CLASS]
    return [
        f"{name}: exact fault named {_counted(answers.accuracy)}, group named "
        f"{_counted(answers.group_accuracy)}",
        f"{name}: {answers.epochs} epochs",
        f"{name}, test at the threshold {abstention.threshold:.3f}: answered "
        f"{_counted(abstention.answered)}, right group "
        f"{_counted(abstention.accuracy)}",
        *(
            f"{name}, right member named within {_members(keys, group)}: "
            f"{_counted(share)}"
            for group, share in zip(_several(groups), answers.right_member, strict=True)
        ),
        *(
            f"{name}, unanswered of {key}: {_counted(share)}"
            for key, share in zip(keys, answers.unanswered, strict=True)
        ),
        f"{name}, called {no_fault} and right: {_counted(answers.no_fault_calls)}; "
        f"among the answered: {_counted(answers.no_fault_answers)}",
    ]


def _no_fault_calls(study: DiagnosisStudy) -> str:
    """Return the faults behind the test surveys that were called 'no fault'."""
    keys = study.diagnoser.class_keys
    called = study.confusion[:, NO_FAULT_CLASS].astype(np.int64)
    faults = [
        (int(count), keys[k])
        for k, count in enumerate(called)
        if k != NO_FAULT_CLASS and count
    ]
    listed = ", ".join(
        f"{key} {count}" for count, key in sorted(faults, key=lambda item: -item[0])
    )
    return (
        f"called {keys[NO_FAULT_CLASS]} with a fault: "
        f"{sum(count for count, _ in faults)} of {int(called.sum())}: {listed}"
    )


def _calibration(study: DiagnosisStudy) -> list[str]:
    """Return one line per bin of the reliability curve that holds a survey."""
    table = study.calibration
    count = len(table.counts)
    return [
        f"calibration bin {number / count:g} to {(number + 1) / count:g}: stated "
        f"{PERCENT * table.confidence[number]:.1f} %, observed "
        f"{PERCENT * table.accuracy[number]:.1f} %, number of surveys "
        f"{int(table.counts[number])}"
        for number in range(count)
        if table.counts[number]
    ]


def _details(study: DiagnosisStudy) -> list[str]:
    """Return the lines behind the text of the model card beyond its tables."""
    keys = study.diagnoser.class_keys
    validation = study.validation_abstention
    linear, absolute = study.logistic_iterations
    return [
        f"iterations of the logistic regressions: {linear} on the numbers, "
        f"{absolute} on the numbers and their absolute values",
        *_group_rule(study),
        *_signatures(study),
        *_probes(study),
        f"validation at the threshold: answered {_counted(validation.answered)}, "
        f"right group {_counted(validation.accuracy)}",
        *_answers("network", keys, study.diagnoser.groups, study.answers),
        _no_fault_calls(study),
        *_calibration(study),
    ]


def study_summary(study: DiagnosisStudy) -> str:
    """Return every reported number of ``study`` as lines of text."""
    train, validation, test = study.set_sizes
    abstention = study.abstention
    lines = [
        f"samples: {train} training, {validation} validation, {test} test",
        *_choices(study),
        _score("network", study.scores.network),
        _score("network, other choice of stereo gaps", study.scores.other_stereo),
        _score("logistic regression", study.scores.logistic),
        _score(
            "logistic regression on the numbers and their absolute values",
            study.scores.logistic_absolute,
        ),
        _score("majority class", study.scores.majority),
        f"group named: {_share(study.group_accuracy)}",
        f"abstention threshold {abstention.threshold:.3f}: answered "
        f"{_share(abstention.answered)}, right group {_share(abstention.accuracy)}",
        f"expected calibration error: {study.calibration.expected_error:.3f}",
        *_per_class(study),
        *_curves(study),
        *_details(study),
    ]
    return "\n".join(lines)


def interactive_summary(model: InteractiveModel) -> str:
    """Return the evaluation of the dashboard's model as lines of text."""
    name = "interactive model"
    train, validation, test = model.set_sizes
    lines = [
        f"{name}: {train} training and {validation} validation samples, scored "
        f"on the {test} test samples",
        *(
            f"{name}, group: {_members(model.class_keys, group)}"
            for group in _several(model.groups)
        ),
        *_answers(name, model.class_keys, model.groups, model.answers),
    ]
    return "\n".join(lines)


def main(arguments: list[str]) -> None:
    """Run the study of the configuration directory named first and print it.

    The evaluation of the model that the dashboard trains follows that of
    the study.
    """
    config_dir = Path(arguments[0])
    simulator = load_simulator(config_dir)
    settings = load_diagnosis_settings(config_dir)
    study = diagnosis_study(simulator, settings)
    sys.stdout.write(study_summary(study) + "\n")
    sys.stdout.write(interactive_summary(interactive_model(simulator, settings)) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
