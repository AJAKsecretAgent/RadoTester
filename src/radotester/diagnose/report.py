"""The numbers of the fault classifier study as text: the source of the model card.

Run ``python -m radotester.diagnose.report <config directory>`` to simulate
the data sets, fit every model and print every number that
``docs/model_card.md`` quotes. All of them are measured on simulated surveys.
"""

import sys
from pathlib import Path

from radotester.diagnose.evaluate import Proportion
from radotester.diagnose.settings import load_diagnosis_settings
from radotester.diagnose.study import DiagnosisStudy, ModelScore, diagnosis_study
from radotester.simulation import load_simulator

PERCENT = 100.0


def _share(value: Proportion) -> str:
    """Return a proportion as its per cent and its interval in brackets."""
    return (
        f"{PERCENT * value.value:.1f} % "
        f"[{PERCENT * value.low:.1f} to {PERCENT * value.high:.1f}]"
    )


def _score(name: str, score: ModelScore) -> str:
    """Return the three accuracies of one model as a line of text."""
    return (
        f"{name}: accuracy {_share(score.accuracy)}, balanced accuracy "
        f"{PERCENT * score.balanced_accuracy:.1f} %, top two {_share(score.top_two)}"
    )


def _choices(study: DiagnosisStudy) -> list[str]:
    """Return the lines on what was chosen on the validation set."""
    selection = study.selection
    candidates = ", ".join(f"{PERCENT * value:.1f}" for value in selection.candidates)
    keys = study.diagnoser.class_keys
    groups = [group for group in study.diagnoser.groups if len(group) > 1]
    return [
        f"validation accuracy of the candidates (%): {candidates}",
        "validation accuracy with the stereo gaps "
        f"{PERCENT * selection.with_stereo:.1f} %, without "
        f"{PERCENT * selection.without_stereo:.1f} %",
        *(f"group: {', '.join(keys[k] for k in group)}" for group in groups),
        *(
            f"signatures of {keys[pair.target]} from those of {keys[pair.basis]}: "
            f"residual {pair.residual_mm:.1e} mm of {pair.signature_mm:.2f} mm"
            for pair in study.equivalences
        ),
    ]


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
        _score("majority class", study.scores.majority),
        f"group named: {_share(study.group_accuracy)}",
        f"abstention threshold {abstention.threshold:.3f}: answered "
        f"{_share(abstention.answered)}, right group {_share(abstention.accuracy)}",
        f"expected calibration error: {study.calibration.expected_error:.3f}",
        *_per_class(study),
        *_curves(study),
    ]
    return "\n".join(lines)


def main(arguments: list[str]) -> None:
    """Run the study of the configuration directory named first and print it."""
    config_dir = Path(arguments[0])
    study = diagnosis_study(
        load_simulator(config_dir), load_diagnosis_settings(config_dir)
    )
    sys.stdout.write(study_summary(study) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
