"""The fault classifier: the node survey, the data sets, the model and its metrics.

Lengths in mm. The data sets and the networks here are tiny, so that the
whole file runs in seconds; nothing asserted is an accuracy. Every comparison
states its absolute tolerance and switches the relative one off.
"""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from radotester.diagnose.answers import ModelAnswers, model_answers
from radotester.diagnose.dataset import (
    NO_FAULT_KEY,
    DataSet,
    DataSource,
    SampleSpec,
    data_source,
    generate_set,
    generate_splits,
    sample_survey,
    set_seeds,
)
from radotester.diagnose.evaluate import (
    abstention_threshold,
    accuracy_by_fraction,
    balanced_accuracy,
    calibration,
    confusion_counts,
    group_index,
    group_rule,
    merge_groups,
    mutual_confusion,
    precisions,
    recalls,
    row_rates,
    top_group_confidence,
    top_two_correct,
    wilson_interval,
    within_group,
)
from radotester.diagnose.model import (
    Diagnoser,
    FitTask,
    ModelKind,
    TrainingData,
    diagnose,
    diagnoser_from_model,
    fit_model,
    iteration_count,
    predict_probabilities,
    shipped_columns,
    train_diagnoser,
    with_absolute_values,
)
from radotester.diagnose.nodes import (
    farthest_point_order,
    importance_order,
    node_importances,
    random_nodes,
)
from radotester.diagnose.probe import gap_pattern, group_probe
from radotester.diagnose.report import interactive_summary, study_summary
from radotester.diagnose.settings import (
    DiagnosisConfig,
    DiagnosisSettings,
    load_diagnosis_config,
    load_diagnosis_settings,
)
from radotester.diagnose.study import (
    DiagnosisStudy,
    InteractiveModel,
    diagnosis_study,
    fault_signatures,
    interactive_model,
    signature_fit,
    study_generator,
)
from radotester.diagnose.survey import (
    NODE_FEATURES,
    FeatureLayout,
    exact_survey,
    node_survey,
    stereo_gap_mm,
    survey_features,
    survey_layout,
)
from radotester.errors.faults import apply
from radotester.errors.imaging import LocalizationNoise
from radotester.errors.sources import ErrorSource
from radotester.errors.state import MachineState
from radotester.montecarlo.budget import draw_error_sample, machine_state
from radotester.montecarlo.parallel import RunSettings
from radotester.simulation import Simulator

# Round-off of sums and products of a few numbers of order one.
ROUND_OFF = 1e-12

# Round-off of a miss in mm after the chain of transforms of a delivery.
MISS_ROUND_OFF_MM = 1e-9

CLASS_COUNT = 18

# The tiny networks and the short logistic fits here stop before they have
# converged, which is all the same to what is asserted.
pytestmark = pytest.mark.filterwarnings("ignore::sklearn.exceptions.ConvergenceWarning")
IN_PROCESS = RunSettings(1, 50)


def tiny_config(config: DiagnosisConfig, test_per_class: int) -> DiagnosisConfig:
    """Return ``config`` with a few samples, two small networks and two node counts."""
    sizes = config.data.full.model_copy(
        update={
            "train_per_class": 6,
            "validation_per_class": 3,
            "test_per_class": test_per_class,
        }
    )
    small = config.model.candidates[0].model_copy(update={"hidden_layer_sizes": (8,)})
    wide = small.model_copy(update={"hidden_layer_sizes": (12,)})
    return config.model_copy(
        update={
            "data": config.data.model_copy(
                update={"full": sizes, "interactive": sizes, "worker_count": 1}
            ),
            "model": config.model.model_copy(
                update={
                    "candidates": (small, wide),
                    "selected": 1,
                    "max_iter": 30,
                    "logistic_max_iter": 20,
                }
            ),
            "evaluation": config.evaluation.model_copy(
                update={
                    "node_counts": (2, 5),
                    "random_draw_count": 2,
                    "signature_draw_count": 8,
                }
            ),
        }
    )


@pytest.fixture(scope="module")
def settings(config_dir: Path) -> DiagnosisSettings:
    """Return the shipped settings shrunk to a few samples and small networks."""
    shipped = load_diagnosis_settings(config_dir)
    return replace(shipped, config=tiny_config(shipped.config, 2))


@pytest.fixture(scope="module")
def source(simulator: Simulator, settings: DiagnosisSettings) -> DataSource:
    return data_source(simulator, settings)


@pytest.fixture(scope="module")
def study(simulator: Simulator, settings: DiagnosisSettings) -> DiagnosisStudy:
    """Return the tiny study: fitted in seconds, accurate at nothing."""
    return diagnosis_study(simulator, settings)


@pytest.fixture(scope="module")
def diagnoser(study: DiagnosisStudy) -> Diagnoser:
    return study.diagnoser


def a_spec(label: int, child: int) -> SampleSpec:
    """Return the sample of class ``label`` seeded by child ``child`` of seed 7."""
    machine_seed, fault_seed = np.random.SeedSequence(7, spawn_key=(child,)).spawn(2)
    return SampleSpec(label, machine_seed, fault_seed)


def a_machine(source: DataSource, seed: int) -> tuple[MachineState, LocalizationNoise]:
    """Return a machine drawn from the nominal budget, with its noise."""
    sample = draw_error_sample(np.random.default_rng(seed), source.simulator)
    return machine_state(sample, source.budget, tuple(ErrorSource)), sample.noise


# --- The survey -------------------------------------------------------------------


def test_survey_holds_two_misses_per_node_and_one_gap_per_fiducial(
    source: DataSource,
) -> None:
    room = source.simulator.room
    state, noise = a_machine(source, 0)

    survey = node_survey(room, state, noise, 0.1, np.random.default_rng(1))

    assert survey.beam_miss_mm.shape == (len(room.nodes), 2)
    assert survey.laser_miss_mm.shape == (len(room.nodes), 2)
    assert survey.stereo_gap_mm.shape == (len(room.imaging.fiducials_mm),)
    assert len(survey) == len(room.nodes)


def test_features_run_node_by_node_and_end_with_the_stereo_gaps(
    source: DataSource,
) -> None:
    room = source.simulator.room
    state, noise = a_machine(source, 0)
    survey = node_survey(room, state, noise, 0.1, np.random.default_rng(1))
    layout = survey_layout(room)

    features = survey_features(survey)

    assert features.shape == (layout.size,)
    assert layout.size == NODE_FEATURES * len(room.nodes) + len(survey.stereo_gap_mm)
    third = features[layout.node_columns(np.array([3]))]
    assert third.tolist() == [*survey.beam_miss_mm[3], *survey.laser_miss_mm[3]]
    assert features[-len(survey.stereo_gap_mm) :].tolist() == list(survey.stereo_gap_mm)


def test_layout_selects_nodes_in_the_order_asked_with_or_without_the_gaps() -> None:
    layout = FeatureLayout(node_count=5, stereo_count=3)

    assert layout.node_columns(np.array([4, 1])).tolist() == [
        16,
        17,
        18,
        19,
        4,
        5,
        6,
        7,
    ]
    assert layout.columns(np.array([2]), True).tolist() == [8, 9, 10, 11, 20, 21, 22]
    assert layout.columns(np.array([2]), False).tolist() == [8, 9, 10, 11]
    with pytest.raises(ValueError, match="nodes must lie"):
        layout.node_columns(np.array([5]))


def test_measurement_noise_is_added_to_the_misses_alone(source: DataSource) -> None:
    room = source.simulator.room
    state, noise = a_machine(source, 0)
    exact = exact_survey(room, state, noise)
    drawn = np.random.default_rng(1).standard_normal((len(room.nodes), NODE_FEATURES))

    survey = node_survey(room, state, noise, 0.25, np.random.default_rng(1))

    added = np.hstack([survey.beam_miss_mm, survey.laser_miss_mm]) - np.hstack(
        [exact.beam_miss_mm, exact.laser_miss_mm]
    )
    assert np.allclose(added, 0.25 * drawn, rtol=0.0, atol=ROUND_OFF)
    assert np.array_equal(survey.stereo_gap_mm, exact.stereo_gap_mm)


@pytest.mark.parametrize(
    "key",
    [
        "tool_offset",
        "tool_tilt",
        "imager_shift_one",
        "imager_tilt_both",
        "registration_noise",
        "registration_bias",
    ],
)
def test_laser_block_is_blind_to_tool_and_imaging_faults(
    source: DataSource, key: str
) -> None:
    room = source.simulator.room
    state, noise = a_machine(source, 0)
    fault = next(fault for fault in source.faults if fault.key == key)
    faulted = apply(fault, state, fault.max_magnitude, np.random.default_rng(2))

    before = exact_survey(room, state, noise)
    after = exact_survey(room, faulted, noise)

    assert np.array_equal(after.laser_miss_mm, before.laser_miss_mm)
    assert np.max(np.abs(after.beam_miss_mm - before.beam_miss_mm)) > 0.1


def test_laser_block_sees_an_encoder_offset(source: DataSource) -> None:
    room = source.simulator.room
    state, noise = a_machine(source, 0)
    fault = source.faults[1]
    faulted = apply(fault, state, fault.max_magnitude, np.random.default_rng(2))

    change = exact_survey(room, faulted, noise).laser_miss_mm - (
        exact_survey(room, state, noise).laser_miss_mm
    )

    assert np.max(np.abs(change)) > 0.5


def test_stereo_gap_opens_for_one_camera_and_not_for_a_registration_bias(
    source: DataSource,
) -> None:
    simulator = source.simulator
    model = simulator.room.imaging
    perfect = MachineState.nominal(len(model.cameras))
    noise = simulator.draw_noise(np.random.default_rng(0))
    faults = {fault.key: fault for fault in source.faults}
    rng = np.random.default_rng(3)
    one = apply(faults["imager_shift_one"], perfect, 3.0, rng)
    bias = apply(faults["registration_bias"], perfect, 2.0, rng)

    assert np.allclose(
        stereo_gap_mm(model, perfect.imaging, noise), 0.0, rtol=0.0, atol=1e-9
    )
    assert np.allclose(
        stereo_gap_mm(model, bias.imaging, noise), 0.0, rtol=0.0, atol=1e-9
    )
    assert np.max(np.abs(stereo_gap_mm(model, one.imaging, noise))) > 0.1


# --- The data sets ----------------------------------------------------------------


def test_classes_are_no_fault_then_the_catalogue_in_order(source: DataSource) -> None:
    assert len(source.class_keys) == CLASS_COUNT
    assert source.class_keys[0] == NO_FAULT_KEY
    assert source.class_keys[1] == "encoder_offset_joint_1"
    assert source.class_keys[-1] == "registration_bias"
    assert source.class_labels[0] == "no fault"
    assert source.class_sources[0] is None
    assert source.class_sources[-1] is ErrorSource.REGISTRATION_NOISE


@pytest.mark.parametrize("label", [1, 8, 11, 13, 16, 17])
def test_fault_of_magnitude_zero_gives_the_survey_of_no_fault(
    source: DataSource, label: int
) -> None:
    rng = np.random.default_rng(5)

    faulted = sample_survey(source, a_spec(label, 0), 0.0, rng)
    clean = sample_survey(source, a_spec(0, 0), 0.0, rng)
    real = sample_survey(source, a_spec(label, 0), 1.0, rng)

    assert np.array_equal(survey_features(faulted), survey_features(clean))
    assert not np.array_equal(survey_features(real), survey_features(clean))


def test_data_set_is_the_same_when_drawn_again_and_on_two_workers(
    source: DataSource,
) -> None:
    seed = set_seeds(11)[0]

    first = generate_set(source, seed, 1, IN_PROCESS)
    again = generate_set(source, set_seeds(11)[0], 1, RunSettings(1, 5))
    parallel = generate_set(source, set_seeds(11)[0], 1, RunSettings(2, 7))

    assert first.features_mm.shape == (CLASS_COUNT, source.layout.size)
    assert np.array_equal(first.features_mm, again.features_mm)
    assert np.array_equal(first.features_mm, parallel.features_mm)
    assert np.array_equal(first.fractions, parallel.fractions)
    assert first.labels.tolist() == list(range(CLASS_COUNT))


def test_fault_sizes_lie_between_the_lower_fraction_and_one(
    source: DataSource,
) -> None:
    data = generate_set(source, set_seeds(11)[1], 2, IN_PROCESS)

    faulted = data.labels != 0
    assert np.all(data.fractions[~faulted] == 0.0)
    assert np.all(data.fractions[faulted] >= source.lower_fraction)
    assert np.all(data.fractions[faulted] <= 1.0)
    assert len(np.unique(data.fractions[faulted])) == int(np.sum(faulted))


def test_three_sets_come_from_different_seed_children_and_share_no_row(
    source: DataSource, settings: DiagnosisSettings
) -> None:
    sizes = settings.config.data.full
    splits = generate_splits(source, 11, sizes, IN_PROCESS)
    sets = (splits.train, splits.validation, splits.test)

    for child, data in enumerate(sets):
        assert {key[0] for key in data.spawn_keys} == {child}
        assert len(set(data.spawn_keys)) == len(data)
    rows = [{row.tobytes() for row in data.features_mm} for data in sets]
    assert rows[0].isdisjoint(rows[1])
    assert rows[0].isdisjoint(rows[2])
    assert rows[1].isdisjoint(rows[2])
    values = [set(data.features_mm.reshape(-1).tolist()) for data in sets]
    assert values[0].isdisjoint(values[2])
    assert values[1].isdisjoint(values[2])


def test_smaller_set_is_the_beginning_of_a_larger_one(source: DataSource) -> None:
    small = generate_set(source, set_seeds(11)[0], 1, IN_PROCESS)
    large = generate_set(source, set_seeds(11)[0], 2, IN_PROCESS)

    assert np.array_equal(large.features_mm[:CLASS_COUNT], small.features_mm)


# --- The model --------------------------------------------------------------------


def a_training_set(source: DataSource, settings: DiagnosisSettings) -> TrainingData:
    train = generate_set(source, set_seeds(11)[0], 3, IN_PROCESS)
    return TrainingData(train, settings.config.model, CLASS_COUNT)


@pytest.mark.parametrize("kind", list(ModelKind))
def test_scaler_is_fitted_on_the_training_rows_alone(
    source: DataSource, settings: DiagnosisSettings, kind: ModelKind
) -> None:
    data = a_training_set(source, settings)
    columns = shipped_columns(source, settings.config)
    task = FitTask(kind, columns, settings.config.model.candidates[0])

    model = fit_model(data, task)

    # The scaler is the step before the classifier; the regression on
    # absolute values gives it every number followed by its absolute value.
    scaler = model.pipeline.steps[-2][1]
    expected = data.train.features_mm[:, columns].mean(axis=0)
    assert np.allclose(scaler.mean_[: len(columns)], expected, rtol=0.0, atol=ROUND_OFF)
    assert scaler.n_samples_seen_ == len(data.train)


def test_regression_on_absolute_values_reads_each_number_and_its_size(
    source: DataSource, settings: DiagnosisSettings
) -> None:
    rows = np.array([[1.5, -2.0, 0.0], [-0.5, 4.0, -3.0]])
    data = a_training_set(source, settings)
    columns = shipped_columns(source, settings.config)
    candidate = settings.config.model.candidates[0]

    doubled = with_absolute_values(rows)
    model = fit_model(data, FitTask(ModelKind.LOGISTIC_ABSOLUTE, columns, candidate))
    linear = fit_model(data, FitTask(ModelKind.LOGISTIC, columns, candidate))

    assert doubled.tolist() == [
        [1.5, -2.0, 0.0, 1.5, 2.0, 0.0],
        [-0.5, 4.0, -3.0, 0.5, 4.0, 3.0],
    ]
    scaler = model.pipeline.steps[-2][1]
    sizes = np.abs(data.train.features_mm[:, columns]).mean(axis=0)
    assert np.allclose(scaler.mean_[len(columns) :], sizes, rtol=0.0, atol=ROUND_OFF)
    assert model.pipeline.steps[-1][1].coef_.shape == (CLASS_COUNT, 2 * len(columns))
    assert linear.pipeline.steps[-1][1].coef_.shape == (CLASS_COUNT, len(columns))
    table = predict_probabilities(model, data.train.features_mm)
    assert np.allclose(table.sum(axis=1), 1.0, rtol=0.0, atol=1e-9)


def test_fitted_model_does_not_depend_on_the_test_set(
    simulator: Simulator, settings: DiagnosisSettings, study: DiagnosisStudy
) -> None:
    other = replace(settings, config=tiny_config(settings.config, 3))

    changed = diagnosis_study(simulator, other)

    assert changed.set_sizes[2] != study.set_sizes[2]
    assert changed.set_sizes[:2] == study.set_sizes[:2]
    mine, theirs = study.diagnoser, changed.diagnoser
    assert np.array_equal(
        mine.pipeline.steps[0][1].mean_, theirs.pipeline.steps[0][1].mean_
    )
    for own, their in zip(
        mine.pipeline.steps[1][1].coefs_,
        theirs.pipeline.steps[1][1].coefs_,
        strict=True,
    ):
        assert np.array_equal(own, their)
    assert mine.groups == theirs.groups
    assert mine.threshold == theirs.threshold
    assert changed.selection == study.selection
    assert changed.ranked_nodes == study.ranked_nodes
    assert changed.abstention.threshold == theirs.threshold


def test_groups_and_threshold_of_the_diagnoser_come_from_the_validation_set(
    source: DataSource, settings: DiagnosisSettings, diagnoser: Diagnoser
) -> None:
    config = settings.config
    validation = generate_set(
        source,
        set_seeds(config.seed)[1],
        config.data.full.validation_per_class,
        IN_PROCESS,
    )
    probabilities = predict_probabilities(diagnoser.model, validation.features_mm)
    predicted = np.argmax(probabilities, axis=1)
    rates = row_rates(confusion_counts(validation.labels, predicted, CLASS_COUNT))
    groups = merge_groups(rates, config.evaluation.group_confusion_level)
    of_class = group_index(groups)

    threshold = abstention_threshold(
        top_group_confidence(probabilities, groups),
        of_class[predicted] == of_class[validation.labels],
        config.evaluation.abstention_target_accuracy,
    )

    assert diagnoser.groups == groups
    assert diagnoser.threshold == threshold
    rebuilt = diagnoser_from_model(diagnoser.model, source, validation, config)
    assert rebuilt.threshold == threshold


def test_predicted_probabilities_cover_every_class_and_sum_to_one(
    source: DataSource, diagnoser: Diagnoser
) -> None:
    data = generate_set(source, set_seeds(3)[2], 1, IN_PROCESS)

    table = predict_probabilities(diagnoser.model, data.features_mm)

    assert table.shape == (len(data), CLASS_COUNT)
    assert np.allclose(table.sum(axis=1), 1.0, rtol=0.0, atol=1e-9)
    assert np.all(table >= 0.0)


def test_diagnose_ranks_every_class_and_names_the_group_of_the_first(
    source: DataSource, diagnoser: Diagnoser
) -> None:
    data = generate_set(source, set_seeds(3)[2], 1, IN_PROCESS)
    features = data.features_mm[4]
    table = predict_probabilities(diagnoser.model, features[None, :])[0]

    answer = diagnose(diagnoser, features)

    assert sorted(answer.keys) == sorted(diagnoser.class_keys)
    assert sum(answer.probabilities) == pytest.approx(1.0, rel=0.0, abs=1e-9)
    assert list(answer.probabilities) == sorted(answer.probabilities, reverse=True)
    top = int(np.argmax(table))
    assert answer.keys[0] == diagnoser.class_keys[top]
    assert answer.labels[0] == diagnoser.class_labels[top]
    assert answer.keys[0] in answer.group
    members = [diagnoser.class_keys.index(key) for key in answer.group]
    assert answer.group_probability == pytest.approx(
        table[members].sum(), rel=0.0, abs=1e-9
    )
    assert answer.abstains == (answer.group_probability < diagnoser.threshold)


def test_diagnose_abstains_below_its_threshold_and_answers_at_it(
    source: DataSource, diagnoser: Diagnoser
) -> None:
    features = generate_set(source, set_seeds(3)[2], 1, IN_PROCESS).features_mm[4]
    confidence = diagnose(diagnoser, features).group_probability

    strict = replace(diagnoser, threshold=float(np.nextafter(confidence, 2.0)))
    lenient = replace(diagnoser, threshold=confidence)

    assert diagnose(strict, features).abstains
    assert not diagnose(lenient, features).abstains


def test_diagnose_rejects_a_table_of_features(diagnoser: Diagnoser) -> None:
    with pytest.raises(ValueError, match="expected one vector"):
        diagnose(diagnoser, np.zeros((2, 4)))


def test_train_diagnoser_fits_the_selected_network_on_the_interactive_sizes(
    simulator: Simulator, settings: DiagnosisSettings, diagnoser: Diagnoser
) -> None:
    trained = train_diagnoser(simulator, settings)

    assert trained.class_keys == diagnoser.class_keys
    assert trained.pipeline.steps[1][1].hidden_layer_sizes == (12,)
    for own, their in zip(
        trained.pipeline.steps[1][1].coefs_,
        diagnoser.pipeline.steps[1][1].coefs_,
        strict=True,
    ):
        assert np.array_equal(own, their)
    assert trained.threshold == diagnoser.threshold
    assert iteration_count(trained.model) == trained.pipeline.steps[1][1].n_iter_
    assert 1 <= iteration_count(trained.model) <= settings.config.model.max_iter


# --- The metrics ------------------------------------------------------------------


def test_wilson_interval_matches_hand_values() -> None:
    # z = 1.959964: for 8 of 10 the centre is (0.8 + z^2/20) / (1 + z^2/10).
    assert wilson_interval(8, 10, 0.95) == pytest.approx((0.4902, 0.9433), abs=5e-5)
    assert wilson_interval(0, 10, 0.95) == pytest.approx((0.0, 0.2775), abs=5e-5)
    assert wilson_interval(10, 10, 0.95) == pytest.approx((0.7225, 1.0), abs=5e-5)
    assert wilson_interval(0, 10, 0.95)[0] == 0.0
    assert wilson_interval(10, 10, 0.95)[1] == 1.0


def test_wilson_interval_rejects_impossible_counts() -> None:
    with pytest.raises(ValueError, match="successes"):
        wilson_interval(3, 2, 0.95)
    with pytest.raises(ValueError, match="successes"):
        wilson_interval(0, 0, 0.95)


TRUE = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2])
CALLED = np.array([0, 0, 1, 1, 0, 1, 1, 0, 2, 0])


def test_confusion_matrix_counts_true_rows_and_called_columns() -> None:
    counts = confusion_counts(TRUE, CALLED, 3)

    assert counts.tolist() == [[2, 2, 0], [2, 2, 0], [1, 0, 1]]
    assert row_rates(counts).tolist() == [
        [0.5, 0.5, 0.0],
        [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.5],
    ]
    assert balanced_accuracy(counts) == pytest.approx(0.5, rel=0.0, abs=ROUND_OFF)
    assert [value.successes for value in recalls(counts, 0.95)] == [2, 2, 1]
    assert [value.total for value in recalls(counts, 0.95)] == [4, 4, 2]
    assert [value.total for value in precisions(counts, 0.95)] == [5, 4, 1]
    assert precisions(counts, 0.95)[2].value == 1.0


def test_classes_mistaken_for_each_other_are_merged_and_rare_errors_are_not() -> None:
    rates = np.array(
        [
            [0.9, 0.0, 0.0, 0.1, 0.0],
            [0.2, 0.6, 0.2, 0.0, 0.0],
            [0.0, 0.3, 0.4, 0.0, 0.3],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.2, 0.0, 0.8],
        ]
    )

    groups = merge_groups(rates, 0.15)

    # Pairs (1, 2) and (2, 4) each exchange a quarter of their samples; pair
    # (0, 1) exchanges a tenth and pair (0, 3) a twentieth.
    assert groups == ((0,), (1, 2, 4), (3,))
    assert group_index(groups).tolist() == [0, 1, 1, 2, 1]
    assert merge_groups(rates, 0.3) == ((0,), (1,), (2,), (3,), (4,))


def test_two_classes_both_called_by_the_name_of_one_are_merged() -> None:
    rates = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

    assert merge_groups(rates, 0.15) == ((0, 1), (2,))


def test_group_rule_reports_the_pairs_inside_and_the_largest_across_groups() -> None:
    rates = np.array(
        [
            [0.9, 0.0, 0.0, 0.1],
            [0.2, 0.5, 0.3, 0.0],
            [0.0, 0.4, 0.6, 0.0],
            [0.06, 0.0, 0.0, 0.94],
        ]
    )
    groups = ((0,), (1, 2), (3,))

    rule = group_rule(rates, groups)

    assert mutual_confusion(rates)[1, 2] == pytest.approx(0.35, rel=0.0, abs=ROUND_OFF)
    assert [(pair.first, pair.second) for pair in rule.grouped] == [(1, 2)]
    assert (rule.grouped[0].forward, rule.grouped[0].backward) == (0.3, 0.4)
    assert rule.grouped[0].mean == pytest.approx(0.35, rel=0.0, abs=ROUND_OFF)
    # Across groups, classes 0 and 1 exchange 0.0 and 0.2 and classes 0 and 3
    # exchange 0.1 and 0.06: the first pair has the larger mean and holds
    # the largest single rate.
    assert rule.largest_other is not None
    assert (rule.largest_other.first, rule.largest_other.second) == (0, 1)
    assert rule.largest_other.mean == pytest.approx(0.1, rel=0.0, abs=ROUND_OFF)
    assert rule.largest_other_rate == 0.2


def test_group_rule_of_one_group_of_every_class_has_no_pair_across() -> None:
    rule = group_rule(np.array([[0.5, 0.5], [0.5, 0.5]]), ((0, 1),))

    assert len(rule.grouped) == 1
    assert rule.largest_other is None
    assert rule.largest_other_rate == 0.0


def test_right_member_counts_only_the_samples_called_a_class_of_the_group() -> None:
    labels = np.array([1, 1, 1, 2, 2, 2, 0, 3])
    called = np.array([1, 2, 0, 2, 2, 1, 1, 3])

    # Of the six samples of classes 1 and 2, five are called 1 or 2; three of
    # those by their own name. The sample of class 0 called 1 does not count.
    assert within_group(labels, called, (1, 2)).tolist() == [
        True,
        False,
        True,
        True,
        False,
    ]
    assert within_group(labels, called, (3,)).tolist() == [True]


def test_model_answers_count_the_answers_of_a_hand_example(
    diagnoser: Diagnoser,
) -> None:
    grouped = replace(diagnoser, groups=((0,), (1, 2), *((k,) for k in range(3, 18))))
    strict = replace(grouped, threshold=0.75)
    labels = np.array([0, 0, 1, 1, 2, 2, 3])
    table = np.zeros((7, CLASS_COUNT))
    # Per sample: the class called and its probability, then a second class.
    calls = [(0, 0.9, 3), (1, 0.6, 2), (1, 0.5, 2), (2, 0.7, 1), (2, 0.8, 0)]
    calls += [(0, 0.8, 2), (0, 0.7, 3)]
    for row, (first, share, second) in enumerate(calls):
        table[row, first] = share
        table[row, second] = 1.0 - share

    answers = model_answers(strict, labels, table, 0.95)

    # Called: 0, 1, 1, 2, 2, 0, 0. Group confidences: 0.9, 1.0, 1.0, 1.0, 0.8,
    # 0.8 and 0.7, so only the last sample is not answered.
    assert (answers.accuracy.successes, answers.accuracy.total) == (3, 7)
    assert (answers.group_accuracy.successes, answers.group_accuracy.total) == (4, 7)
    assert answers.abstention.threshold == 0.75
    assert (
        answers.abstention.answered.successes,
        answers.abstention.answered.total,
    ) == (
        6,
        7,
    )
    assert (
        answers.abstention.accuracy.successes,
        answers.abstention.accuracy.total,
    ) == (
        4,
        6,
    )
    unanswered = [(value.successes, value.total) for value in answers.unanswered]
    assert unanswered[:4] == [(0, 2), (0, 2), (0, 2), (1, 1)]
    assert unanswered[4:] == [(0, 0)] * (CLASS_COUNT - 4)
    assert (answers.no_fault_calls.successes, answers.no_fault_calls.total) == (1, 3)
    assert (answers.no_fault_answers.successes, answers.no_fault_answers.total) == (
        1,
        2,
    )
    assert [(value.successes, value.total) for value in answers.right_member] == [
        (2, 3)
    ]
    assert answers.epochs == iteration_count(diagnoser.model)


def test_group_confidence_sums_the_group_of_the_most_probable_class() -> None:
    table = np.array([[0.1, 0.4, 0.3, 0.2], [0.6, 0.1, 0.1, 0.2]])

    confidence = top_group_confidence(table, ((0,), (1, 2), (3,)))

    assert np.allclose(confidence, [0.7, 0.6], rtol=0.0, atol=ROUND_OFF)


def test_top_two_counts_the_second_most_probable_class() -> None:
    table = np.array([[0.5, 0.3, 0.2], [0.5, 0.3, 0.2], [0.5, 0.3, 0.2]])

    assert top_two_correct(table, np.array([0, 1, 2])).tolist() == [True, True, False]


def test_abstention_threshold_is_the_smallest_that_reaches_the_target() -> None:
    confidence = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    correct = np.array([True, True, False, True, False])

    # Answering down to 0.6 gives 3 of 4; down to 0.8 gives 2 of 2.
    assert abstention_threshold(confidence, correct, 0.75) == 0.6
    assert abstention_threshold(confidence, correct, 0.9) == 0.8
    assert abstention_threshold(confidence, ~correct, 0.9) == 1.0


def test_calibration_error_is_the_weighted_gap_of_the_bins() -> None:
    confidence = np.array([0.95, 0.95, 0.95, 0.95, 0.55, 0.55])
    correct = np.array([True, True, True, False, True, False])

    result = calibration(confidence, correct, 10)

    # Bin 9: confidence 0.95, accuracy 0.75; bin 5: 0.55 against 0.5.
    assert result.counts.tolist() == [0, 0, 0, 0, 0, 2, 0, 0, 0, 4]
    assert result.accuracy[9] == pytest.approx(0.75, rel=0.0, abs=ROUND_OFF)
    assert result.expected_error == pytest.approx(
        (4 * 0.2 + 2 * 0.05) / 6, rel=0.0, abs=ROUND_OFF
    )


def test_accuracy_by_fault_size_puts_each_sample_in_its_bin() -> None:
    fractions = np.array([0.2, 0.3, 0.4, 0.59, 0.6, 1.0])
    correct = np.array([False, False, True, True, True, False])

    bins = accuracy_by_fraction(correct, fractions, (0.2, 0.4, 0.6, 1.0), 0.95)

    assert [(value.successes, value.total) for value in bins] == [
        (0, 2),
        (2, 2),
        (1, 2),
    ]


# --- The nodes --------------------------------------------------------------------


def test_farthest_point_order_spreads_the_nodes_of_a_hand_example() -> None:
    angles = np.deg2rad([0.0, 10.0, 90.0, 180.0, 135.0])
    directions = np.stack([np.cos(angles), np.sin(angles), np.zeros(5)], axis=1)

    # From node 0 the farthest is at 180 degrees, then the one at 90; the node
    # at 135 is then 45 degrees from its nearest neighbour, the one at 10
    # only 10.
    assert farthest_point_order(directions) == (0, 3, 2, 4, 1)


def test_farthest_point_order_gives_a_tie_to_the_lower_index() -> None:
    directions = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0]])

    assert farthest_point_order(directions) == (0, 1, 2)


def test_permutation_ranking_is_deterministic_and_ranks_every_node(
    source: DataSource, diagnoser: Diagnoser
) -> None:
    data = generate_set(source, set_seeds(3)[1], 2, IN_PROCESS)

    first = node_importances(diagnoser.model, data, source.layout, study_generator(5))
    again = node_importances(diagnoser.model, data, source.layout, study_generator(5))

    assert np.array_equal(first, again)
    order = importance_order(first)
    assert sorted(order) == list(range(source.layout.node_count))
    assert first[order[0]] == np.max(first)
    assert importance_order(np.array([0.1, 0.3, 0.3, 0.0])) == (1, 2, 0, 3)


def test_shuffling_a_node_the_model_does_not_read_costs_nothing(
    source: DataSource, settings: DiagnosisSettings
) -> None:
    data = a_training_set(source, settings)
    columns = source.layout.columns(np.array([0, 1]), False)
    task = FitTask(ModelKind.LOGISTIC, columns, settings.config.model.candidates[0])
    model = fit_model(data, task)

    drops = node_importances(model, data.train, source.layout, study_generator(5))

    assert np.all(drops[2:] == 0.0)


def test_random_nodes_are_different_sorted_and_follow_the_generator() -> None:
    chosen = random_nodes(20, 6, np.random.default_rng(1))

    assert len(set(chosen)) == 6
    assert list(chosen) == sorted(chosen)
    assert chosen == random_nodes(20, 6, np.random.default_rng(1))
    assert chosen != random_nodes(20, 6, np.random.default_rng(2))


# --- The signatures ---------------------------------------------------------------


def test_registration_bias_and_a_shift_of_both_imagers_have_the_same_signatures(
    source: DataSource,
) -> None:
    keys = source.class_keys
    rng = np.random.default_rng(4)
    bias = fault_signatures(source, keys.index("registration_bias"), 6, rng)
    both = fault_signatures(source, keys.index("imager_shift_both"), 6, rng)
    joint = fault_signatures(source, keys.index("encoder_offset_joint_2"), 6, rng)

    fit = signature_fit(both, bias)
    other = signature_fit(joint, bias)

    assert fit.signature_mm > 0.5
    assert fit.residual_mm < MISS_ROUND_OFF_MM
    assert fit.relative == fit.residual_mm / fit.signature_mm
    assert other.residual_mm > 0.5


def test_signature_fit_states_the_directions_it_used_and_its_largest_weight() -> None:
    basis = np.array([[1.0, 0.0, 0.0], [0.0, 1e-6, 0.0]])
    target = np.array([[2.0, 3e-3, 0.0], [0.0, 0.0, 1.0]])

    fit = signature_fit(target, basis)
    none = signature_fit(target, np.zeros((2, 3)))

    # The first target is twice the first basis row and 3000 times the weak
    # second one; the second target is out of reach of the basis.
    assert fit.singular_values == pytest.approx((1.0, 1e-6), rel=0.0, abs=ROUND_OFF)
    assert fit.largest_weight == pytest.approx(3000.0, rel=0.0, abs=1e-6)
    assert fit.residual_mm == pytest.approx(np.sqrt(1.0 / 6.0), rel=0.0, abs=1e-9)
    assert none.singular_values == ()
    assert none.largest_weight == 0.0
    assert none.residual_mm == none.signature_mm
    assert signature_fit(np.zeros((1, 3)), basis).relative == np.inf


def test_controls_are_pairs_across_groups_fitted_as_closely_as_a_grouped_pair(
    study: DiagnosisStudy,
) -> None:
    of_class = group_index(study.diagnoser.groups)
    within = [pair.fit.relative for pair in study.equivalences]

    for pair in study.equivalences:
        assert of_class[pair.target] == of_class[pair.basis]
    for pair in study.controls:
        assert of_class[pair.target] != of_class[pair.basis]
        assert pair.fit.relative <= max(within)
    order = [(pair.target, pair.basis) for pair in study.controls]
    assert order == sorted(order)
    assert within or not study.controls


# --- The gap probe ----------------------------------------------------------------


def a_gap_set(patterns: dict[int, tuple[float, ...]], per_class: int) -> DataSet:
    """Return surveys of two nodes whose four stereo gaps follow ``patterns``.

    Every class has its own pattern of gaps, in mm; each survey adds an
    offset of its own to all four gaps, and its node numbers are zero.
    """
    layout = FeatureLayout(2, 4)
    labels = np.repeat(sorted(patterns), per_class)
    rows = np.zeros((len(labels), layout.size))
    offsets = np.linspace(-5.0, 5.0, len(labels))
    for row, label in enumerate(labels):
        rows[row, -4:] = np.array(patterns[int(label)]) + offsets[row]
    keys = tuple((0, row, 0) for row in range(len(labels)))
    return DataSet(rows, labels, np.zeros(len(labels)), keys)


def test_gap_pattern_is_the_gaps_less_their_mean() -> None:
    layout = FeatureLayout(2, 4)
    rows = np.zeros((1, layout.size))
    rows[0, :8] = 7.0
    rows[0, 8:] = [1.0, 2.0, 3.0, 6.0]

    assert gap_pattern(rows, layout).tolist() == [[-2.0, -1.0, 0.0, 3.0]]


def test_gap_probe_names_classes_whose_gap_patterns_differ() -> None:
    patterns = {
        1: (0.3, -0.3, 0.3, -0.3),
        2: (-0.3, 0.3, -0.3, 0.3),
        3: (0.0, 0.0, 0.0, 0.0),
    }
    train, test = a_gap_set(patterns, 40), a_gap_set(patterns, 10)
    table = np.zeros((len(test), 4))
    # The network finds class 2 the more probable of the two for every survey.
    table[:, 1], table[:, 2], table[:, 3] = 0.2, 0.3, 0.5

    probe = group_probe((train, test), (1, 2), FeatureLayout(2, 4), table, (0, 0.95))

    assert probe.group == (1, 2)
    assert (probe.probe.successes, probe.probe.total) == (20, 20)
    assert (probe.network.successes, probe.network.total) == (10, 20)


def test_study_probes_every_group_of_several_classes(study: DiagnosisStudy) -> None:
    several = [group for group in study.diagnoser.groups if len(group) > 1]

    assert [probe.group for probe in study.probes] == several
    for probe in study.probes:
        total = 2 * len(probe.group)
        assert probe.probe.total == probe.network.total == total


def test_no_fault_has_a_signature_of_zero(source: DataSource) -> None:
    rows = fault_signatures(source, 0, 2, np.random.default_rng(4))

    assert np.allclose(rows, 0.0, rtol=0.0, atol=MISS_ROUND_OFF_MM)


# --- The study --------------------------------------------------------------------


def test_study_reports_the_sizes_and_one_value_per_class_bin_and_node_count(
    study: DiagnosisStudy, settings: DiagnosisSettings
) -> None:
    evaluation = settings.config.evaluation
    node_count = study.node_curve.node_counts[-1]

    assert study.set_sizes == (6 * CLASS_COUNT, 3 * CLASS_COUNT, 2 * CLASS_COUNT)
    assert study.confusion.shape == (CLASS_COUNT, CLASS_COUNT)
    assert study.confusion.sum() == study.set_sizes[2]
    assert np.all(study.confusion.sum(axis=1) == 2)
    assert len(study.recall) == len(study.precision) == CLASS_COUNT
    assert len(study.selection.candidates) == 2
    assert len(study.by_fraction) == len(evaluation.fraction_bin_edges) - 1
    assert sum(value.total for value in study.by_fraction) == 2 * (CLASS_COUNT - 1)
    assert study.node_curve.node_counts == (2, 5, node_count)
    assert study.node_curve.chance == pytest.approx(1 / CLASS_COUNT, abs=ROUND_OFF)
    assert sorted(study.ranked_nodes) == list(range(node_count))


def test_study_scores_agree_with_its_confusion_matrix(
    study: DiagnosisStudy, settings: DiagnosisSettings
) -> None:
    accuracy = study.scores.network.accuracy

    assert accuracy.successes == np.trace(study.confusion)
    assert accuracy.total == study.set_sizes[2]
    assert study.node_curve.even[-1] == accuracy
    assert study.node_curve.ranked[-1] == accuracy
    assert study.node_curve.random[-1] == accuracy
    assert study.group_accuracy.successes >= accuracy.successes
    assert study.scores.majority.accuracy.value == pytest.approx(1 / CLASS_COUNT)
    assert study.scores.network.top_two.successes >= accuracy.successes
    assert study.abstention.answered.total == study.set_sizes[2]
    assert study.abstention.accuracy.total == study.abstention.answered.successes
    assert study.scores.logistic_absolute.accuracy.total == study.set_sizes[2]
    limit = settings.config.model.logistic_max_iter
    assert all(1 <= count <= limit for count in study.logistic_iterations)


def answer_counts(answers: ModelAnswers) -> list[tuple[int, int]]:
    """Return the two counts of every proportion of ``answers``.

    The last is that of the 'no fault' calls. Counts are compared because a
    proportion without a trial has an interval that is not a number, which
    never equals itself.
    """
    shares = [
        answers.accuracy,
        answers.group_accuracy,
        answers.abstention.answered,
        answers.abstention.accuracy,
        *answers.unanswered,
        *answers.right_member,
        answers.no_fault_answers,
        answers.no_fault_calls,
    ]
    return [(value.successes, value.total) for value in shares]


def test_answers_of_the_study_agree_with_its_other_numbers(
    study: DiagnosisStudy,
) -> None:
    answers = study.answers

    assert answers.accuracy == study.scores.network.accuracy
    assert answers.group_accuracy == study.group_accuracy
    assert answers.abstention == study.abstention
    assert answer_counts(answers)[-1] == (
        study.precision[0].successes,
        study.precision[0].total,
    )
    assert len(answers.unanswered) == CLASS_COUNT
    assert all(value.total == 2 for value in answers.unanswered)
    unanswered = sum(value.successes for value in answers.unanswered)
    assert unanswered == study.set_sizes[2] - study.abstention.answered.successes
    assert study.validation_abstention.threshold == study.abstention.threshold
    assert study.validation_abstention.answered.total == study.set_sizes[1]
    of_class = group_index(study.diagnoser.groups)
    for pair in study.group_rule.grouped:
        assert of_class[pair.first] == of_class[pair.second]


def test_interactive_model_is_the_dashboard_model_scored_on_the_test_set(
    simulator: Simulator, settings: DiagnosisSettings, study: DiagnosisStudy
) -> None:
    # The tiny settings give the interactive model the sizes of the study, so
    # it is the network of the study and must answer its test set alike.
    model = interactive_model(simulator, settings)

    assert isinstance(model, InteractiveModel)
    assert model.set_sizes == study.set_sizes
    assert model.class_keys == study.diagnoser.class_keys
    assert model.groups == study.diagnoser.groups
    assert answer_counts(model.answers) == answer_counts(study.answers)
    assert model.answers.abstention.threshold == study.abstention.threshold
    assert model.answers.epochs == study.answers.epochs
    lines = interactive_summary(model).splitlines()
    assert lines[0] == (
        "interactive model: 108 training and 54 validation samples, scored on "
        "the 36 test samples"
    )
    assert all(line.startswith("interactive model") for line in lines)
    assert sum(", unanswered of " in line for line in lines) == CLASS_COUNT


def test_random_node_draws_bracket_their_mean(study: DiagnosisStudy) -> None:
    curve = study.node_curve

    for mean, low, high in zip(
        curve.random, curve.random_low, curve.random_high, strict=True
    ):
        assert low - 0.5 / mean.total <= mean.value <= high + 0.5 / mean.total


def test_summary_states_the_sizes_the_accuracy_and_every_class(
    study: DiagnosisStudy,
) -> None:
    lines = study_summary(study).splitlines()
    accuracy = study.scores.network.accuracy

    assert lines[0] == "samples: 108 training, 54 validation, 36 test"
    assert f"network: accuracy {100 * accuracy.value:.1f} % [" in "\n".join(lines)
    for key in study.diagnoser.class_keys:
        assert sum(line.startswith(f"{key}: recall") for line in lines) == 1
    assert sum(" nodes: even " in line for line in lines) == 3
    assert sum(line.startswith("fault size bin") for line in lines) == 4
    # The regression on absolute values follows the linear one, and the lines
    # behind the text of the card follow the tables.
    names = [line.split(":")[0] for line in lines]
    linear = names.index("logistic regression")
    assert names[linear + 1] == (
        "logistic regression on the numbers and their absolute values"
    )
    assert sum(line.startswith("network, unanswered of ") for line in lines) == 18
    assert sum(line.startswith("fit of ") for line in lines) == len(study.equivalences)
    assert sum(line.startswith("gap probe within ") for line in lines) == len(
        study.probes
    )
    assert sum(line.startswith("calibration bin ") for line in lines) == int(
        np.count_nonzero(study.calibration.counts)
    )
    assert sum(line.startswith("validation at the threshold") for line in lines) == 1
    assert sum(line.startswith("iterations of the logistic") for line in lines) == 1
    assert sum(line.startswith("called no_fault with a fault") for line in lines) == 1


# --- The configuration ------------------------------------------------------------


def test_shipped_settings_hold_the_documented_sizes(config_dir: Path) -> None:
    config = load_diagnosis_config(config_dir / "diagnosis.yaml")

    assert config.data.lower_fraction == 0.2
    assert config.evaluation.confidence_level == 0.95
    assert config.model.selected < len(config.model.candidates)
    assert config.survey.measurement_noise_mm > 0.0


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("data", "lower_fraction", 0.0),
        ("data", "lower_fraction", 1.0),
        ("model", "selected", 99),
        ("evaluation", "node_counts", [8, 4]),
        ("evaluation", "fraction_bin_edges", [0.2]),
        ("evaluation", "confidence_level", 1.0),
        ("survey", "measurement_noise_mm", -0.1),
    ],
)
def test_invalid_setting_is_rejected(
    config_dir: Path, section: str, field: str, value: object
) -> None:
    raw = load_diagnosis_config(config_dir / "diagnosis.yaml").model_dump()
    raw[section][field] = value

    with pytest.raises(ValidationError):
        DiagnosisConfig.model_validate(raw)


def test_data_set_rejects_arrays_of_different_lengths() -> None:
    with pytest.raises(ValueError, match="one entry per sample"):
        DataSet(np.zeros((2, 3)), np.array([0]), np.zeros(2), ((0,), (1,)))
