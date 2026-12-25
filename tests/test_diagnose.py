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
    merge_groups,
    precisions,
    recalls,
    row_rates,
    top_group_confidence,
    top_two_correct,
    wilson_interval,
)
from radotester.diagnose.model import (
    Diagnoser,
    FitTask,
    ModelKind,
    TrainingData,
    diagnose,
    diagnoser_from_model,
    fit_model,
    predict_probabilities,
    shipped_columns,
    train_diagnoser,
)
from radotester.diagnose.nodes import (
    farthest_point_order,
    importance_order,
    node_importances,
    random_nodes,
)
from radotester.diagnose.report import study_summary
from radotester.diagnose.settings import (
    DiagnosisConfig,
    DiagnosisSettings,
    load_diagnosis_config,
    load_diagnosis_settings,
)
from radotester.diagnose.study import (
    DiagnosisStudy,
    diagnosis_study,
    fault_signatures,
    signature_residual,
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

    scaler = model.pipeline.steps[0][1]
    expected = data.train.features_mm[:, columns].mean(axis=0)
    assert np.allclose(scaler.mean_, expected, rtol=0.0, atol=ROUND_OFF)
    assert scaler.n_samples_seen_ == len(data.train)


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

    residual_mm, signature_mm = signature_residual(both, bias)
    other_mm, _ = signature_residual(joint, bias)

    assert signature_mm > 0.5
    assert residual_mm < MISS_ROUND_OFF_MM
    assert other_mm > 0.5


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


def test_study_scores_agree_with_its_confusion_matrix(study: DiagnosisStudy) -> None:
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
