"""Labelled surveys for the fault classifier: 'no fault' and one class per fault.

Lengths in mm. A sample is a machine drawn from the nominal error budget, to
which the fault of its class is added at a magnitude drawn uniformly between a
lower fraction and the whole of the fault's largest magnitude of interest, and
the survey of that machine. Class 0 is 'no fault'; class k is fault k - 1 of
the catalogue.

Every sample has two seeds of its own. The first gives the machine, the noise
of its localisations and the measurement noise; the second gives the size of
the fault and the way it occurs. The training, the validation and the test
set are drawn from three different children of one root seed, so they share
no draw.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from radotester.diagnose.settings import DiagnosisSettings, SetSizesConfig
from radotester.diagnose.survey import (
    FeatureLayout,
    IntArray,
    NodeSurvey,
    node_survey,
    survey_features,
    survey_layout,
)
from radotester.errors.faults import Fault, apply, fault_catalogue
from radotester.errors.sources import ErrorSource
from radotester.montecarlo.budget import ErrorBudget, draw_error_sample, machine_state
from radotester.montecarlo.parallel import RunSettings, map_chunks
from radotester.simulation import Simulator
from radotester.transforms import FloatArray, freeze_fields

NO_FAULT_CLASS = 0
NO_FAULT_KEY = "no_fault"
NO_FAULT_LABEL = "no fault"

# Seeds of one sample (machine, fault) and data sets of one study (training,
# validation, test).
SEEDS_PER_SAMPLE = 2
SET_COUNT = 3


@dataclass(frozen=True, eq=False)
class DataSource:
    """What every sample is drawn from.

    Attributes
    ----------
    simulator
        The room and its plan.
    budget
        Standard deviations of the background errors (mm, rad, px).
    faults
        The fault catalogue, in class order.
    measurement_noise_mm
        Standard deviation of the noise on every measured miss component.
    lower_fraction
        Smallest magnitude of a fault, as a fraction of its largest.
    """

    simulator: Simulator
    budget: ErrorBudget
    faults: tuple[Fault, ...]
    measurement_noise_mm: float
    lower_fraction: float

    @property
    def class_keys(self) -> tuple[str, ...]:
        """Short name of every class, 'no fault' first."""
        return (NO_FAULT_KEY, *(fault.key for fault in self.faults))

    @property
    def class_labels(self) -> tuple[str, ...]:
        """Plain-language name of every class, 'no fault' first."""
        return (NO_FAULT_LABEL, *(fault.label for fault in self.faults))

    @property
    def class_sources(self) -> tuple[ErrorSource | None, ...]:
        """Error source of every class; 'no fault' has none."""
        return (None, *(fault.source for fault in self.faults))

    @property
    def layout(self) -> FeatureLayout:
        """Where the numbers of a survey sit in a feature row."""
        return survey_layout(self.simulator.room)


def data_source(simulator: Simulator, settings: DiagnosisSettings) -> DataSource:
    """Return the source of samples that ``settings`` describe for ``simulator``."""
    return DataSource(
        simulator,
        settings.budget,
        fault_catalogue(settings.faults, simulator.room.arm),
        settings.config.survey.measurement_noise_mm,
        settings.config.data.lower_fraction,
    )


@dataclass(frozen=True, eq=False)
class SampleSpec:
    """One sample to draw: its class and its two seeds.

    Attributes
    ----------
    label
        Class of the sample: 0 for 'no fault', k for fault k - 1.
    machine_seed
        Seed of the machine, of its localisation noise and of the
        measurement noise.
    fault_seed
        Seed of the size of the fault and of the way it occurs.
    """

    label: int
    machine_seed: np.random.SeedSequence
    fault_seed: np.random.SeedSequence


def sample_survey(
    source: DataSource, spec: SampleSpec, fraction: float, rng: np.random.Generator
) -> NodeSurvey:
    """Return the survey of the sample ``spec`` with its fault at ``fraction``.

    The machine is drawn from the nominal budget with the generator of
    ``spec.machine_seed``; the fault of the class, at ``fraction`` of its
    largest magnitude, occurs in a way drawn from ``rng``; the measurement
    noise comes from the machine's generator. A fraction of zero therefore
    gives exactly the survey of the 'no fault' class with the same seed.

    Raises
    ------
    ValueError
        As ``radotester.diagnose.survey.node_survey`` states.
    """
    machine_rng = np.random.default_rng(spec.machine_seed)
    sample = draw_error_sample(machine_rng, source.simulator)
    state = machine_state(sample, source.budget, tuple(ErrorSource))
    if spec.label != NO_FAULT_CLASS:
        fault = source.faults[spec.label - 1]
        state = apply(fault, state, fraction * fault.max_magnitude, rng)
    return node_survey(
        source.simulator.room,
        state,
        sample.noise,
        source.measurement_noise_mm,
        machine_rng,
    )


def _rows(source: DataSource, specs: Sequence[SampleSpec]) -> FloatArray:
    """Return the feature row of each sample with its fraction appended, mm.

    Shape (n, n_features + 1). The fraction of a fault is the first number
    drawn from the generator of the fault seed, uniform between the lower
    fraction and one; that of 'no fault' is zero.
    """
    rows = []
    for spec in specs:
        rng = np.random.default_rng(spec.fault_seed)
        drawn = float(rng.uniform(source.lower_fraction, 1.0))
        fraction = drawn if spec.label != NO_FAULT_CLASS else 0.0
        survey = sample_survey(source, spec, fraction, rng)
        rows.append(np.append(survey_features(survey), fraction))
    return np.array(rows)


@dataclass(frozen=True, eq=False)
class DataSet:
    """Labelled surveys.

    Attributes
    ----------
    features_mm
        Feature row of each sample, shape (n, n_features).
    labels
        Class of each sample, shape (n,).
    fractions
        Magnitude of the fault of each sample as a fraction of its largest
        magnitude of interest, zero for 'no fault', shape (n,).
    spawn_keys
        Spawn key of the machine seed of each sample: its place in the tree
        of seeds below the root.
    """

    features_mm: FloatArray
    labels: IntArray
    fractions: FloatArray
    spawn_keys: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        """Freeze the arrays and check that they describe the same samples."""
        freeze_fields(self, {"features_mm": (-1, -1)})
        freeze_fields(self, {"fractions": (len(self.features_mm),)})
        labels = np.array(self.labels, dtype=np.int64)
        if labels.shape != self.fractions.shape or len(self.spawn_keys) != len(labels):
            raise ValueError("labels and spawn_keys must hold one entry per sample")
        labels.setflags(write=False)
        object.__setattr__(self, "labels", labels)

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.labels)


def sample_specs(
    set_seed: np.random.SeedSequence, class_count: int, per_class: int
) -> list[SampleSpec]:
    """Return the samples to draw for one data set, the classes taking turns.

    Sample i has class ``i % class_count`` and the seeds of child i of
    ``set_seed``, so a smaller set is the beginning of a larger one.
    """
    children = set_seed.spawn(class_count * per_class)
    return [
        SampleSpec(index % class_count, *child.spawn(SEEDS_PER_SAMPLE))
        for index, child in enumerate(children)
    ]


def generate_set(
    source: DataSource,
    set_seed: np.random.SeedSequence,
    per_class: int,
    run: RunSettings,
) -> DataSet:
    """Return ``per_class`` samples of every class, drawn below ``set_seed``.

    Each sample depends on its own seeds alone, so the set is the same, bit
    for bit, for any number of workers and any chunk size.

    Raises
    ------
    ValueError
        If a survey cannot be made, as ``sample_survey`` states.
    """
    specs = sample_specs(set_seed, len(source.class_keys), per_class)
    table = np.concatenate(map_chunks(_rows, source, specs, run))
    return DataSet(
        table[:, :-1],
        np.array([spec.label for spec in specs]),
        table[:, -1],
        tuple(tuple(spec.machine_seed.spawn_key) for spec in specs),
    )


@dataclass(frozen=True, eq=False)
class DataSplits:
    """The three data sets of a study, which share no draw."""

    train: DataSet
    validation: DataSet
    test: DataSet


def set_seeds(seed: int) -> list[np.random.SeedSequence]:
    """Return the seeds of the training, validation and test set below ``seed``."""
    return np.random.SeedSequence(seed).spawn(SET_COUNT)


def generate_splits(
    source: DataSource, seed: int, sizes: SetSizesConfig, run: RunSettings
) -> DataSplits:
    """Return the training, validation and test set drawn below the root ``seed``.

    The sets come from children 0, 1 and 2 of the root seed sequence, in
    that order, with the samples per class of ``sizes``.
    """
    train_seed, validation_seed, test_seed = set_seeds(seed)
    return DataSplits(
        generate_set(source, train_seed, sizes.train_per_class, run),
        generate_set(source, validation_seed, sizes.validation_per_class, run),
        generate_set(source, test_seed, sizes.test_per_class, run),
    )
