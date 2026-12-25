"""The coverage analysis from the configuration files to its results.

Detection probabilities, the coverage matrix read from them and the dose
that each fault leads to in the occurrences that pass every test.
"""

from dataclasses import dataclass
from pathlib import Path

from radotester.coverage.config import CoverageRunConfig, load_coverage_config
from radotester.coverage.detection import (
    CoverageStudy,
    DetectionTable,
    coverage_study,
    detection_table,
    fault_magnitudes,
)
from radotester.coverage.dosimetry import SlipThrough, slip_through
from radotester.coverage.matrix import (
    CoverageMatrix,
    coverage_matrix,
    suite_intervals_days,
)
from radotester.errors.faults import Fault, fault_catalogue, load_faults_config
from radotester.montecarlo.budget import error_budget, load_error_budget_config
from radotester.qa.checks import qa_program
from radotester.qa.tolerances import load_qa_config
from radotester.simulation import Simulator

COVERAGE_FILE = "coverage.yaml"
ERRORS_FILE = "errors.yaml"
FAULTS_FILE = "faults.yaml"
QA_FILE = "qa_tolerances.yaml"


def load_coverage_study(simulator: Simulator, config_dir: Path) -> CoverageStudy:
    """Return the study of the whole fault catalogue held in ``config_dir``.

    The directory holds ``errors.yaml`` (the machine every fault is put on),
    ``faults.yaml``, ``qa_tolerances.yaml`` and ``coverage.yaml`` (the root
    seed); ``simulator`` is the one loaded from the same directory.
    """
    program = qa_program(simulator, load_qa_config(config_dir / QA_FILE))
    budget = error_budget(load_error_budget_config(config_dir / ERRORS_FILE))
    faults = fault_catalogue(
        load_faults_config(config_dir / FAULTS_FILE), simulator.room.arm
    )
    seed = load_coverage_config(config_dir / COVERAGE_FILE).run.root_seed
    return coverage_study(program, budget, faults, seed)


@dataclass(frozen=True, eq=False)
class CoverageAnalysis:
    """Results of the coverage analysis of one study.

    Attributes
    ----------
    faults
        The faults studied, in the order of every result below.
    table
        How often every test fails for every fault at every magnitude of its
        grid, and which paired trials pass the whole suite.
    matrix
        Smallest detectable magnitude per fault and test, or the highest
        detection probability where the level is not reached, and time to
        detection in days.
    slip_through
        Effect on the dose of each fault at the largest magnitude that no
        single test detects, in the occurrences that pass all five tests
        and in all occurrences.
    """

    faults: tuple[Fault, ...]
    table: DetectionTable
    matrix: CoverageMatrix
    slip_through: SlipThrough


def coverage_analysis(
    study: CoverageStudy, config: CoverageRunConfig
) -> CoverageAnalysis:
    """Run the coverage analysis of ``study`` with the settings of ``config``.

    The result is the same, bit for bit, for any worker count and chunk size
    of ``config``. The trials are seeded by the root seed that ``study``
    holds.

    Raises
    ------
    ValueError
        If a test fails at the detection level without any fault, or the
        target cannot be localised on a machine without a fault.
    """
    run = config.run_settings()
    level = config.detection_level
    magnitudes = fault_magnitudes(study.faults, config.magnitude_steps)
    table = detection_table(study, magnitudes, config.trial_counts(), run)
    intervals = suite_intervals_days(study.program.config)
    matrix = coverage_matrix(table, intervals, level, config.confidence_level)
    return CoverageAnalysis(
        study.faults, table, matrix, slip_through(study, table, level, run)
    )
