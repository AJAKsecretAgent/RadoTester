"""The five QA tests as functions of the state of the machine, and their suite.

Lengths in mm, angles in rad. Every test is run on a phantom at its planned
pose and is fully determined by its arguments. The tests are models built for
this project; ``configs/qa_tolerances.yaml`` says what each real test is.
"""

from dataclasses import dataclass

import numpy as np

from radotester.delivery import BeamAxis, axis_miss_mm, fixed_beams, tracked_beams
from radotester.dose.e2e import measure_e2e
from radotester.errors.imaging import LocalizationNoise
from radotester.errors.state import MachineState
from radotester.kinematics.forward import forward_kinematics
from radotester.qa.gamma import GammaCriteria, gamma_index, gamma_pass_percent
from radotester.qa.result import QAResult, QATest
from radotester.qa.tolerances import QAConfig
from radotester.simulation import (
    FilmDoses,
    Simulator,
    delivered_films,
    planned_target_pose,
)
from radotester.transforms import FloatArray

# Room axes of docs/frames.md along which the two beams of the real ball-target
# check come in: from the front (vertical, +z) and from the side (lateral, +x).
VERTICAL_AXIS = (0.0, 0.0, 1.0)
LATERAL_AXIS = (1.0, 0.0, 0.0)

MILLIMETRES = "mm"
PER_CENT = "%"


def ball_target_pair(direction: FloatArray, candidate_count: int) -> tuple[int, int]:
    """Return the two nodes that stand in for the beams of the ball-target check.

    The real check uses two dedicated beams at right angles, one from the
    front and one from the side. This model takes the nearest nodes of the
    plan instead: among the ``candidate_count`` nodes whose beams are closest
    to the vertical room axis and the ``candidate_count`` closest to the
    lateral room axis, in either sense, the pair closest to perpendicular.
    Ties go to the node of lower index.

    Parameters
    ----------
    direction
        Unit beam direction of every node in the room frame, shape (n, 3).
    candidate_count
        Number of nodes considered near each axis.

    Returns
    -------
    The index of the node near the vertical axis, then that of the node near
    the lateral axis.

    Raises
    ------
    ValueError
        If no two different nodes can be chosen.
    """
    near_vertical = np.argsort(-np.abs(direction @ VERTICAL_AXIS), kind="stable")
    near_lateral = np.argsort(-np.abs(direction @ LATERAL_AXIS), kind="stable")
    vertical = near_vertical[:candidate_count]
    lateral = near_lateral[:candidate_count]
    cosine = np.abs(direction[vertical] @ direction[lateral].T)
    row, col = np.unravel_index(np.argmin(cosine), cosine.shape)
    pair = int(vertical[row]), int(lateral[col])
    if pair[0] == pair[1]:
        raise ValueError("the plan holds no two nodes with different beam directions")
    return pair


@dataclass(frozen=True, eq=False)
class QAProgram:
    """Everything the QA tests need that stays the same from run to run.

    Attributes
    ----------
    simulator
        The room, the plan and the dose model the tests are run on.
    config
        Tolerances in mm, intervals in days and the settings of each test.
    ball_target_nodes
        The two nodes of the plan used by the ball-target check, as
        ``ball_target_pair`` returns them.
    gamma
        Criteria of the gamma index of the delivery QA.

    Raises
    ------
    ValueError
        If a node named by the program is not a node of the plan.
    """

    simulator: Simulator
    config: QAConfig
    ball_target_nodes: tuple[int, int]
    gamma: GammaCriteria

    def __post_init__(self) -> None:
        """Check the node indices against the plan."""
        node_count = len(self.simulator.room.nodes)
        named = (*self.ball_target_nodes, self.config.laser_coincidence.node)
        if not all(0 <= node < node_count for node in named):
            raise ValueError(
                f"nodes {named} are not all nodes of a plan of {node_count} nodes"
            )


def qa_program(simulator: Simulator, config: QAConfig) -> QAProgram:
    """Return the QA program of ``config`` on the plan of ``simulator``.

    The two nodes of the ball-target check are chosen here, once.

    Raises
    ------
    ValueError
        If the plan holds no two nodes with different beam directions, or the
        node of the laser coincidence test is not a node of the plan.
    """
    pair = ball_target_pair(
        simulator.room.nodes.direction, config.ball_target.candidate_count
    )
    return QAProgram(simulator, config, pair, config.delivery_qa.gamma.criteria())


@dataclass(frozen=True, eq=False)
class SuiteNoise:
    """Noise draws of one run of the suite: two image-guided deliveries.

    Attributes
    ----------
    ball_target
        Draws of the delivery of the ball-target check, one acquisition per
        node of the plan; the check uses those of its two nodes.
    delivery
        Draws of the delivery whose films the end-to-end test and the
        delivery QA both read, one acquisition per node of the plan.
    """

    ball_target: LocalizationNoise
    delivery: LocalizationNoise


def draw_suite_noise(program: QAProgram, rng: np.random.Generator) -> SuiteNoise:
    """Return the noise draws of one run of the suite, taken from ``rng``.

    The draws of the ball-target delivery are taken first, then those of the
    film delivery, each as ``Simulator.draw_noise`` states.
    """
    ball_target = program.simulator.draw_noise(rng)
    return SuiteNoise(ball_target, program.simulator.draw_noise(rng))


def ball_target_offset_mm(
    program: QAProgram, state: MachineState, noise: LocalizationNoise
) -> FloatArray:
    """Return the offset of the two ball-target beams from the target centre.

    The two beams are delivered under image guidance. Each passes the target
    centre at a miss vector across its own axis; the offset is the
    displacement in three dimensions that fits the two miss vectors best in
    the least-squares sense.

    Parameters
    ----------
    program
        The plan and the two nodes of the check.
    state
        How the real machine differs from the nominal one.
    noise
        Unit-variance draws of one delivery, one acquisition per node of the
        plan; those of the two nodes are used.

    Returns
    -------
    The offset in the target frame, shape (3,), mm.

    Raises
    ------
    ValueError
        If ``noise`` does not hold one acquisition per node, or the
        localisation fails.
    """
    T_target_source = tracked_beams(
        program.simulator.room, state, planned_target_pose(), noise
    )[list(program.ball_target_nodes)]
    across = np.swapaxes(T_target_source[:, :3, :2], 1, 2).reshape(-1, 3)
    solution = np.linalg.lstsq(across, axis_miss_mm(T_target_source).ravel())[0]
    offset_mm: FloatArray = np.asarray(solution, dtype=np.float64)
    return offset_mm


def ball_target_check(
    program: QAProgram,
    state: MachineState,
    noise: LocalizationNoise,
    baseline_offset_mm: FloatArray,
) -> QAResult:
    """Return the result of the daily targeting check on a ball target.

    The value is the length in mm of the difference between the offset
    measured now, as ``ball_target_offset_mm`` returns it for the same
    arguments, and ``baseline_offset_mm``: the same measurement in the
    reference state of the machine, target frame, shape (3,), mm.

    Raises
    ------
    ValueError
        As ``ball_target_offset_mm``.
    """
    offset_mm = ball_target_offset_mm(program, state, noise)
    value_mm = float(np.linalg.norm(offset_mm - baseline_offset_mm))
    tolerance_mm = program.config.ball_target.tolerance_mm
    return QAResult(
        QATest.BALL_TARGET,
        value_mm,
        MILLIMETRES,
        tolerance_mm,
        passed=value_mm < tolerance_mm,
    )


def _end_to_end_result(program: QAProgram, delivered: FilmDoses) -> QAResult:
    """Return the end-to-end result read from the films ``delivered``.

    Raises
    ------
    ValueError
        If the delivered dose cannot be read, as ``measure_e2e`` states.
    """
    simulator = program.simulator
    measured = measure_e2e(
        simulator.dose.films,
        simulator.planned_films,
        delivered,
        simulator.dose.metric,
    )
    tolerance_mm = program.config.end_to_end.tolerance_mm
    return QAResult(
        QATest.END_TO_END,
        measured.total_mm,
        MILLIMETRES,
        tolerance_mm,
        passed=measured.total_mm < tolerance_mm,
    )


def _delivery_qa_result(program: QAProgram, delivered: FilmDoses) -> QAResult:
    """Return the delivery QA result of the films ``delivered``.

    Raises
    ------
    ValueError
        If the pixel size of the films is not a whole multiple of the search
        step of the gamma index.
    """
    simulator = program.simulator
    gammas = [
        gamma_index(planned, dose, film.pixel_mm, program.gamma)
        for film, planned, dose in zip(
            simulator.dose.films, simulator.planned_films, delivered, strict=True
        )
    ]
    value_percent = gamma_pass_percent(gammas)
    pass_percent = program.config.delivery_qa.pass_percent
    return QAResult(
        QATest.DELIVERY_QA,
        value_percent,
        PER_CENT,
        pass_percent,
        passed=value_percent > pass_percent,
    )


def end_to_end_check(
    program: QAProgram, state: MachineState, noise: LocalizationNoise
) -> QAResult:
    """Return the result of the static end-to-end test.

    The plan is delivered under image guidance, as
    ``radotester.simulation.simulate_e2e`` does for a phantom at its planned
    pose. The value is the length in mm of the offset of the delivered dose
    from the planned dose, an absolute limit applies to it.

    Parameters
    ----------
    program
        The simulator and the tolerance.
    state
        How the real machine differs from the nominal one.
    noise
        Unit-variance draws of the delivery, one acquisition per node.

    Raises
    ------
    ValueError
        As ``radotester.simulation.simulate_e2e``.
    """
    delivered = delivered_films(program.simulator, state, noise, planned_target_pose())
    return _end_to_end_result(program, delivered)


def delivery_qa_check(
    program: QAProgram, state: MachineState, noise: LocalizationNoise
) -> QAResult:
    """Return the result of the delivery QA of the plan.

    The plan is delivered under image guidance to a phantom at its planned
    pose, and each delivered film is compared with its planned film by the
    gamma index: the planned film is the reference, and the dose criterion
    is a fraction of the planned maximum of that film. The value is the
    percentage of the points above the low-dose threshold, both films
    pooled, whose gamma is at most one; it must exceed the limit.

    Parameters
    ----------
    program
        The simulator, the gamma criteria and the passing rate to exceed.
    state
        How the real machine differs from the nominal one.
    noise
        Unit-variance draws of the delivery, one acquisition per node.

    Raises
    ------
    ValueError
        As ``radotester.simulation.delivered_films``, or if the pixel size of
        the films is not a whole multiple of the search step.
    """
    delivered = delivered_films(program.simulator, state, noise, planned_target_pose())
    return _delivery_qa_result(program, delivered)


def _plane_crossing_mm(T_target_source: FloatArray, normal: FloatArray) -> FloatArray:
    """Return where a beam axis crosses the plane through the target centre.

    ``T_target_source`` is the pose of the source frame, shape (4, 4), mm; the
    axis is its +z axis. ``normal`` is the unit normal of the plane, shape
    (3,). The crossing point is in the target frame, shape (3,), mm.
    """
    source_mm = T_target_source[:3, 3]
    axis = T_target_source[:3, 2]
    crossing_mm: FloatArray = source_mm - (normal @ source_mm) / (normal @ axis) * axis
    return crossing_mm


def laser_coincidence_check(program: QAProgram, state: MachineState) -> QAResult:
    """Return the result of the laser-to-radiation coincidence test.

    At the node named by the program, and without imaging, the laser axis and
    the radiation axis each cross the plane through the target centre that is
    perpendicular to the nominal beam of that node. The value is the distance
    between the two crossing points, mm.
    """
    room = program.simulator.room
    settings = program.config.laser_coincidence
    T_room_tool = forward_kinematics(room.arm, room.plan.joints_rad[settings.node])
    laser_mm, radiation_mm = (
        _plane_crossing_mm(
            fixed_beams(room, state, axis)[settings.node], T_room_tool[:3, 2]
        )
        for axis in (BeamAxis.LASER, BeamAxis.RADIATION)
    )
    value_mm = float(np.linalg.norm(radiation_mm - laser_mm))
    return QAResult(
        QATest.LASER_COINCIDENCE,
        value_mm,
        MILLIMETRES,
        settings.acceptable_mm,
        passed=value_mm < settings.acceptable_mm,
        within_preferred=value_mm < settings.preferred_mm,
    )


def path_verification_check(program: QAProgram, state: MachineState) -> QAResult:
    """Return the result of the path verification.

    Without imaging, the laser axis of every node passes the target centre at
    some distance, its miss. The value is the largest miss of a node, mm, and
    the result also holds the root mean square of the misses over the nodes,
    mm. The test passes when every node is within the node limit and the RMS
    is within its acceptable level; the preferred level asks for the
    preferred RMS as well.

    This pass rule is this project's choice and is stricter than the
    acceptable tier of the report the tolerances come from, which asks for
    the RMS alone and counts the node limit to its preferred tier
    (``configs/qa_tolerances.yaml`` gives the sources and the measured
    difference).
    """
    settings = program.config.path_verification
    T_target_source = fixed_beams(program.simulator.room, state, BeamAxis.LASER)
    miss_mm = np.linalg.norm(axis_miss_mm(T_target_source), axis=1)
    largest_mm = float(np.max(miss_mm))
    rms_mm = float(np.sqrt(np.mean(miss_mm**2)))
    nodes_within = largest_mm < settings.node_mm
    return QAResult(
        QATest.PATH_VERIFICATION,
        largest_mm,
        MILLIMETRES,
        settings.node_mm,
        passed=nodes_within and rms_mm < settings.acceptable_rms_mm,
        within_preferred=nodes_within and rms_mm < settings.preferred_rms_mm,
        rms_mm=rms_mm,
        rms_tolerance_mm=settings.acceptable_rms_mm,
    )


def run_suite(
    program: QAProgram,
    state: MachineState,
    noise: SuiteNoise,
    baseline_offset_mm: FloatArray,
) -> tuple[QAResult, ...]:
    """Return the results of the five tests on one state, in the order of ``QATest``.

    The end-to-end test and the delivery QA read the films of one delivery,
    made with ``noise.delivery``; the ball-target check has its own delivery,
    made with ``noise.ball_target``. Each result is what the function of that
    test returns for the same state and draws.

    Parameters
    ----------
    program
        The simulator, the tolerances and the settings of the tests.
    state
        How the real machine differs from the nominal one.
    noise
        Unit-variance draws of the two deliveries.
    baseline_offset_mm
        The ball-target offset of the reference state, as
        ``ball_target_offset_mm`` returns it, shape (3,), mm.

    Raises
    ------
    ValueError
        If a delivery fails or its films cannot be read, as the functions of
        the single tests state.
    """
    delivered = delivered_films(
        program.simulator, state, noise.delivery, planned_target_pose()
    )
    return (
        ball_target_check(program, state, noise.ball_target, baseline_offset_mm),
        _end_to_end_result(program, delivered),
        laser_coincidence_check(program, state),
        path_verification_check(program, state),
        _delivery_qa_result(program, delivered),
    )
