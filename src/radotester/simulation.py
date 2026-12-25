"""The simulator: one machine state in, the films of an end-to-end test out.

The delivery chain and the dose model joined: the target is localised before
every node, the beams are re-aimed and displaced by the errors of the machine,
and their dose is read on the virtual films. Lengths in mm, angles in rad;
doses are in the unit of the beam weights, and films are in the ``target``
frame, which is fixed in the phantom.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from radotester.delivery import BeamAxis, fixed_beams, tracked_beams
from radotester.dose.e2e import E2EResult, measure_e2e
from radotester.dose.film import film_dose, film_points
from radotester.dose.kernel import dose_at_points
from radotester.dose.model import DoseModel, FilmPlane, dose_model, load_dose_config
from radotester.dose.volume import ball_points
from radotester.errors.imaging import LocalizationNoise, draw_localization_noise
from radotester.errors.state import MachineState
from radotester.room import Room, load_room
from radotester.transforms import FloatArray, freeze_fields, frozen_array

DOSE_FILE = "dose.yaml"

FilmDoses = tuple[FloatArray, ...]


def planned_target_pose() -> FloatArray:
    """Return ``T_room_target`` of a phantom set up exactly as planned, mm.

    The planned target frame is the room frame, so this is the identity,
    shape (4, 4).
    """
    return np.eye(4)


@dataclass(frozen=True, eq=False)
class Simulator:
    """Everything that stays the same from one simulated delivery to the next.

    Attributes
    ----------
    room
        The nominal installation and its node plan; every node is delivered.
    dose
        The beam, the films at the analysis and at the display pixel size,
        the ball target and the levels of the end-to-end metric.
    weights
        Weight of the beam of each node, shape (n,); all equal.
    planned_films
        Dose of the error-free delivery, the target at its planned pose, on
        each film of ``dose.films``, shape (rows, cols) each.
    planned_max
        Largest planned dose in the ball target, in the unit of the weights.

    Raises
    ------
    ValueError
        If a node of the plan is not reachable, the weights do not hold one
        value per node, or a planned film does not match its film plane.
    """

    room: Room
    dose: DoseModel
    weights: FloatArray
    planned_films: FilmDoses
    planned_max: float

    def __post_init__(self) -> None:
        """Freeze the arrays and check them against the plan and the films."""
        unreachable = np.flatnonzero(~self.room.plan.reachable)
        if unreachable.size:
            raise ValueError(
                f"node(s) {unreachable.tolist()} of the plan are not reachable: "
                "the simulator delivers every node"
            )
        freeze_fields(self, {"weights": (len(self.room.nodes),)})
        films = self.dose.films
        if len(self.planned_films) != len(films):
            raise ValueError(
                f"expected {len(films)} planned films, got {len(self.planned_films)}"
            )
        frozen = tuple(
            frozen_array(planned, film_points(film).shape[:2], f"film {film.name}")
            for film, planned in zip(films, self.planned_films, strict=True)
        )
        object.__setattr__(self, "planned_films", frozen)

    def draw_noise(self, rng: np.random.Generator) -> LocalizationNoise:
        """Return the noise draws of one delivery: one acquisition per node.

        The standard normal numbers are drawn from ``rng`` as
        ``draw_localization_noise`` states.
        """
        return draw_localization_noise(rng, self.room.imaging, len(self.room.nodes))


def _film_doses(
    simulator: Simulator, T_target_source: FloatArray, films: Sequence[FilmPlane]
) -> FilmDoses:
    """Return the dose of the beams ``T_target_source``, (n, 4, 4) mm, on each film."""
    beam = simulator.dose.beam
    return tuple(
        film_dose(beam, T_target_source, simulator.weights, film) for film in films
    )


def assemble_simulator(room: Room, dose: DoseModel) -> Simulator:
    """Return the simulator of a room and a dose model, with its planned dose.

    The beams have equal weights of one. The planned dose is that of the
    error-free machine delivering to a target at its planned pose.

    Raises
    ------
    ValueError
        If a node of the plan of ``room`` is not reachable.
    """
    weights = np.ones(len(room.nodes))
    nominal = MachineState.nominal(len(room.imaging.cameras))
    T_target_source = fixed_beams(room, nominal, BeamAxis.RADIATION)
    planned_films = tuple(
        film_dose(dose.beam, T_target_source, weights, film) for film in dose.films
    )
    in_ball = dose_at_points(
        dose.beam, T_target_source, weights, ball_points(dose.ball)
    )
    return Simulator(room, dose, weights, planned_films, float(np.max(in_ball)))


def load_simulator(config_dir: Path) -> Simulator:
    """Read the configuration files in ``config_dir`` and assemble the simulator.

    The directory holds the files of the room and ``dose.yaml``. The beam is
    stated at the source-to-target distance of the node set and attenuated in
    the phantom sphere of the scene, both in mm.
    """
    room = load_room(config_dir)
    dose = dose_model(
        load_dose_config(config_dir / DOSE_FILE),
        room.node_config.source_to_target_mm,
        room.scene_config.phantom.radius_mm,
    )
    return assemble_simulator(room, dose)


def delivered_films(
    simulator: Simulator,
    state: MachineState,
    noise: LocalizationNoise,
    T_room_target: FloatArray,
) -> FilmDoses:
    """Return the film doses of one image-guided delivery, analysis pixel size.

    Parameters
    ----------
    simulator
        The room, the dose model and the plan.
    state
        How the real machine differs from the nominal one.
    noise
        Unit-variance draws of the localisations, one acquisition per node,
        as ``simulator.draw_noise`` returns them.
    T_room_target
        True pose of the phantom's target frame in the room frame, shape
        (4, 4), mm; ``planned_target_pose()`` for a perfect setup.

    Returns
    -------
    The dose on each film of ``simulator.dose.films``, shape (rows, cols)
    each, in the frame of the true target. Fully determined by the arguments.

    Raises
    ------
    ValueError
        If ``noise`` does not hold one acquisition per node, the localisation
        fails, or a beam is aimed so far off that the phantom is not wholly in
        front of its source.
    """
    T_target_source = tracked_beams(simulator.room, state, T_room_target, noise)
    return _film_doses(simulator, T_target_source, simulator.dose.films)


def delivered_display_films(
    simulator: Simulator,
    state: MachineState,
    noise: LocalizationNoise,
    T_room_target: FloatArray,
) -> FilmDoses:
    """Return the film doses of one image-guided delivery, display pixel size.

    The delivery is that of ``delivered_films``, with the same arguments and
    errors; the dose is read on ``simulator.dose.display_films`` instead,
    shape (rows, cols) each.
    """
    T_target_source = tracked_beams(simulator.room, state, T_room_target, noise)
    return _film_doses(simulator, T_target_source, simulator.dose.display_films)


def simulate_e2e(
    simulator: Simulator,
    state: MachineState,
    noise: LocalizationNoise,
    T_room_target: FloatArray,
) -> E2EResult:
    """Return the result of one simulated end-to-end test.

    The films of ``delivered_films``, called with the same arguments, are
    read against the planned films of ``simulator``.

    Returns
    -------
    The offset of the delivered dose from the planned dose in the target
    frame, shape (3,) in mm, and the blur of the delivered films in mm. Fully
    determined by the arguments.

    Raises
    ------
    ValueError
        As ``delivered_films``, or if the delivered dose cannot be read: its
        isodose region touches the edge of a film or a penumbra level is not
        crossed inside one. That happens once the dose is displaced by more
        than about 20 mm.

    Notes
    -----
    The films are fixed in the phantom. A shift of the whole dose by several
    mm along target x or y carries it out of the plane of one film, which
    then cuts it off-centre: the blur rises by about 0.004 mm per mm squared
    of shift (0.03 mm at 3 mm, 0.4 mm at 10 mm), although no beam has moved
    against another.
    """
    delivered = delivered_films(simulator, state, noise, T_room_target)
    return measure_e2e(
        simulator.dose.films, simulator.planned_films, delivered, simulator.dose.metric
    )
