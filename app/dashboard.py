"""Streamlit dashboard of RadoTester: set the errors, see where the dose lands.

Run it with ``make app``. The sidebar scales each error source of the nominal
budget, re-rolls the random draw and injects one fault; the page shows the
room, the end-to-end result, the dose on the films and the five QA tests,
then the answer of the fault classifier and the plain-language assistant.
Research and teaching simulation: not clinical software.
"""

from threading import Lock
from typing import Any

import streamlit as st
from assistant_panel import render_assistant_panel
from dashboard_model import (
    FIRST_SEED,
    MAX_SCALE,
    NOMINAL_SCALE,
    Bench,
    Evaluation,
    PanelInputs,
    Settings,
    Summary,
    evaluate,
    fault_of,
    load_bench,
    results_summary,
)
from dashboard_paths import CONFIG_DIR, HERO_IMAGE
from dashboard_views import dose_comparison, figure_png, scene_png
from dashboard_wording import (
    DISCLAIMER,
    INTRODUCTION,
    NO_FAULT_WORDING,
    SOURCE_WORDING,
    fault_wording,
    source_tooltip,
)
from diagnosis_panel import render_diagnosis_panel

from radotester.errors.faults import Fault
from radotester.errors.sources import ErrorSource
from radotester.qa.checks import PER_CENT

# Layout and control choices of this page. Source: this project's choices for
# the dashboard; none of them changes a computed result.
SCALE_STEP = 0.25
FAULT_SLIDER_STEPS = 40
DEFAULT_FAULT_FRACTION = 0.5
CACHED_SETTINGS = 256
TOP_ROW = (3, 2)
SECOND_ROW = (1, 1)
QA_COLUMNS = (7, 4, 6, 4)
QA_HEADINGS = ("Check", "Measured", "Limit", "Result")

# Keys of the inputs in the session state.
SEED_KEY = "seed"
FAULT_KEY = "fault"
NODE_KEY = "node"
NO_FAULT = "none"

WHOLE = 1.0
# A space at which a value is not parted from its unit at the end of a line.
NO_BREAK = "\u00a0"


def scale_key(source: ErrorSource) -> str:
    """Return the session key of the slider of ``source``."""
    return f"scale_{source.value}"


def magnitude_key(fault: Fault) -> str:
    """Return the session key of the magnitude slider of ``fault``."""
    return f"fault_magnitude_{fault.key}"


@st.cache_resource(show_spinner="Setting up the simulated treatment room...")
def _bench() -> Bench:
    """Return the simulator, the budget, the QA program and the faults, loaded once."""
    return load_bench(CONFIG_DIR)


@st.cache_resource
def _render_lock() -> Lock:
    """Return the lock that lets one session at a time use the 3D renderer."""
    return Lock()


@st.cache_data(show_spinner=False, max_entries=CACHED_SETTINGS)
def _evaluation(settings: Settings) -> Evaluation:
    """Return everything computed for ``settings``, kept for when they come back."""
    return evaluate(_bench(), settings)


@st.cache_data(show_spinner=False, max_entries=CACHED_SETTINGS)
def _dose_picture(settings: Settings) -> bytes | None:
    """Return the PNG of the planned and the delivered dose, or ``None``.

    There is no picture when the delivery failed or its dose lies too far off
    the films for its centre to be read.
    """
    bench = _bench()
    films = _evaluation(settings).films
    if films is None:
        return None
    try:
        figure = dose_comparison(bench.simulator, films, bench.film_tick_step_mm)
    except ValueError:
        return None
    return figure_png(figure)


@st.cache_data(show_spinner=False)
def _scene_picture(node: int) -> bytes | None:
    """Return the PNG of the room with the arm at ``node``, or ``None``.

    There is no picture on a machine that cannot render offscreen; what such
    a platform raises is not one kind of error, so every error counts.
    """
    try:
        with _render_lock():
            return scene_png(_bench().simulator.room, node)
    except Exception:
        return None


def _default_inputs(bench: Bench) -> dict[str, Any]:
    """Return the value every input starts from and is reset to, by session key."""
    scales = {scale_key(source): NOMINAL_SCALE for source in ErrorSource}
    magnitudes = {
        magnitude_key(fault): DEFAULT_FAULT_FRACTION * fault.max_magnitude
        for fault in bench.faults
    }
    return {
        **scales,
        **magnitudes,
        SEED_KEY: FIRST_SEED,
        FAULT_KEY: NO_FAULT,
        NODE_KEY: bench.simulator.room.scene_config.posed_node,
    }


def _reset(defaults: dict[str, Any]) -> None:
    """Put every input back to its starting value."""
    st.session_state.update(defaults)


def _next_seed() -> None:
    """Move on to the next random draw."""
    st.session_state[SEED_KEY] += 1


def _scale_slider(bench: Bench, source: ErrorSource) -> float:
    """Draw the slider of ``source`` and return its scale, in nominal sigmas."""
    scale: float = st.slider(
        SOURCE_WORDING[source].label,
        min_value=0.0,
        max_value=MAX_SCALE,
        step=SCALE_STEP,
        format="%.2f x",
        key=scale_key(source),
        help=source_tooltip(bench.budget, source),
    )
    return scale


def _fault_inputs(bench: Bench) -> tuple[str | None, float]:
    """Draw the fault selector and its magnitude slider; return key and magnitude.

    The magnitude is in the unit of the fault; without a fault the key is
    ``None`` and the magnitude zero.
    """
    labels = {NO_FAULT: NO_FAULT_WORDING.label} | {
        fault.key: fault_wording(fault).label for fault in bench.faults
    }
    chosen = st.selectbox(
        "Inject a fault",
        options=list(labels),
        format_func=labels.__getitem__,
        key=FAULT_KEY,
        help="One thing going wrong on top of the everyday inaccuracies above.",
    )
    if chosen == NO_FAULT:
        return None, 0.0
    fault = fault_of(bench.faults, chosen)
    magnitude: float = st.slider(
        f"Size of the fault ({fault.unit})",
        min_value=0.0,
        max_value=float(fault.max_magnitude),
        step=fault.max_magnitude / FAULT_SLIDER_STEPS,
        key=magnitude_key(fault),
        help=fault_wording(fault).tooltip,
    )
    return fault.key, magnitude


def _sidebar(bench: Bench) -> Settings:
    """Draw the sidebar and return the settings it holds."""
    defaults = _default_inputs(bench)
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    with st.sidebar:
        st.title("RadoTester")
        st.markdown(INTRODUCTION)
        st.warning(DISCLAIMER)
        st.subheader("How inaccurate is each part?")
        st.caption(
            "1 is a machine in normal working order, 0 makes the part perfect, "
            f"{MAX_SCALE:g} makes it {MAX_SCALE:g} times worse than normal."
        )
        scales = tuple(_scale_slider(bench, source) for source in ErrorSource)
        st.subheader("Roll the dice")
        seed = st.number_input(
            "Random draw number",
            min_value=0,
            step=1,
            key=SEED_KEY,
            help="Seed of the random numbers: the same number with the same "
            "settings always gives the same machine and the same result.",
        )
        st.button(
            "New random draw",
            on_click=_next_seed,
            help="Another machine with the same accuracy: every part is off "
            "by a new random amount.",
        )
        st.subheader("Break something")
        fault_key, magnitude = _fault_inputs(bench)
        st.divider()
        st.button("Reset everything", on_click=_reset, args=(defaults,))
    return Settings(scales, int(seed), fault_key, float(magnitude))


def _scene_panel(bench: Bench) -> None:
    """Draw the room with the arm at the beam position chosen on a slider."""
    node_count = len(bench.simulator.room.nodes)
    st.subheader("The treatment room")
    node = st.slider(
        "Beam being fired",
        min_value=0,
        max_value=node_count - 1,
        key=NODE_KEY,
        help="Node index: the arm stops at each of the "
        f"{node_count} source positions of the plan and fires one beam.",
    )
    picture = _scene_picture(int(node))
    if picture is not None:
        st.image(picture, width="stretch")
    elif HERO_IMAGE.exists():
        st.image(str(HERO_IMAGE), width="stretch")
        st.info("Live 3D is not available on this computer; this is a stored picture.")
    else:
        st.info("Live 3D is not available on this computer.")
    st.caption(
        "Red: the beam being fired. Orange: every beam of the plan, each from "
        "one dot. Green: the two X-ray cameras and their detectors. The ball "
        "on the couch is the test object. The picture shows the planned "
        "geometry: the inaccuracies set on the left are far too small to see "
        "at this scale."
    )


def _headline_verdict(e2e: Summary) -> None:
    """Say in words and colour whether the end-to-end test passes its limit, mm."""
    tolerance_mm = e2e["tolerance_mm"]
    if e2e["passed"]:
        st.success(
            f"**Pass.** The dose is less than {tolerance_mm:g} mm from its "
            "planned place, the limit of the full treatment rehearsal."
        )
    elif e2e["readable"]:
        st.error(
            f"**Fail.** The dose is {tolerance_mm:g} mm or more from its "
            "planned place, the limit of the full treatment rehearsal."
        )
    else:
        st.error(
            "**Fail: nothing to measure.** The dose landed too far from the "
            "films, or the cameras lost the target, so the test cannot be "
            "read. A real test would be flagged as failed too."
        )
        st.caption(f"What the simulator reported: {e2e['problem']}")


def _headline_panel(e2e: Summary) -> None:
    """Draw the end-to-end result: offset against its limit, and the blur, in mm."""
    st.subheader("Where did the dose land?")
    total = "not readable" if not e2e["readable"] else f"{e2e['total_mm']:.2f} mm"
    st.metric(
        "Distance of the dose from its planned place",
        total,
        help="Total targeting error of the end-to-end test: the distance "
        "between the centre of the delivered dose and that of the planned "
        "dose, read on two films.",
    )
    _headline_verdict(e2e)
    if not e2e["readable"]:
        return
    used = e2e["total_mm"] / e2e["tolerance_mm"]
    st.progress(min(used, WHOLE), text=f"{used:.0%} of the allowed distance used")
    along_x, along_y, along_z = e2e["offset_mm"]
    st.caption(
        f"Along the target's x, y and z axes: {along_x:+.2f}, {along_y:+.2f} "
        f"and {along_z:+.2f} mm."
    )
    upper, lower = e2e["blur_levels"]
    st.metric(
        "Blur of the dose edge",
        f"{e2e['blur_mm']:.2f} mm",
        delta=f"{e2e['blur_mm'] - e2e['planned_blur_mm']:+.2f} mm against the plan",
        delta_color="off",
        help=f"Penumbra: the mean distance between the {upper:.0%} and the "
        f"{lower:.0%} dose levels on the two films. Beams that each miss in a "
        "different direction widen it; a shift of the whole dose barely does.",
    )


def _dose_panel(bench: Bench, settings: Settings) -> None:
    """Draw the planned and the delivered dose on the two films."""
    dose = bench.simulator.dose
    st.subheader("The dose on the two films")
    picture = _dose_picture(settings)
    if picture is None:
        st.warning(
            "The delivered dose cannot be drawn: it landed too far from the "
            "centre of the films, or the cameras lost the target."
        )
        return
    st.image(picture, width="stretch")
    st.caption(
        "Two flat films cross inside the test object and record the dose. "
        f"Solid line: {dose.metric.isodose_level:.0%} of the highest dose on "
        f"the film. Dashed circle: the target, a ball of {dose.ball.radius_mm:g} "
        "mm radius. Cross: the centre of the dose, which the full treatment "
        "rehearsal compares with the plan."
    )


def _qa_verdict(test: Summary) -> None:
    """Draw the verdict of one QA test as a coloured word."""
    if not test["readable"]:
        st.badge(
            "Fail",
            color="red",
            help="The test could not be read, which a real test would also "
            f"flag. What the simulator reported: {test['problem']}",
        )
    elif not test["passed"]:
        st.badge("Fail", color="red")
    elif test["within_preferred"] is False:
        st.badge(
            "Near limit",
            color="orange",
            help="A pass: within the acceptable level, but outside the "
            "preferred level.",
        )
    else:
        st.badge("Pass", color="green")


def _qa_row(test: Summary) -> None:
    """Draw one QA test: its name, how often it runs, value, limit and verdict."""
    unit = test["unit"]
    side = "over" if unit == PER_CENT else "under"
    name, measured, limit, verdict = st.columns(QA_COLUMNS, vertical_alignment="center")
    name.markdown(
        f"**{test['label']}**  \n:gray[{test['interval']}]", help=test["technical"]
    )
    if test["readable"]:
        measured.markdown(f"{test['value']:.2f}{NO_BREAK}{unit}")
    else:
        measured.markdown("not readable")
    limit.markdown(f"{side}{NO_BREAK}{test['tolerance']:g}{NO_BREAK}{unit}")
    with verdict:
        _qa_verdict(test)


def _qa_panel(tests: list[Summary]) -> None:
    """Draw the QA suite as a table, one row per test."""
    passing = sum(test["passed"] for test in tests)
    st.subheader("Which routine checks notice?")
    st.markdown(f"**{passing} of {len(tests)}** checks pass on this machine.")
    for column, heading in zip(st.columns(QA_COLUMNS), QA_HEADINGS, strict=True):
        column.caption(heading)
    for test in tests:
        _qa_row(test)
    st.caption(
        "Each check is a simulated version of a routine quality-assurance "
        "test, shown with how often it is run. Hover over the question mark "
        "for its technical name."
    )


def _results(bench: Bench, settings: Settings) -> None:
    """Draw the main area for ``settings``: three rows of panels."""
    evaluation = _evaluation(settings)
    summary = results_summary(bench, settings, evaluation)
    scene, headline = st.columns(TOP_ROW, gap="large")
    with scene:
        _scene_panel(bench)
    with headline:
        _headline_panel(summary["end_to_end"])
    dose, qa = st.columns(SECOND_ROW, gap="large")
    with dose:
        _dose_panel(bench, settings)
    with qa:
        _qa_panel(summary["qa"])
    tried = evaluation.trial
    inputs = PanelInputs(bench.simulator, settings, tried.state, tried.noise, summary)
    diagnosis, assistant = st.columns(2, gap="large")
    with diagnosis:
        render_diagnosis_panel(inputs)
    with assistant:
        render_assistant_panel(inputs)


def main() -> None:
    """Draw the page: the sidebar, then the results of its settings."""
    st.set_page_config(page_title="RadoTester", layout="wide")
    bench = _bench()
    settings = _sidebar(bench)
    try:
        _results(bench, settings)
    except (ValueError, ArithmeticError) as error:
        st.error(
            "These settings take the simulated machine outside what the "
            "simulator can compute. Lower the fault or the sliders, or press "
            "'Reset everything'."
        )
        st.caption(f"What the simulator reported: {error}")


# Streamlit runs this file as ``__main__``. The worker processes that simulate
# the training data of the classifier import it under another name, and must
# not draw the page.
if __name__ == "__main__":
    main()
