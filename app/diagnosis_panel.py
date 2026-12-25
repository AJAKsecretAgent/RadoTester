"""Dashboard panel: the fault classifier's answer to a node survey of the machine.

A button takes a survey of the machine now on the page and asks the classifier
of ``radotester.diagnose``, trained once when the app starts, which fault of
the catalogue best explains it. The answer is shown beside what the sidebar
actually injected. Probabilities are fractions of one, shown in per cent.
"""

from typing import Any

import altair as alt
import streamlit as st
from dashboard_diagnosis import (
    SurveyClassifier,
    Verdict,
    diagnosis_summary,
    survey_diagnosis,
    train_classifier,
)
from dashboard_model import PanelInputs, Settings, Summary
from dashboard_paths import CONFIG_DIR, MODEL_CARD, MODEL_CARD_NAME

from radotester.diagnose.dataset import NO_FAULT_KEY
from radotester.simulation import Simulator

HEADING = "What is the likely cause?"
BUTTON = "Run a node survey and diagnose"
# Key of the last diagnosis in the session state.
DIAGNOSIS_KEY = "diagnosis"

# Shown while the classifier is trained. The time is the one measured in the
# running app on the ten-core computer this project was built on: the
# training took 19 s on a quiet machine, where the page was complete 23 s
# after the server started, and 31 s while a test run kept the machine busy.
TRAINING_NOTE = (
    "Training the fault classifier on simulated faults. This happens once, "
    "when the app starts, and takes about 20 seconds on a ten-core computer, "
    "longer on a smaller or a busy one..."
)
NOT_CONFIDENT = "Not confident enough to name a fault."
# Candidates named under that message, the most probable first.
# Source: this project's choice for the dashboard.
CANDIDATE_COUNT = 3

# Look of the chart of probabilities. Source: this project's choices for the
# dashboard; none of them changes a computed result.
BAR_COLOUR = "#257de0"
# Ink of the numbers at the bars, by the kind of theme the page is shown in.
DARK_THEME = "dark"
NUMBER_INKS = {False: "#31333f", True: "#fafafa"}
BAR_THICKNESS_PX = 18
BAR_CORNER_PX = 4
ROW_HEIGHT_PX = 34
LABEL_LIMIT_PX = 280
LABEL_GAP_PX = 5
PROBABILITY_TICKS = (0.0, 0.25, 0.5, 0.75, 1.0)
# Room right of a full bar for its number, as a fraction of the whole axis.
NUMBER_ROOM = 0.12

# Word, colour and explanation of each verdict.
VERDICT_BADGES: dict[Verdict, tuple[str, Any, str]] = {
    Verdict.RIGHT: ("Right", "green", "The classifier named what was injected."),
    Verdict.SAME_GROUP: (
        "Right group",
        "orange",
        "The classifier named a fault that it often confuses with the "
        "injected one. The two are in one group, found from the "
        "classifier's own mistakes on simulated data.",
    ),
    Verdict.WRONG: ("Wrong", "red", "The classifier named something else."),
    Verdict.NO_ANSWER: ("No answer", "gray", "The classifier did not name a fault."),
}


@st.cache_resource(show_spinner=TRAINING_NOTE)
def trained_classifier(_simulator: Simulator) -> SurveyClassifier:
    """Return the classifier trained on simulated surveys, trained once per app."""
    return train_classifier(_simulator, CONFIG_DIR)


def current_diagnosis(settings: Settings) -> Summary | None:
    """Return the diagnosis run for ``settings`` in this session, or ``None``.

    There is none when no survey was run for exactly these settings, or when
    the survey could not be taken.
    """
    stored = st.session_state.get(DIAGNOSIS_KEY)
    if stored is None or stored["settings"] != settings:
        return None
    summary: Summary | None = stored["summary"]
    return summary


def _run_survey(classifier: SurveyClassifier, inputs: PanelInputs) -> None:
    """Survey the machine of ``inputs``, diagnose it and keep the answer."""
    outcome: Summary
    try:
        diagnosis = survey_diagnosis(classifier, inputs)
    except ValueError as error:
        outcome = {"summary": None, "problem": str(error)}
    else:
        chosen = inputs.results["settings"]
        outcome = {
            "summary": diagnosis_summary(classifier, diagnosis, chosen),
            "problem": None,
        }
    st.session_state[DIAGNOSIS_KEY] = {"settings": inputs.settings, **outcome}


def probability_chart(ranked: list[Summary], number_ink: str) -> alt.LayerChart:
    """Return the horizontal bar chart of the probabilities of ``ranked``.

    One bar per class in the order given, the most probable on top, on an
    axis from 0 to 100 %, each with its probability written at its end in
    the colour ``number_ink``, a ``#rrggbb`` string.
    """
    rows = [
        {"cause": entry["label"], "probability": entry["probability"]}
        for entry in ranked
    ]
    base = alt.Chart({"values": rows}).encode(
        y=alt.Y("cause:N", sort=None, title=None).axis(labelLimit=LABEL_LIMIT_PX),
        x=alt.X("probability:Q", title="Probability given by the classifier")
        .scale(domain=[0.0, 1.0 + NUMBER_ROOM])
        .axis(format=".0%", values=list(PROBABILITY_TICKS)),
        tooltip=[
            alt.Tooltip("cause:N", title="Cause"),
            alt.Tooltip("probability:Q", title="Probability", format=".1%"),
        ],
    )
    bars = base.mark_bar(
        size=BAR_THICKNESS_PX, cornerRadiusEnd=BAR_CORNER_PX, color=BAR_COLOUR
    )
    numbers = base.mark_text(align="left", dx=LABEL_GAP_PX, color=number_ink).encode(
        text=alt.Text("probability:Q", format=".0%")
    )
    chart: alt.LayerChart = (bars + numbers).properties(height=alt.Step(ROW_HEIGHT_PX))
    return chart


def _candidates(summary: Summary) -> None:
    """Draw what to do when the classifier names no fault, and its candidates."""
    st.warning(
        f"**{NOT_CONFIDENT}** The survey does not single out one cause: the "
        "most likely one, together with any fault this classifier often "
        f"confuses with it, has a probability of "
        f"{summary['group_probability']:.0%}, below the "
        f"{summary['answer_threshold']:.0%} the classifier needs to answer. "
        "A physicist would now repeat the survey, and run the routine checks "
        "that tell the candidates below apart."
    )
    candidates = summary["ranked"][:CANDIDATE_COUNT]
    terms = ", ".join(candidate["technical"] for candidate in candidates)
    st.markdown(
        "Most likely candidates:",
        help=f"Technical terms, in the order shown: {terms}.",
    )
    st.markdown(
        "\n".join(
            f"{rank}. **{candidate['label']}** ({candidate['probability']:.0%})"
            for rank, candidate in enumerate(candidates, start=1)
        )
    )
    st.caption(
        "On this page a survey of the same settings always comes out the "
        "same. The table of routine checks above shows how each check reads "
        "this machine."
    )


def _answer(summary: Summary) -> None:
    """Draw what the classifier answered, or its candidates when it names none."""
    st.caption("The classifier's answer")
    if summary["abstains"]:
        _candidates(summary)
        return
    top = summary["ranked"][0]
    st.markdown(
        f"**{top['label']}**  \nprobability {top['probability']:.0%}",
        help=f"Technical term: {top['technical']}.",
    )


def _truth(summary: Summary, fault: Summary | None) -> None:
    """Draw what the sidebar injected and whether the classifier named it."""
    st.caption("What was actually injected")
    injected = summary["injected"]
    if fault is None or injected["key"] == NO_FAULT_KEY:
        detail = "only the everyday inaccuracies"
    else:
        detail = f"size {fault['magnitude']:g} {fault['unit']}"
    st.markdown(f"**{injected['label']}**  \n{detail}")
    word, colour, explanation = VERDICT_BADGES[Verdict(summary["verdict"])]
    st.badge(word, color=colour, help=explanation)


def _group_note(summary: Summary) -> None:
    """Name the faults that the classifier confuses with its answer, if any."""
    others = summary["confused_with"]
    if summary["abstains"] or not others:
        return
    names = ", ".join(f"**{other['label']}**" for other in others)
    st.info(
        f"This classifier does not reliably tell its answer apart from: "
        f"{names}. Together they have a probability of "
        f"{summary['group_probability']:.0%}, so read the answer as one of "
        "these. For some such pairs the survey holds nothing that tells the "
        "two faults apart in kind; for another it does and this classifier "
        f"does not use it. `{MODEL_CARD_NAME}` says which."
    )


def _show(summary: Summary, inputs: PanelInputs) -> None:
    """Draw the diagnosis ``summary`` of the machine of ``inputs``."""
    answer, truth = st.columns(2)
    with answer:
        _answer(summary)
    with truth:
        _truth(summary, inputs.results["settings"]["fault"])
    _group_note(summary)
    number_ink = NUMBER_INKS[st.context.theme.type == DARK_THEME]
    st.altair_chart(probability_chart(summary["ranked"], number_ink), width="stretch")
    if not summary["within_training_range"]:
        st.caption(
            "These settings are outside what the classifier was trained on "
            "(every slider at 1, and no fault or one fault that is not "
            "small), so its answer is untested here."
        )


def _outcome(inputs: PanelInputs) -> None:
    """Draw the diagnosis kept for the settings of ``inputs``, if there is one."""
    stored = st.session_state.get(DIAGNOSIS_KEY)
    if stored is None or stored["settings"] != inputs.settings:
        st.caption("No survey has been run for the machine now on the page.")
    elif stored["summary"] is None:
        st.error(
            "The survey could not be taken on this machine: the cameras lost "
            "the target."
        )
        st.caption(f"What the simulator reported: {stored['problem']}")
    else:
        _show(stored["summary"], inputs)


def render_diagnosis_panel(inputs: PanelInputs) -> None:
    """Draw the diagnosis panel for the machine and the results of ``inputs``.

    The classifier is trained on the first call; the survey is taken when the
    button is pressed, and its answer stays until the settings change.
    """
    node_count = len(inputs.simulator.room.nodes)
    st.subheader(HEADING)
    st.markdown(
        f"A node survey sends the arm to each of its {node_count} beam "
        "positions and measures by how far the radiation beam and the "
        "alignment laser miss the target there. A classifier trained on "
        "simulated faults then names the most likely cause of the pattern."
    )
    classifier = trained_classifier(inputs.simulator)
    if st.button(BUTTON):
        _run_survey(classifier, inputs)
    _outcome(inputs)
    st.caption(
        "The classifier is trained and tested on simulated data only. Its "
        f"measured accuracy and its limits are in the model card, "
        f"`{MODEL_CARD_NAME}`."
    )
    if MODEL_CARD.exists():
        with st.expander("Read the model card"):
            st.markdown(MODEL_CARD.read_text(encoding="utf-8"))
