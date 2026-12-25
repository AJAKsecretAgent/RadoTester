// View 1, "Break the machine": pick a fault and a size, and see the dose
// films, the five QA tests, the node survey and the classifier's answer
// of that precomputed scenario.

import { LOUPE_HALF_MM, decodeFilm, drawFilm, drawLoupe } from "./film.js";
import { drawSky, nodeDisc, pickNode, SKY_MISS_CAP_MM } from "./skymap.js";
import {
  FAULT_GROUPS,
  b,
  clamp,
  count,
  easeInOut,
  el,
  frequency,
  magnitudeText,
  mm,
  onResize,
  onThemeChange,
  pct,
  pctInterval,
  reducedMotion,
  signed,
  technicalName,
  testDescription,
  trim,
} from "./util.js";

// ---- presentation choices ----
// Duration of the one animation of the page: films and node maps easing
// from one scenario to the next.
const EASE_MS = 380;
// The gauges of the five tests share one scale: the reading as a share of
// its tolerance, drawn up to this many times the tolerance.
const GAUGE_SPAN = 2;
// Scale of the four stereo-gap bars, in mm (the largest gap among the
// scenarios is 4.9 mm).
const GAP_SPAN_MM = 5;
// The scenario shown when the page opens: a fault that the tests catch.
export const OPENING_SCENARIO = "encoder_offset_joint_1-05";
// The size a fault is set to when it is picked from the list: mid-range.
const OPENING_STEP = 5;
// From this width on the list of machines stands beside the instruments
// (the same breakpoint as in the style sheet).
const WIDE_LAYOUT = "(min-width: 1080px)";

// The prepared machines whose recorded answer carries a correction by the
// project's reviewer (see `corrections` below).
export const CORRECTED_ANSWERS = [
  "encoder_offset_joint_1-05",
  "thermal_expansion-08",
  "tool_offset-05",
  "registration_bias-04",
];

const VERDICTS = {
  right: { label: "Right", kind: "pass" },
  same_group: { label: "Right pair", kind: "warn" },
  wrong: { label: "Wrong", kind: "fail" },
  no_answer: { label: "No answer", kind: "none" },
};

function scenarioId(fault, step) {
  return fault ? `${fault}-${String(step).padStart(2, "0")}` : "no_fault";
}

/** The share of its tolerance that a reading uses (1 = at the limit). */
function toleranceUsed(reading, test) {
  if (test.passes === "above") return (100 - reading.value) / (100 - reading.tolerance);
  return reading.value / reading.tolerance;
}

function sentenceCase(text) {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

function stamp(passed) {
  return el("span", { class: `stamp stamp-${passed ? "pass" : "fail"}` }, passed ? "Pass" : "Fail");
}

/** Recorded text of the assistant as paragraphs and lists, never as HTML. */
function recordedText(text) {
  const blocks = [];
  let list = null;
  const inline = (line) => {
    const parts = line.split(/\*\*(.+?)\*\*/g);
    return parts.map((part, index) => (index % 2 ? el("strong", {}, part) : part));
  };
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    if (!line) {
      list = null;
      continue;
    }
    const bullet = line.match(/^(?:[-*\u2022]|\d+[.)])\s+(.*)$/);
    const heading = line.match(/^#{1,6}\s+(.*)$/);
    if (bullet) {
      if (!list) {
        list = el("ul", {});
        blocks.push(list);
      }
      list.append(el("li", {}, inline(bullet[1])));
    } else {
      list = null;
      blocks.push(heading ? el("h4", {}, inline(heading[1])) : el("p", {}, inline(line)));
    }
  }
  return blocks;
}

export function createBreakView(root, data, state, api) {
  const { meta, scenarios, coverage, answers } = data;
  const byId = new Map(scenarios.scenarios.map((scenario) => [scenario.id, scenario]));
  const faultByKey = new Map(meta.faults.map((fault) => [fault.key, fault]));
  const coverageByKey = new Map(coverage.faults.map((fault) => [fault.key, fault]));
  const labelOf = (key) => (key === "no_fault" ? meta.no_fault.label : faultByKey.get(key).label);
  const technicalOf = (key) =>
    key === "no_fault" ? meta.no_fault.technical : faultByKey.get(key).technical;
  const encoding = scenarios.films;
  const planes = encoding.planes;
  const disc = nodeDisc(meta.nodes.source_mm);
  const missStep = scenarios.survey.miss_step_mm;
  const recorded = (answers || []).filter((entry) => entry.answer !== null && byId.has(entry.scenario));
  const model = meta.classifier_model;
  const blurLevels = scenarios.end_to_end.blur_levels;
  const levelWords = blurLevels.map((level) => pct(level, 0));
  const tolerance = scenarios.end_to_end.tolerance_mm;
  const firstSurvey = scenarios.scenarios[0].survey;
  const inputCount = firstSurvey.beam.length + firstSurvey.laser.length + firstSurvey.stereo_gap_mm.length;

  let current = byId.get(state.scenario) || byId.get(OPENING_SCENARIO);
  let picked = { beam: null, laser: null };

  // ------------------------------------------------------------ rail

  const storyButtons = scenarios.stories.map((story, index) =>
    el(
      "button",
      {
        type: "button",
        class: "story",
        id: `story-${index + 1}`,
        onclick: () => pick(story.scenario),
      },
      el("span", { class: "story-title" }, story.title),
      el("span", { class: "story-why" }, story.why),
    ),
  );

  const faultButtons = new Map();
  const noFaultButton = el(
    "button",
    { type: "button", class: "fault-button no-fault", id: "fault-no_fault", onclick: () => pick("no_fault") },
    "No fault",
  );
  faultButtons.set("no_fault", noFaultButton);
  const groupBlocks = FAULT_GROUPS.map((group) =>
    el(
      "div",
      { class: "fault-group", role: "group", "aria-label": `${group.name}: ${group.hint}` },
      el("h3", {}, group.name, el("span", { class: "hint" }, ` ${group.hint}`)),
      el(
        "div",
        { class: "fault-list" },
        group.keys.map((key) => {
          const button = el(
            "button",
            {
              type: "button",
              class: "fault-button",
              id: `fault-${key}`,
              title: faultByKey.get(key).technical,
              onclick: () => pick(scenarioId(key, current.fault === key ? current.step : OPENING_STEP)),
            },
            faultByKey.get(key).label,
          );
          faultButtons.set(key, button);
          return button;
        }),
      ),
    ),
  );

  const rail = el(
    "aside",
    { class: "rail", "aria-label": "Choose a machine" },
    el(
      "div",
      { class: "rail-block" },
      el("h2", {}, "Six machines to start with"),
      el("div", { class: "stories" }, storyButtons),
    ),
    el(
      "div",
      { class: "rail-block" },
      el("h2", {}, "Or break one part yourself"),
      noFaultButton,
      groupBlocks,
    ),
  );

  // ------------------------------------------------------------ control bar

  const faultTitle = el("h1", { class: "fault-title" });
  const faultTechnical = el("p", { class: "fault-technical" });
  const faultExplanation = el("p", { class: "fault-explanation" });
  const slider = el("input", {
    type: "range",
    id: "magnitude",
    min: "1",
    max: "10",
    step: "1",
    "aria-describedby": "magnitude-range",
    oninput: () => {
      if (current.fault) select(scenarioId(current.fault, Number(slider.value)));
    },
  });
  const sliderValue = el("output", { class: "slider-value", for: "magnitude" });
  const sliderRange = el("p", { class: "slider-range", id: "magnitude-range" });
  const summary = el("div", { class: "summary", "aria-live": "polite" });

  const controlBar = el(
    "div",
    { class: "controlbar" },
    el("div", { class: "cb-title" }, faultTitle, faultTechnical),
    el(
      "div",
      { class: "cb-slider" },
      el("label", { for: "magnitude" }, "Size of the fault"),
      el("div", { class: "slider-row" }, slider, sliderValue),
      sliderRange,
    ),
    summary,
  );

  // ------------------------------------------------------------ films

  const filmCanvases = {};
  const loupeCanvases = {};
  const filmFigures = [];
  for (const plane of planes) {
    const axes = plane.name === "axial" ? ["x", "z"] : ["y", "z"];
    const across = plane.name === "axial" ? "side to side" : "head to foot";
    for (const kind of ["plan", "delivered"]) {
      const canvas = el("canvas", {
        role: "img",
        "aria-label": `${kind === "plan" ? "Planned" : "Delivered"} dose on the ${plane.name} film`,
      });
      filmCanvases[`${plane.name}-${kind}`] = canvas;
      filmFigures.push(
        el(
          "figure",
          { class: `film film-${kind}` },
          canvas,
          el(
            "figcaption",
            {},
            el("b", {}, kind === "plan" ? "Plan" : "Delivered"),
            ` \u00b7 ${plane.name} film (${axes[0]} ${across}, ${axes[1]} up)`,
          ),
        ),
      );
    }
    loupeCanvases[plane.name] = el("canvas", {
      class: "loupe",
      role: "img",
      "aria-label": `Dose centre on the ${plane.name} film against the ${tolerance} mm tolerance`,
    });
  }

  const offsetReadout = el("div", { class: "readout" });
  const blurReadout = el("div", { class: "readout" });
  const filmProblem = el("p", { class: "problem" });
  filmProblem.hidden = true;

  const filmsPanel = el(
    "section",
    { class: "instrument films-panel", "aria-labelledby": "films-heading" },
    el(
      "header",
      { class: "instrument-head" },
      el("h2", { id: "films-heading" }, "Where the dose lands"),
      el(
        "p",
        {},
        "The end-to-end test delivers the whole plan to a test object with two films inside, as if it were a patient. ",
        "Dark means dose. The lines are isodose lines, which join points of equal dose like height lines on a map: ",
        `pale at ${levelWords[0]} and dark at ${levelWords[1]} of the largest dose on the film. `,
        `The dotted circle is the ball target, ${encoding.target_radius_mm} mm in radius.`,
      ),
    ),
    el("div", { class: "lightbox" }, filmFigures),
    filmProblem,
    el(
      "div",
      { class: "film-readouts" },
      planes.map((plane) =>
        el(
          "figure",
          { class: "loupe-figure" },
          loupeCanvases[plane.name],
          el("figcaption", {}, `Loupe, ${plane.name} film`),
        ),
      ),
      el(
        "div",
        { class: "readout-stack" },
        offsetReadout,
        blurReadout,
        el(
          "p",
          { class: "fine" },
          `Each loupe magnifies ${LOUPE_HALF_MM} mm around the planned dose centre (cross). The dashed circle is the `,
          mm(tolerance),
          " tolerance, to scale. The test compares the distance in three dimensions, combined from both films.",
        ),
      ),
    ),
  );

  // ------------------------------------------------------------ tests

  const testsGrid = el("div", { class: "tests-grid" });
  const testsPanel = el(
    "section",
    { class: "instrument", "aria-labelledby": "tests-heading" },
    el(
      "header",
      { class: "instrument-head" },
      el("h2", { id: "tests-heading" }, "Five routine tests"),
      el(
        "p",
        {},
        "Each bar shows how much of its tolerance the reading uses, and the limit sits at the same place on every bar. ",
        "The last line of each test comes from the coverage study: how often the test fails over many simulated machines with this fault at this size.",
      ),
    ),
    testsGrid,
  );

  // ------------------------------------------------------------ node survey

  const skyCanvases = {
    beam: el("canvas", {
      role: "img",
      tabindex: "0",
      "aria-label": `Miss of the image-guided beam at each of the ${meta.nodes.count} nodes. The arrow keys step through the nodes.`,
    }),
    laser: el("canvas", {
      role: "img",
      tabindex: "0",
      "aria-label": `Miss of the alignment laser at each of the ${meta.nodes.count} nodes. The arrow keys step through the nodes.`,
    }),
  };
  const skyNotes = {
    beam: el("p", { class: "sky-note", "aria-live": "polite" }),
    laser: el("p", { class: "sky-note", "aria-live": "polite" }),
  };
  const gapBars = el("div", { class: "gaps" });
  const ballNodes = meta.nodes.ball_target_nodes;
  const laserNode = meta.nodes.laser_coincidence_node;

  const surveyPanel = el(
    "section",
    { class: "instrument survey-panel", "aria-labelledby": "survey-heading" },
    el(
      "header",
      { class: "instrument-head" },
      el("h2", { id: "survey-heading" }, "The node survey: what the classifier reads"),
      el(
        "p",
        {},
        "A node is one of the ",
        String(meta.nodes.count),
        " fixed positions from which the arm fires a beam. Each map looks down on the target from straight overhead; ",
        "a node's place is the direction its beam comes from. Its needle is how far that beam misses, drawn across the beam in the beam's own frame. ",
        "Different faults leave different patterns. Such a survey is a simulated measurement and not a routine QA test.",
      ),
    ),
    el(
      "div",
      { class: "sky-pair" },
      el(
        "figure",
        { class: "sky" },
        skyCanvases.beam,
        el("figcaption", {}, el("b", {}, "Radiation beam"), ", aimed with the X-ray cameras. Ringed: the two nodes of the daily check."),
        skyNotes.beam,
      ),
      el(
        "figure",
        { class: "sky" },
        skyCanvases.laser,
        el("figcaption", {}, el("b", {}, "Alignment laser"), ", without the cameras. Ringed: the node of the laser check."),
        skyNotes.laser,
      ),
      el(
        "div",
        { class: "survey-side" },
        el(
          "div",
          { class: "sky-legend" },
          el("span", { class: "ramp", "aria-hidden": "true" }),
          el("span", {}, `Colour and needle length grow with the miss, from 0 to ${SKY_MISS_CAP_MM} mm or more. The rings mark 30\u00b0, 60\u00b0 and 90\u00b0 from straight overhead.`),
        ),
        el(
          "div",
          { class: "gap-block" },
          el(
            "p",
            {},
            el("b", {}, "Stereo gap"),
            " at each of the four markers of the target: how far the lines of sight of the two cameras pass each other (mm).",
          ),
          gapBars,
        ),
        el(
          "p",
          { class: "fine" },
          `These ${inputCount} numbers are all the classifier is given. It sees no test result and no film.`,
        ),
      ),
    ),
  );

  // ------------------------------------------------------------ classifier

  const answerBody = el("div", { class: "answer-body" });
  const answerPanel = el(
    "section",
    { class: "instrument answer-panel", "aria-labelledby": "answer-heading" },
    el(
      "header",
      { class: "instrument-head" },
      el("h2", { id: "answer-heading" }, "The classifier's answer"),
      el(
        "p",
        {},
        `A small neural network reads the survey (${inputCount} numbers) and names one of `,
        String(model.class_count),
        ` classes: no fault, or one of the ${meta.faults.length} faults.`,
      ),
    ),
    el(
      "div",
      { class: "answer-grid" },
      answerBody,
      el(
      "aside",
      { class: "evidence" },
      el("h3", {}, "One answer is an example. The evidence is the held-out test."),
      el(
        "p",
        {},
        "On ",
        count(model.exact.total),
        " simulated surveys it never saw, this network names the exact fault in ",
        b(pctInterval(model.exact)),
        " and the fault or the other member of a pair it confuses in ",
        b(pctInterval(model.group)),
        ". It answers ",
        b(pct(model.answered.value)),
        " of them and leaves ",
        b(pct(model.no_fault_unanswered.value)),
        " of fault-free machines without an answer. ",
        el("a", { href: "#classifier" }, "Judge the classifier"),
        ".",
      ),
    ),
    ),
  );

  // ------------------------------------------------------------ assistant

  const assistantBody = el("div", { class: "assistant-body" });
  const assistantPanel = el(
    "section",
    { class: "instrument assistant-panel", "aria-labelledby": "assistant-heading" },
    el(
      "header",
      { class: "instrument-head" },
      el("h2", { id: "assistant-heading" }, "A language model explains this machine"),
    ),
    assistantBody,
  );

  const bench = el(
    "div",
    { class: "bench" },
    controlBar,
    faultExplanation,
    filmsPanel,
    testsPanel,
    surveyPanel,
    answerPanel,
    assistantPanel,
    el("p", { class: "fine" }, scenarios.scheme),
  );
  root.append(
    el(
      "header",
      { class: "view-head" },
      el(
        "p",
        { class: "lead" },
        "This is a simulated robotic radiosurgery machine with its five routine QA tests and a fault classifier. ",
        "Pick a broken part, move its size, and watch what the tests and the classifier do. The six prepared machines are the place to start.",
      ),
    ),
    el("div", { class: "break-layout" }, rail, bench),
  );

  // ------------------------------------------------------------ drawing

  // What the canvases currently show; eased toward the selected scenario.
  const shown = { films: null, offsets: null, beam: null, laser: null, passed: true };
  let planned = null;
  let animation = 0;
  let requestNumber = 0;
  const decoded = new Map();

  function filmsOf(file, id) {
    if (!decoded.has(id)) {
      const entry = file.scenarios[id];
      decoded.set(
        id,
        entry ? { axial: decodeFilm(entry.axial), sagittal: decodeFilm(entry.sagittal) } : null,
      );
    }
    return decoded.get(id);
  }

  function surveyOf(scenario, key) {
    const values = new Float32Array(scenario.survey[key].length);
    scenario.survey[key].forEach((value, index) => {
      values[index] = value * missStep;
    });
    return values;
  }

  function drawAll() {
    if (!shown.films || !planned) return;
    for (const plane of planes) {
      const axes = plane.name === "axial" ? ["x", "z"] : ["y", "z"];
      const centre = plane.planned_centroid_uv_mm;
      const offset = shown.offsets[plane.name];
      drawFilm(filmCanvases[`${plane.name}-plan`], planned[plane.name], {
        encoding,
        axes,
        planned: centre,
        delivered: null,
        levels: blurLevels,
      });
      drawFilm(filmCanvases[`${plane.name}-delivered`], shown.films[plane.name], {
        encoding,
        axes,
        planned: centre,
        delivered: [centre[0] + offset[0], centre[1] + offset[1]],
        levels: blurLevels,
      });
      drawLoupe(loupeCanvases[plane.name], {
        offset,
        tolerance,
        passed: shown.passed,
        axes,
      });
    }
    drawSky(skyCanvases.beam, shown.beam, { disc, ringed: ballNodes, picked: picked.beam });
    drawSky(skyCanvases.laser, shown.laser, { disc, ringed: [laserNode], picked: picked.laser });
  }

  function lerpInto(target, from, to, t) {
    for (let i = 0; i < target.length; i += 1) target[i] = from[i] + (to[i] - from[i]) * t;
  }

  function easeTo(target) {
    cancelAnimationFrame(animation);
    if (!shown.films || reducedMotion()) {
      shown.films = { axial: target.films.axial.slice(), sagittal: target.films.sagittal.slice() };
      shown.offsets = { axial: [...target.offsets.axial], sagittal: [...target.offsets.sagittal] };
      shown.beam = target.beam.slice();
      shown.laser = target.laser.slice();
      shown.passed = target.passed;
      drawAll();
      return;
    }
    const from = {
      films: { axial: shown.films.axial.slice(), sagittal: shown.films.sagittal.slice() },
      offsets: { axial: [...shown.offsets.axial], sagittal: [...shown.offsets.sagittal] },
      beam: shown.beam.slice(),
      laser: shown.laser.slice(),
    };
    shown.passed = target.passed;
    const startTime = performance.now();
    const frame = (now) => {
      const t = easeInOut(clamp((now - startTime) / EASE_MS, 0, 1));
      for (const name of ["axial", "sagittal"]) {
        lerpInto(shown.films[name], from.films[name], target.films[name], t);
        lerpInto(shown.offsets[name], from.offsets[name], target.offsets[name], t);
      }
      lerpInto(shown.beam, from.beam, target.beam, t);
      lerpInto(shown.laser, from.laser, target.laser, t);
      drawAll();
      if (t < 1) animation = requestAnimationFrame(frame);
    };
    animation = requestAnimationFrame(frame);
  }

  async function showCanvases(scenario) {
    requestNumber += 1;
    const request = requestNumber;
    let file;
    try {
      const noFault = await data.loadFilms("no_fault");
      if (!planned) {
        planned = { axial: decodeFilm(noFault.planned.axial), sagittal: decodeFilm(noFault.planned.sagittal) };
      }
      file = scenario.fault ? await data.loadFilms(scenario.fault) : noFault;
    } catch (error) {
      filmProblem.hidden = false;
      filmProblem.textContent = `The films of this scenario could not be loaded (${error.message}).`;
      return;
    }
    if (request !== requestNumber) return;
    const films = filmsOf(file, scenario.id);
    const readable = films && scenario.end_to_end.readable;
    filmProblem.hidden = Boolean(readable);
    if (!readable) {
      filmProblem.textContent =
        scenario.end_to_end.problem || "The films of this delivery could not be read, so the test counts as failed.";
    }
    easeTo({
      films: films || planned,
      offsets: readable ? scenario.end_to_end.film_offsets_mm : { axial: [0, 0], sagittal: [0, 0] },
      beam: surveyOf(scenario, "beam"),
      laser: surveyOf(scenario, "laser"),
      passed: scenario.end_to_end.passed,
    });
  }

  // ------------------------------------------------------------ text panels

  function renderControlBar(scenario) {
    const fault = scenario.fault ? faultByKey.get(scenario.fault) : null;
    faultTitle.textContent = fault ? fault.label : meta.no_fault.label;
    faultTechnical.textContent = fault
      ? `Technical name: ${fault.technical}. One example machine, seed ${scenarios.seed}.`
      : `One example machine, seed ${scenarios.seed}.`;
    faultExplanation.textContent = fault ? fault.explanation : meta.no_fault.explanation;
    slider.disabled = !fault;
    if (fault) {
      slider.value = String(scenario.step);
      slider.setAttribute("aria-valuetext", magnitudeText(scenario.magnitude, fault.unit));
      sliderValue.textContent = magnitudeText(scenario.magnitude, fault.unit);
      sliderRange.textContent = `From ${magnitudeText(fault.magnitudes[1], fault.unit)} to ${magnitudeText(
        fault.max_magnitude,
        fault.unit,
      )} in ten steps. Unit: ${fault.unit_wording}.`;
    } else {
      sliderValue.textContent = "none";
      sliderRange.textContent = "Nothing is broken. Pick a fault to set its size.";
    }

    const e2e = scenario.end_to_end;
    const failedCount = scenario.failed_tests.length;
    const verdict = scenario.classifier ? VERDICTS[scenario.classifier.verdict] : null;
    const testCount = scenario.qa.length;
    summary.replaceChildren(
      el(
        "div",
        { class: "summary-cell" },
        el("span", { class: "summary-label" }, "Dose centre off plan"),
        el(
          "span",
          { class: "summary-value" },
          e2e.readable ? mm(e2e.total_mm) : "unreadable",
          " ",
          stamp(e2e.passed),
        ),
      ),
      el(
        "div",
        { class: "summary-cell" },
        el("span", { class: "summary-label" }, "Routine tests"),
        el(
          "span",
          { class: "summary-value" },
          failedCount ? `${failedCount} of ${testCount} fail` : `all ${testCount} pass`,
          " ",
          el(
            "span",
            { class: "pips", "aria-hidden": "true" },
            scenario.qa.map((reading) => el("span", { class: `pip pip-${reading.passed ? "pass" : "fail"}` })),
          ),
        ),
      ),
      el(
        "div",
        { class: "summary-cell" },
        el("span", { class: "summary-label" }, "Classifier"),
        el(
          "span",
          { class: "summary-value" },
          verdict ? el("span", { class: `stamp stamp-${verdict.kind}` }, verdict.label) : "no survey",
        ),
      ),
    );
  }

  function renderReadouts(scenario) {
    const e2e = scenario.end_to_end;
    if (!e2e.readable) {
      offsetReadout.replaceChildren(el("p", {}, "The films could not be read."));
      blurReadout.replaceChildren();
      return;
    }
    offsetReadout.replaceChildren(
      el("span", { class: "readout-label" }, "Dose centre off plan"),
      el("span", { class: "readout-value" }, fixed2(e2e.total_mm), el("span", { class: "unit" }, " mm")),
      stamp(e2e.passed),
      el(
        "span",
        { class: "readout-detail" },
        `tolerance ${mm(e2e.tolerance_mm)} \u00b7 x ${signed(e2e.offset_mm[0])}, y ${signed(e2e.offset_mm[1])}, z ${signed(
          e2e.offset_mm[2],
        )} mm`,
      ),
    );
    const rise = e2e.blur_mm - e2e.planned_blur_mm;
    blurReadout.replaceChildren(
      el("span", { class: "readout-label" }, "Width of the dose edge (blur)"),
      el("span", { class: "readout-value" }, fixed2(e2e.blur_mm), el("span", { class: "unit" }, " mm")),
      el(
        "span",
        { class: "readout-detail" },
        `plan ${mm(e2e.planned_blur_mm)} \u00b7 ${signed(rise)} mm \u00b7 measured between the ${levelWords[0]} and the ${levelWords[1]} isodose lines`,
      ),
    );
  }

  function fixed2(value) {
    return value.toFixed(2);
  }

  function coverageLine(scenario, testIndex) {
    const trials = coverage.trial_counts[testIndex];
    if (!scenario.fault) {
      return {
        share: 0,
        text: [
          "Without a fault it failed on ",
          b(`${coverage.false_alarm.count[testIndex]} of ${trials}`),
          ` simulated machines (false-alarm rate below ${pct(coverage.false_alarm.upper_bound[testIndex])}).`,
        ],
      };
    }
    const row = coverageByKey.get(scenario.fault);
    const failed = row.failed[scenario.step][testIndex];
    const share = row.probability[scenario.step][testIndex];
    const low = row.low[scenario.step][testIndex];
    const high = row.high[scenario.step][testIndex];
    return {
      share,
      text: [
        "Over many machines with this fault at this size it fails on ",
        b(`${failed} of ${trials}`),
        ` (${pct(share)}, interval ${pct(low)} to ${pct(high)}).`,
      ],
    };
  }

  function renderTests(scenario) {
    testsGrid.replaceChildren(
      ...meta.tests.map((test, index) => {
        const reading = scenario.qa[index];
        const used = reading.readable ? toleranceUsed(reading, test) : GAUGE_SPAN;
        const width = clamp(used / GAUGE_SPAN, 0, 1) * 100;
        const preferred = test.settings.preferred_mm;
        const line = coverageLine(scenario, index);
        const reliably = line.share >= coverage.detection_level;
        const digits = test.unit === "%" ? 1 : 2;
        const extras = [];
        if (reading.rms_mm !== null) {
          extras.push(
            `Largest miss of a node. RMS (root mean square, a typical size of all the misses): ${mm(
              reading.rms_mm,
            )}, limit ${mm(reading.rms_tolerance_mm)}.`,
          );
        }
        if (preferred !== undefined && reading.within_preferred !== null) {
          extras.push(
            reading.within_preferred
              ? `Within the preferred level of ${mm(preferred, 1)}.`
              : `Outside the preferred level of ${mm(preferred, 1)}.`,
          );
        }
        return el(
          "article",
          { class: `test test-${reading.passed ? "pass" : "fail"}` },
          el(
            "header",
            {},
            el("span", { class: "chip" }, frequency(test)),
            el("h3", {}, test.label),
            el("p", { class: "tech" }, technicalName(test)),
          ),
          el(
            "div",
            { class: "reading" },
            el(
              "span",
              { class: "reading-value" },
              reading.readable ? reading.value.toFixed(digits) : "unreadable",
              reading.readable ? el("span", { class: "unit" }, ` ${reading.unit}`) : null,
            ),
            stamp(reading.passed),
          ),
          el(
            "div",
            { class: "gauge", "aria-hidden": "true" },
            el("span", { class: "gauge-fill", style: `width:${width.toFixed(1)}%` }),
            used > GAUGE_SPAN ? el("span", { class: "gauge-over" }) : null,
            preferred !== undefined
              ? el("span", {
                  class: "gauge-preferred",
                  style: `left:${((preferred / reading.tolerance / GAUGE_SPAN) * 100).toFixed(1)}%`,
                })
              : null,
            el("span", { class: "gauge-limit", style: `left:${(100 / GAUGE_SPAN).toFixed(1)}%` }),
          ),
          el(
            "p",
            { class: "limit" },
            test.passes === "above"
              ? `passes above ${trim(reading.tolerance)} ${reading.unit}; the bar shows the shortfall from 100 %`
              : `passes below ${mm(reading.tolerance)}`,
          ),
          el("p", { class: "what" }, sentenceCase(testDescription(test)), extras.length ? ` ${extras.join(" ")}` : ""),
          el(
            "div",
            { class: `catch catch-${reliably ? "yes" : "no"}` },
            el(
              "span",
              { class: "meter", "aria-hidden": "true" },
              el("span", { class: "meter-fill", style: `width:${(line.share * 100).toFixed(1)}%` }),
              el("span", { class: "meter-level", style: `left:${coverage.detection_level * 100}%` }),
            ),
            el("p", {}, line.text),
          ),
        );
      }),
    );
  }

  function renderGaps(scenario) {
    gapBars.replaceChildren(
      ...scenario.survey.stereo_gap_mm.map((gap, index) => {
        const width = (clamp(Math.abs(gap) / GAP_SPAN_MM, 0, 1) * 50).toFixed(1);
        return el(
          "div",
          { class: "gap" },
          el("span", { class: "gap-name" }, `marker ${index + 1}`),
          el(
            "span",
            { class: "gap-track", "aria-hidden": "true" },
            el("span", {
              class: "gap-fill",
              style: gap >= 0 ? `left:50%;width:${width}%` : `right:50%;width:${width}%`,
            }),
          ),
          el("span", { class: "gap-value" }, signed(gap, 3)),
        );
      }),
    );
  }

  function describeNode(kind, node, scenario) {
    if (node === null) {
      return kind === "beam"
        ? "Move the pointer over a node, or select the map and press the arrow keys, to read its miss."
        : "The laser does not use the cameras, so imaging faults leave this map as it is. The arrow keys read its nodes as well.";
    }
    const values = scenario.survey[kind];
    const size = Math.hypot(values[2 * node], values[2 * node + 1]) * missStep;
    return `Node ${node + 1} of ${meta.nodes.count}: misses by ${mm(size)}.`;
  }

  function renderSkyNotes(scenario) {
    for (const kind of ["beam", "laser"]) skyNotes[kind].textContent = describeNode(kind, picked[kind], scenario);
  }

  function renderAnswer(scenario) {
    const answer = scenario.classifier;
    if (!answer) {
      answerBody.replaceChildren(el("p", {}, "This scenario has no survey, so the classifier was not asked."));
      return;
    }
    const verdict = VERDICTS[answer.verdict];
    const first = answer.top[0];
    const others = answer.group.slice(1).map(labelOf);
    const sentence = {
      right: [`It names the fault that was injected: ${labelOf(answer.injected)}.`],
      same_group: [
        `It names \u201c${labelOf(first.key)}\u201d. The injected fault is \u201c${labelOf(
          answer.injected,
        )}\u201d, the other member of a pair that this network confuses.`,
      ],
      wrong: [`It names \u201c${labelOf(first.key)}\u201d. The injected fault is \u201c${labelOf(answer.injected)}\u201d.`],
      no_answer: [
        `It declines to answer. Its most probable class is \u201c${labelOf(first.key)}\u201d; the injected one is \u201c${labelOf(
          answer.injected,
        )}\u201d.`,
      ],
    }[answer.verdict];

    const notes = [];
    if (others.length) {
      notes.push(
        el(
          "p",
          { class: "note" },
          "This network does not reliably tell its answer apart from: ",
          others.join(", "),
          ". Together they have a probability of ",
          b(pct(answer.group_probability)),
          ", so read the answer as one of these.",
        ),
      );
    }
    notes.push(
      el(
        "p",
        { class: "note" },
        answer.abstains
          ? [
              "Why it declines: the probability of its answer",
              others.length ? " and the fault it confuses with it" : "",
              " is ",
              b(pct(answer.group_probability)),
              ", below the ",
              b(pct(scenarios.classifier.answer_threshold)),
              ` it needs. That level was set on validation data so that ${pct(
                data.classifier.abstention.target_accuracy,
                0,
              )} of the answers there name the right fault or pair; the target was fixed before the run.`,
            ]
          : [
              "It answers because that probability, ",
              b(pct(answer.group_probability)),
              ", reaches the ",
              b(pct(scenarios.classifier.answer_threshold)),
              " it needs. Below that level it declines.",
            ],
      ),
    );
    if (!answer.within_training_range) {
      notes.push(
        el(
          "p",
          { class: "note note-warn" },
          `This fault is at ${pct(scenario.magnitude / faultByKey.get(scenario.fault).max_magnitude, 0)} of its range. The network was trained on faults from ${pct(
            scenarios.classifier.lower_fraction,
            0,
          )} of the range upward, so this size is outside what it has seen.`,
        ),
      );
    }

    answerBody.replaceChildren(
      el(
        "div",
        { class: "verdict" },
        el("span", { class: `stamp stamp-large stamp-${verdict.kind}` }, verdict.label),
        el("p", {}, sentence),
      ),
      el(
        "ol",
        { class: "candidates" },
        answer.top.map((candidate) =>
          el(
            "li",
            { class: candidate.key === answer.injected ? "candidate is-true" : "candidate" },
            el(
              "span",
              { class: "candidate-name" },
              labelOf(candidate.key),
              el("span", { class: "tech" }, ` ${technicalOf(candidate.key)}`),
              candidate.key === answer.injected ? el("span", { class: "tag" }, "injected") : null,
            ),
            el("span", { class: "candidate-value" }, pct(candidate.probability)),
            el(
              "span",
              { class: "candidate-bar", "aria-hidden": "true" },
              el("span", { style: `width:${(candidate.probability * 100).toFixed(1)}%` }),
            ),
          ),
        ),
      ),
      ...notes,
    );
  }

  // Corrections of the project's reviewer to the recorded answers, by
  // scenario id. A recording is never edited. Each answer was compared,
  // number by number and statement by statement, with the document the
  // model was given; a scenario that is not listed here had no discrepancy.
  // The numbers in the corrections are read from the data files.
  function corrections(scenario) {
    const e2e = scenario.end_to_end;
    const dose = meta.tests.findIndex((test) => test.key === "delivery_qa");
    const laser = meta.tests.findIndex((test) => test.key === "laser_coincidence");
    const gamma = meta.tests[dose].settings.gamma;
    const doseRule = `a point agrees when the delivered dose differs from the planned dose by no more than ${trim(gamma.dose_percent)} % of the largest planned dose on that film, or when the same dose is found within ${trim(gamma.distance_mm)} mm (the gamma index, which combines the two limits)`;
    const answer = scenario.classifier;
    if (scenario.id === "encoder_offset_joint_1-05") {
      const fault = faultByKey.get(scenario.fault);
      const row = coverageByKey.get(scenario.fault);
      const laserFaults = coverage.faults
        .filter((entry) => entry.failed.some((counts) => counts[laser] > 0))
        .map((entry) => `\u201c${labelOf(entry.key)}\u201d`);
      return [
        `The answer says that the dose pattern check \u201ccompares the shape of the dose, not its exact position\u201d. In this simulator the check compares the delivered films with the planned films point by point, and ${doseRule}. The dose centre is ${mm(
          e2e.total_mm,
        )} off the plan here, less than that distance. With this fault at ${magnitudeText(fault.max_magnitude, fault.unit)} the check fails on ${
          row.failed[row.failed.length - 1][dose]
        } of ${coverage.trial_counts[dose]} simulated machines, so it does react to position.`,
        `The answer says that the laser pointer check does not show the fault because it uses one arm position. That reason is the model's own and is not in the document it was given. The check measures the distance between the alignment laser and the radiation beam, which the arm carries together, and its reading is the same to a hundredth of a millimetre with and without this fault (${mm(
          scenario.qa[laser].value,
        )} against ${mm(byId.get("no_fault").qa[laser].value)}). In the coverage study it fails only for ${laserFaults.join(" and ")}.`,
      ];
    }
    if (scenario.id === "thermal_expansion-08") {
      return [
        "The answer calls the arm path check the only test that checks every beam position. The full treatment rehearsal and the dose pattern check also deliver the whole plan, from every beam position, but they read the summed dose on two films. The arm path check is the only test that measures the miss of each position by itself.",
      ];
    }
    if (scenario.id === "tool_offset-05") {
      return [
        `The answer says that the probability of the first candidate falls below a bar of about 92 % for naming a single fault. For a fault that the classifier confuses with another, the bar is not applied to that fault alone. The classifier answers when the probability of its answer together with the other fault of the pair reaches ${pct(
          scenarios.classifier.answer_threshold,
        )}, and here that sum rounds to ${pct(answer.group_probability)}, so it did answer. As the recorded text goes on to say, the answer is to be read as one of the two faults.`,
      ];
    }
    if (scenario.id === "registration_bias-04") {
      return [
        `The answer lists the dose pattern check among the checks that do not use the cameras. In this simulator that check reads films of a delivery made under camera guidance, as the full treatment rehearsal does. In its comparison ${doseRule}, and the dose centre is ${mm(
          e2e.total_mm,
        )} off the plan here.`,
      ];
    }
    return [];
  }

  function reviewNote(scenario) {
    const found = CORRECTED_ANSWERS.includes(scenario.id) ? corrections(scenario) : [];
    return el(
      "aside",
      { class: "review-note" },
      el("h3", {}, "Reviewer's note, added by the project. It is not part of the recorded answer."),
      el(
        "p",
        {},
        "A reviewer (an AI agent, not a person) compared every number and statement of this answer with the document the model was given. ",
        found.length
          ? `The numbers agree with the document. ${
              found.length === 1 ? "One statement needs" : found.length === 2 ? "Two statements need" : `${found.length} statements need`
            } a correction:`
          : "No discrepancy was found.",
      ),
      found.length ? el("ul", {}, found.map((text) => el("li", {}, text))) : null,
    );
  }

  function renderAssistant(scenario) {
    const entry = recorded.find((item) => item.scenario === scenario.id);
    const jumps = recorded
      .filter((item) => item.scenario !== scenario.id)
      .map((item) =>
        el(
          "button",
          { type: "button", class: "jump", onclick: () => select(item.scenario) },
          item.title,
        ),
      );
    const provenance = [
      "The explanations were recorded ahead of time through the project's own code and are not generated live on this page. ",
      "They are the second recording; the first was discarded, and ",
      el("a", { href: "#trust" }, "Trust and limits"),
      " says why.",
    ];
    if (entry) {
      assistantBody.replaceChildren(
        el(
          "p",
          { class: "recorded-label" },
          "Recorded answer of the language model ",
          el("code", {}, entry.model),
          `, recorded on ${entry.recorded_on}. `,
          provenance,
          ` The model was given the numbers of this machine as one document and the question \u201c${entry.question}\u201d`,
        ),
        el("blockquote", { class: "recorded" }, recordedText(entry.answer)),
        reviewNote(scenario),
        jumps.length
          ? el("div", { class: "jumps" }, el("span", {}, "Other machines with a recorded explanation:"), jumps)
          : null,
      );
    } else if (recorded.length) {
      assistantBody.replaceChildren(
        el(
          "p",
          {},
          "No explanation was recorded for this machine. Recorded explanations exist for ",
          String(recorded.length),
          recorded.length === 1 ? " machine. " : " machines. ",
          provenance,
        ),
        el("div", { class: "jumps" }, el("span", {}, "Jump to one:"), jumps),
      );
    } else {
      assistantBody.replaceChildren(
        el(
          "p",
          {},
          "The local dashboard has an optional assistant that explains a machine's results in plain language. ",
          "Its answers for the six starting machines are meant to appear here as recorded text, with the model name and the recording date. ",
          "None has been recorded in this copy of the data, and this page never calls a language model.",
        ),
      );
    }
  }

  function renderSelection(scenario) {
    for (const [key, button] of faultButtons) {
      const active = key === (scenario.fault || "no_fault");
      button.classList.toggle("is-active", active);
      button.setAttribute("aria-pressed", String(active));
    }
    scenarios.stories.forEach((story, index) => {
      const active = story.scenario === scenario.id;
      storyButtons[index].classList.toggle("is-active", active);
      storyButtons[index].setAttribute("aria-pressed", String(active));
    });
  }

  function select(id) {
    const scenario = byId.get(id);
    if (!scenario) return;
    current = scenario;
    state.scenario = id;
    picked = { beam: null, laser: null };
    renderSelection(scenario);
    renderControlBar(scenario);
    renderReadouts(scenario);
    renderTests(scenario);
    renderGaps(scenario);
    renderSkyNotes(scenario);
    renderAnswer(scenario);
    renderAssistant(scenario);
    showCanvases(scenario);
    api.changed();
  }

  // A machine picked from the list. On a narrow screen the list lies above
  // the instruments, so the page moves to the result of the pick.
  function pick(id) {
    select(id);
    if (window.matchMedia(WIDE_LAYOUT).matches) return;
    controlBar.scrollIntoView({ block: "start", behavior: reducedMotion() ? "auto" : "smooth" });
  }

  for (const kind of ["beam", "laser"]) {
    const canvas = skyCanvases[kind];
    canvas.addEventListener("pointermove", (event) => {
      const node = pickNode(canvas, disc, event.clientX, event.clientY);
      if (node === picked[kind]) return;
      picked[kind] = node;
      renderSkyNotes(current);
      drawAll();
    });
    canvas.addEventListener("pointerleave", () => {
      picked[kind] = null;
      renderSkyNotes(current);
      drawAll();
    });
    // The same readout by keyboard: the arrow keys step through the nodes.
    canvas.addEventListener("keydown", (event) => {
      const last = meta.nodes.count - 1;
      const steps = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 };
      let node;
      if (event.key in steps) {
        node = picked[kind] === null ? (steps[event.key] > 0 ? 0 : last) : clamp(picked[kind] + steps[event.key], 0, last);
      } else if (event.key === "Home") node = 0;
      else if (event.key === "End") node = last;
      else if (event.key === "Escape") node = null;
      else return;
      event.preventDefault();
      picked[kind] = node;
      renderSkyNotes(current);
      drawAll();
    });
    canvas.addEventListener("blur", () => {
      if (picked[kind] === null) return;
      picked[kind] = null;
      renderSkyNotes(current);
      drawAll();
    });
  }

  onResize(filmsPanel, drawAll);
  onResize(surveyPanel, drawAll);
  onThemeChange(drawAll);
  select(current.id);

  return { select, show: drawAll };
}
