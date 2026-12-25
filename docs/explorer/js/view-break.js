// View 1, "Break the machine": pick a broken part and its size, and watch
// the machine deliver its plan on the stage. The verdict line says where the
// dose lands, how many routine tests notice and what the classifier answers
// for that precomputed machine. The dose films open in a dialog; the tests,
// the classifier and the deep-dive material are in a side panel.

import { LOUPE_HALF_MM, decodeFilm, drawFilm, drawLoupe } from "./film.js";
import { drawSky, nodeDisc, pickNode, SKY_MISS_CAP_MM } from "./skymap.js";
import { MISS_SCALE, createStage } from "./stage.js";
import {
  FAULT_GROUPS,
  clamp,
  easeInOut,
  el,
  frequency,
  magnitudeText,
  mark,
  mm,
  onResize,
  onThemeChange,
  pct,
  reducedMotion,
  signed,
  trim,
} from "./util.js";

// ---- presentation choices ----
// Duration of the one animation of the page: films and node maps easing
// from one machine to the next.
const EASE_MS = 380;
// Scale of the four stereo-gap bars, in mm (the largest gap among the
// scenarios is 4.9 mm).
const GAP_SPAN_MM = 5;
// The machine shown when the page opens: a fault that the tests catch.
export const OPENING_SCENARIO = "encoder_offset_joint_1-05";
// The size a part is set to when it is picked from the list: mid-range.
const OPENING_STEP = 5;
// Time of the side panel's slide, in ms (the style sheet uses the same).
const PANEL_MS = 180;

// Short names of the prepared machines in the "Try" line, by scenario id.
// The machine with nothing broken is the first option of the list of parts.
const TRY_NAMES = {
  "encoder_offset_joint_1-05": "A caught fault",
  "thermal_expansion-08": "Only the yearly test",
  "tool_offset-05": "A look-alike pair",
  "registration_bias-04": "No classifier answer",
  "registration_noise-10": "Blur without a shift",
};

// The two films, named by where they are seen from. The axial film spans
// side to side and up; the sagittal film spans head to foot and up.
const FILM_NAMES = {
  axial: { title: "End view", long: "seen from the end of the couch" },
  sagittal: { title: "Side view", long: "seen from the side of the couch" },
};

// What each routine test does, in one sentence, by test key.
const TEST_WORDS = {
  ball_target:
    "Two beams are aimed at a ball with the X-ray cameras. The reading is their miss of its centre against a stored reference.",
  end_to_end:
    "The whole plan is delivered to a test object holding two films. The reading is the distance of the dose centre from the plan.",
  laser_coincidence:
    "The distance at the target between the alignment laser and the radiation beam, at one arm position and without the cameras.",
  path_verification:
    "Without the cameras, the laser is pointed from every beam position. The reading is the largest miss of the target centre.",
  delivery_qa:
    "The delivered films are compared point by point with the planned films. The reading is the share of points that agree.",
};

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
  const labelOf = (key) => (key === "no_fault" ? "Nothing broken" : faultByKey.get(key).label);
  const encoding = scenarios.films;
  const planes = encoding.planes;
  const disc = nodeDisc(meta.nodes.source_mm);
  const missStep = scenarios.survey.miss_step_mm;
  const recorded = (answers || []).filter((entry) => entry.answer !== null && byId.has(entry.scenario));
  const blurLevels = scenarios.end_to_end.blur_levels;
  const outlineLevel = blurLevels[1];
  const tolerance = scenarios.end_to_end.tolerance_mm;
  const firstSurvey = scenarios.scenarios[0].survey;
  const inputCount = firstSurvey.beam.length + firstSurvey.laser.length + firstSurvey.stereo_gap_mm.length;
  const testCount = meta.tests.length;

  let current = byId.get(state.scenario) || byId.get(OPENING_SCENARIO);
  let picked = { beam: null, laser: null };

  // ------------------------------------------------------------ controls

  const partSelect = el(
    "select",
    {
      id: "part",
      onchange: () => {
        const key = partSelect.value;
        select(key === "no_fault" ? "no_fault" : scenarioId(key, OPENING_STEP));
      },
    },
    el("option", { value: "no_fault" }, "Nothing broken"),
    FAULT_GROUPS.map((group) =>
      el(
        "optgroup",
        { label: group.name },
        group.keys.map((key) => el("option", { value: key }, faultByKey.get(key).label)),
      ),
    ),
  );
  const sizeSlider = el("input", {
    type: "range",
    id: "size",
    min: "1",
    max: "10",
    step: "1",
    oninput: () => {
      if (current.fault) select(scenarioId(current.fault, Number(sizeSlider.value)));
    },
  });
  const sizeValue = el("output", { class: "size-value", for: "size" });
  const tryLinks = scenarios.stories
    .filter((story) => TRY_NAMES[story.scenario])
    .map((story) =>
      el(
        "a",
        {
          href: "#break",
          // The data file says "annual"; the page says "yearly" everywhere.
          title: story.title.replace("annual", "yearly"),
          data: { scenario: story.scenario },
          onclick: (event) => {
            event.preventDefault();
            select(story.scenario);
          },
        },
        TRY_NAMES[story.scenario],
      ),
    );

  const controls = el(
    "div",
    { class: "controls" },
    el("div", { class: "field" }, el("label", { for: "part" }, "Broken part"), partSelect),
    el("div", { class: "field field-size" }, el("label", { for: "size" }, "Size"), sizeSlider, sizeValue),
    el("p", { class: "try" }, el("span", {}, "Try"), tryLinks),
  );

  const verdict = el("p", { class: "verdict", "aria-live": "polite" });

  // ------------------------------------------------------------ stage

  const doseButton = el("button", { type: "button", class: "stage-button", "aria-haspopup": "dialog" }, "Inspect dose views");
  const panelButton = el(
    "button",
    { type: "button", class: "stage-button", "aria-expanded": "false", "aria-controls": "details-panel" },
    "Metrics & paper details",
  );
  const stageHost = el("div", { class: "stage" }, el("div", { class: "stage-buttons" }, doseButton, panelButton));
  const stage = createStage(stageHost, meta, {
    sizeText: (scenario) => magnitudeText(scenario.magnitude, faultByKey.get(scenario.fault).unit),
  });

  // ------------------------------------------------------------ dose

  const filmCanvases = {};
  const loupeCanvases = {};
  const filmFigures = planes.map((plane) => {
    const name = FILM_NAMES[plane.name];
    filmCanvases[plane.name] = el("canvas", {
      class: "film",
      role: "img",
      "aria-label": `Delivered dose on the film ${name.long}, with the planned outline dashed`,
    });
    loupeCanvases[plane.name] = el("canvas", {
      class: "loupe",
      role: "img",
      "aria-label": `Magnified: the dose centre on the film ${name.long} against the ${tolerance} mm limit`,
    });
    return el("figure", {}, el("figcaption", {}, name.title), filmCanvases[plane.name], loupeCanvases[plane.name]);
  });
  const doseLines = el("dl", { class: "lines" });
  const filmProblem = el("p", { class: "problem", role: "alert" });
  filmProblem.hidden = true;

  const doseClose = el("button", { type: "button", class: "close-button" }, "Close");
  const dosePanel = el(
    "dialog",
    { class: "dose-dialog", "aria-labelledby": "dose-heading" },
    el("div", { class: "panel-head" }, el("h2", { id: "dose-heading" }, "Dose views"), doseClose),
    el("p", { class: "caption" }, "Solid outline: delivered. Dashed: planned. The circles magnify the centre against the limit."),
    el("div", { class: "films" }, filmFigures),
    filmProblem,
    doseLines,
  );

  const howToRead = el(
    "details",
    {},
    el("summary", {}, "How to read this"),
    el(
      "p",
      {},
      `The stage: the arm carries the radiation source through the ${meta.nodes.count} planned beam positions. Dashed: the planned beam, aimed at the target centre. Solid: the beam as the simulated survey of this machine delivered it, its miss drawn ${MISS_SCALE} times larger. The circle at the side collects where each beam passed the target, seen along the beam. The room, the arm's pose and the order of the positions are schematic.`,
    ),
    el("h4", {}, "Dose views"),
    el("p", {}, "A test object with two films inside receives the whole plan. A stronger tone means more dose."),
    el("p", {}, `End view: ${FILM_NAMES.axial.long}. Side view: ${FILM_NAMES.sagittal.long}.`),
    el("p", {}, `Each outline joins the points with ${pct(outlineLevel, 0)} of the largest dose on its film. The cross is the planned dose centre.`),
    el(
      "p",
      {},
      `Each circle magnifies ${LOUPE_HALF_MM} mm around that centre. Its dashed ring is the ${mm(tolerance)} limit, to scale.`,
    ),
    el("p", {}, "The test compares the distance in three dimensions, combined from both films."),
    el("p", {}, `The edge width is measured between ${pct(blurLevels[0], 0)} and ${pct(blurLevels[1], 0)} of the largest dose.`),
    el("p", {}, "Every machine here is one simulated example machine with its everyday errors. Only the broken part and its size change."),
  );

  // ------------------------------------------------------------ tests

  const testRows = el("ul", { class: "tests" });
  const testNotes = el("dl", { class: "notes" });
  const testsPanel = el(
    "section",
    { class: "panel-section", "aria-labelledby": "tests-heading" },
    el("h2", { id: "tests-heading" }, "Tests"),
    el("p", { class: "caption" }, "The five routine tests, read on this one example machine."),
    testRows,
    el("p", {}, el("a", { href: "#coverage" }, "How often does each test catch it?")),
    el("details", {}, el("summary", {}, "What each test does"), testNotes),
  );

  // ------------------------------------------------------------ classifier

  const answerBody = el("div", { class: "answer" });
  const answerPanel = el(
    "section",
    { class: "panel-section", "aria-labelledby": "answer-heading" },
    el("h2", { id: "answer-heading" }, "Classifier"),
    el("p", { class: "caption" }, "It reads a simulated survey of every beam position, not the tests."),
    answerBody,
    el("p", {}, el("a", { href: "#classifier" }, "How often is it right?")),
  );

  // ------------------------------------------------------------ node survey

  const skyCanvases = {
    beam: el("canvas", {
      class: "sky",
      role: "img",
      tabindex: "0",
      "aria-label": `Miss of the radiation beam at each of the ${meta.nodes.count} beam positions. The arrow keys step through them.`,
    }),
    laser: el("canvas", {
      class: "sky",
      role: "img",
      tabindex: "0",
      "aria-label": `Miss of the alignment laser at each of the ${meta.nodes.count} beam positions. The arrow keys step through them.`,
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
    "details",
    {},
    el("summary", {}, "What the classifier measured"),
    el(
      "div",
      { class: "survey" },
      el("figure", {}, el("figcaption", {}, "Radiation beam, aimed with the X-ray cameras"), skyCanvases.beam, skyNotes.beam),
      el("figure", {}, el("figcaption", {}, "Alignment laser, without the cameras"), skyCanvases.laser, skyNotes.laser),
      el(
        "div",
        { class: "survey-text" },
        el(
          "p",
          {},
          `Each dot is one of ${meta.nodes.count} beam positions, seen from above the target. Its needle shows how far that beam misses.`,
        ),
        el(
          "p",
          {},
          `Colour and length grow with the miss, up to ${SKY_MISS_CAP_MM} mm. Ringed positions are the ones a routine test uses.`,
        ),
        el("p", {}, "Stereo gap at the four markers of the target: how far the two cameras' lines of sight pass each other."),
        gapBars,
        el(
          "p",
          {},
          `These ${inputCount} numbers are all the classifier is given. Such a survey is simulated and is not a routine QA test.`,
        ),
      ),
    ),
  );

  // ------------------------------------------------------------ recorded explanation

  const assistantBody = el("div", { class: "explanation" });
  const assistantPanel = el(
    "details",
    {},
    el("summary", {}, "A language model's recorded explanation of this machine"),
    assistantBody,
  );

  // ------------------------------------------------------------ side panel

  const panelClose = el("button", { type: "button", class: "close-button" }, "Close");
  const deepLinks = el(
    "nav",
    { id: "views", class: "deep-links", "aria-label": "Views" },
    el("a", { href: "#coverage" }, "What the tests catch"),
    el("a", { href: "#classifier" }, "The classifier"),
    el("a", { href: "#budget" }, "Error budget"),
    el("a", { href: "#trust" }, "Trust and limits"),
    el("a", { href: "https://github.com/AJAKsecretAgent/RadoTester/tree/SlayHacks" }, "Code and documentation"),
  );
  const sidePanel = el(
    "aside",
    { class: "side-panel", id: "details-panel", "aria-labelledby": "details-heading", tabindex: "-1" },
    el("div", { class: "panel-head" }, el("h2", { id: "details-heading" }, "Metrics & paper details"), panelClose),
    testsPanel,
    answerPanel,
    el("section", { class: "panel-section panel-more", "aria-label": "More about this machine" }, surveyPanel, assistantPanel, howToRead),
    el("section", { class: "panel-section", "aria-labelledby": "deep-heading" }, el("h2", { id: "deep-heading" }, "Deep dive"), deepLinks),
  );
  sidePanel.hidden = true;

  root.append(el("h1", { class: "visually-hidden" }, "Break the machine"), controls, verdict, stageHost, dosePanel, sidePanel);

  // ------------------------------------------------------------ opening and closing

  doseButton.addEventListener("click", () => {
    dosePanel.showModal();
    doseClose.focus();
    drawAll();
  });
  doseClose.addEventListener("click", () => dosePanel.close());
  // A click on the backdrop, outside the dialog's box, closes it.
  dosePanel.addEventListener("click", (event) => {
    if (event.target !== dosePanel) return;
    const box = dosePanel.getBoundingClientRect();
    const inside =
      event.clientX >= box.left && event.clientX <= box.right && event.clientY >= box.top && event.clientY <= box.bottom;
    if (!inside) dosePanel.close();
  });
  dosePanel.addEventListener("close", () => doseButton.focus());

  let panelTimer = 0;
  function openPanel() {
    clearTimeout(panelTimer);
    sidePanel.hidden = false;
    panelButton.setAttribute("aria-expanded", "true");
    // The next frame, so that the slide-in runs from the closed position.
    requestAnimationFrame(() => {
      sidePanel.classList.add("is-open");
      drawAll();
    });
    panelClose.focus({ preventScroll: true });
  }
  function closePanel(returnFocus = true) {
    if (sidePanel.hidden) return;
    sidePanel.classList.remove("is-open");
    panelButton.setAttribute("aria-expanded", "false");
    panelTimer = setTimeout(() => {
      sidePanel.hidden = true;
    }, reducedMotion() ? 0 : PANEL_MS);
    if (returnFocus) panelButton.focus({ preventScroll: true });
  }
  panelButton.addEventListener("click", () => (sidePanel.hidden ? openPanel() : closePanel()));
  panelClose.addEventListener("click", () => closePanel());
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !sidePanel.hidden && !dosePanel.open && !root.hidden) {
      if (event.target.closest?.(".sky")) return;
      closePanel();
    }
  });

  // ------------------------------------------------------------ drawing

  // What the canvases currently show; eased toward the selected machine.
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
      drawFilm(filmCanvases[plane.name], shown.films[plane.name], {
        encoding,
        level: outlineLevel,
        plan: planned[plane.name],
        planned: plane.planned_centroid_uv_mm,
      });
      drawLoupe(loupeCanvases[plane.name], {
        offset: shown.offsets[plane.name],
        tolerance,
        passed: shown.passed,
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
      if (request !== requestNumber) return;
      filmProblem.hidden = false;
      filmProblem.textContent = `The films of this machine could not be loaded (${error.message}). Reload the page.`;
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

  // ------------------------------------------------------------ text

  function renderControls(scenario) {
    const fault = scenario.fault ? faultByKey.get(scenario.fault) : null;
    partSelect.value = scenario.fault || "no_fault";
    sizeSlider.disabled = !fault;
    if (fault) {
      const text = magnitudeText(scenario.magnitude, fault.unit);
      sizeSlider.value = String(scenario.step);
      sizeSlider.setAttribute("aria-valuetext", text);
      sizeSlider.title = `${magnitudeText(fault.magnitudes[1], fault.unit)} to ${magnitudeText(
        fault.max_magnitude,
        fault.unit,
      )}, in ${fault.unit_wording}`;
      sizeValue.textContent = text;
      sizeValue.title = fault.unit_wording;
    } else {
      sizeSlider.value = "1";
      sizeSlider.removeAttribute("aria-valuetext");
      sizeSlider.removeAttribute("title");
      sizeValue.textContent = "none";
      sizeValue.removeAttribute("title");
    }
    for (const anchor of tryLinks) {
      if (anchor.dataset.scenario === scenario.id) anchor.setAttribute("aria-current", "true");
      else anchor.removeAttribute("aria-current");
    }
  }

  /** The three sentences of the result, from the data of one machine. */
  function verdictSentences(scenario) {
    const e2e = scenario.end_to_end;
    const dose = !e2e.readable
      ? "The films could not be read."
      : `The dose lands ${mm(e2e.total_mm)} off plan, ${e2e.passed ? "within tolerance" : "out of tolerance"}.`;

    const failed = scenario.failed_tests.length;
    let tests;
    if (!scenario.fault) {
      tests = failed === 0 ? `All ${testCount} tests pass.` : `${failed} of ${testCount} tests ${failed === 1 ? "fails" : "fail"} all the same.`;
    } else if (failed === 0) {
      tests = `None of the ${testCount} tests catches it.`;
    } else if (failed === testCount) {
      tests = `All ${testCount} tests catch it.`;
    } else {
      tests = `${failed} of ${testCount} tests ${failed === 1 ? "catches" : "catch"} it.`;
    }

    const answer = scenario.classifier;
    let classifier;
    if (!answer) {
      classifier = "The classifier was not asked.";
    } else if (answer.verdict === "no_answer") {
      classifier = "The classifier gives no answer.";
    } else if (answer.verdict === "right") {
      classifier = scenario.fault ? "The classifier names the right fault." : "The classifier finds no fault.";
    } else if (answer.verdict === "same_group") {
      classifier = "The classifier names its look-alike.";
    } else if (answer.top[0].key === "no_fault") {
      classifier = "The classifier wrongly finds no fault.";
    } else {
      classifier = scenario.fault ? "The classifier names the wrong fault." : "The classifier names a fault that is not there.";
    }
    return [dose, tests, classifier];
  }

  /** The verdict line: the dose with its limit, the tests and the classifier, in short. */
  function renderVerdict(scenario) {
    const e2e = scenario.end_to_end;
    const [doseSentence, tests, classifier] = verdictSentences(scenario);
    const badge = mark(e2e.passed ? "pass" : "fail");
    badge.classList.add("badge");
    const dose = e2e.readable
      ? [el("b", {}, mm(e2e.total_mm)), " off plan ", el("span", { class: "quiet" }, `(limit ${mm(e2e.tolerance_mm)})`)]
      : [doseSentence.replace(/\.$/, "")];
    verdict.replaceChildren(
      el("span", { class: "verdict-part" }, badge, " ", dose),
      el("span", { class: "verdict-part" }, tests.replace(/\.$/, "")),
      el("span", { class: "verdict-part" }, classifier.replace(/^The c/, "C").replace(/\.$/, "")),
    );
  }

  function renderDose(scenario) {
    const e2e = scenario.end_to_end;
    if (!e2e.readable) {
      doseLines.replaceChildren();
      return;
    }
    doseLines.replaceChildren(
      el("dt", {}, "Off plan"),
      el("dd", {}, el("b", {}, mm(e2e.total_mm)), ` limit ${mm(e2e.tolerance_mm)}`),
      el("dt", {}, "Edge width"),
      el("dd", {}, el("b", {}, mm(e2e.blur_mm)), ` planned ${mm(e2e.planned_blur_mm)}`),
    );
  }

  /** How often a test fails over many machines with this part at this size. */
  function manyMachines(scenario, testIndex) {
    const trials = coverage.trial_counts[testIndex];
    if (!scenario.fault) {
      return `With nothing broken it fails on ${coverage.false_alarm.count[testIndex]} of ${trials} simulated machines.`;
    }
    const failed = coverageByKey.get(scenario.fault).failed[scenario.step][testIndex];
    return `With this fault at this size it fails on ${failed} of ${trials} simulated machines.`;
  }

  function renderTests(scenario) {
    testRows.replaceChildren(
      ...meta.tests.map((test, index) => {
        const reading = scenario.qa[index];
        const digits = test.unit === "%" ? 1 : 2;
        const limit = `${trim(reading.tolerance)}\u00a0${reading.unit}`;
        const above = test.passes === "above";
        return el(
          "li",
          { title: above ? `Passes above ${limit}` : `Passes below ${limit}` },
          mark(reading.passed ? "pass" : "fail"),
          el("span", {}, test.label, el("span", { class: "quiet" }, ` ${frequency(test)}`)),
          el(
            "span",
            { class: "test-reading" },
            el("b", {}, reading.readable ? `${reading.value.toFixed(digits)}\u00a0${reading.unit}` : "unreadable"),
            el("span", { class: "quiet" }, above ? ` needs over ${limit}` : ` limit ${limit}`),
          ),
        );
      }),
    );
    testNotes.replaceChildren(
      ...meta.tests.flatMap((test, index) => {
        const reading = scenario.qa[index];
        const preferred = test.settings.preferred_mm;
        return [
          el("dt", {}, `${test.label}, ${frequency(test)}`),
          el(
            "dd",
            {},
            el("p", {}, TEST_WORDS[test.key] || test.explanation),
            reading.rms_mm !== null
              ? el("p", {}, `The typical miss (RMS) is ${mm(reading.rms_mm)}, with a limit of ${mm(reading.rms_tolerance_mm)}.`)
              : null,
            preferred !== undefined && reading.within_preferred !== null
              ? el("p", {}, `${reading.within_preferred ? "Within" : "Outside"} the preferred level of ${mm(preferred, 1)}.`)
              : null,
            el("p", {}, manyMachines(scenario, index)),
          ),
        ];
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
          el("span", {}, `Marker ${index + 1}`),
          el(
            "span",
            { class: "gap-track", "aria-hidden": "true" },
            el("span", { style: gap >= 0 ? `left:50%;width:${width}%` : `right:50%;width:${width}%` }),
          ),
          el("span", { class: "gap-value" }, `${signed(gap, 3)}\u00a0mm`),
        );
      }),
    );
  }

  function describeNode(kind, node, scenario) {
    if (node === null) return "Point at a position, or select the map and press the arrow keys.";
    const values = scenario.survey[kind];
    const size = Math.hypot(values[2 * node], values[2 * node + 1]) * missStep;
    return `Position ${node + 1} of ${meta.nodes.count}: misses by ${mm(size)}.`;
  }

  function renderSkyNotes(scenario) {
    for (const kind of ["beam", "laser"]) skyNotes[kind].textContent = describeNode(kind, picked[kind], scenario);
  }

  function renderAnswer(scenario) {
    const answer = scenario.classifier;
    if (!answer) {
      answerBody.replaceChildren(el("p", {}, "This machine has no survey, so the classifier was not asked."));
      return;
    }
    const kind = VERDICTS[answer.verdict];
    const first = answer.top[0];
    const others = answer.group.slice(1).map(labelOf);
    const real = scenario.fault ? `The real fault: ${labelOf(answer.injected)}.` : "Nothing is broken.";
    let judgement;
    if (answer.verdict === "no_answer") {
      judgement = `${others.length ? "Its best guess and its look-alike together reach" : "Its best guess reaches"} ${pct(
        answer.group_probability,
      )}. It answers from ${pct(scenarios.classifier.answer_threshold)}.`;
    } else if (answer.verdict === "right") {
      judgement = !scenario.fault
        ? "Nothing is broken."
        : others.length
          ? `It names the broken part, but cannot reliably tell it from \u201c${others.join("\u201d or \u201c")}\u201d.`
          : "It names the broken part.";
    } else if (answer.verdict === "same_group") {
      judgement = `It names the look-alike. ${real}`;
    } else {
      judgement = real;
    }

    const untrained = el("p", { class: "quiet" }, "This size is at or below the smallest the classifier was trained on.");
    untrained.hidden = answer.within_training_range;
    answerBody.replaceChildren(
      el("p", { class: "answer-name" }, answer.abstains ? "No answer" : labelOf(first.key)),
      el("p", {}, mark(kind.kind, kind.label), " ", judgement),
      untrained,
      el(
        "ol",
        { class: "candidates" },
        answer.top.map((candidate) =>
          el(
            "li",
            {},
            el("span", {}, labelOf(candidate.key)),
            el("span", {}, pct(candidate.probability)),
            el(
              "span",
              { class: "candidate-bar", "aria-hidden": "true" },
              el("span", { style: `width:${(candidate.probability * 100).toFixed(1)}%` }),
            ),
          ),
        ),
      ),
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
    assistantPanel.hidden = !entry;
    if (!entry) {
      assistantBody.replaceChildren();
      return;
    }
    assistantBody.replaceChildren(
      el(
        "p",
        {},
        "Recorded answer of the language model ",
        el("b", {}, entry.model),
        `, recorded on ${entry.recorded_on}.`,
      ),
      el(
        "p",
        { class: "quiet" },
        "Recorded ahead of time; this page never calls a language model. This is the second recording, and ",
        el("a", { href: "#trust" }, "Trust and limits"),
        " says why the first was discarded.",
      ),
      el(
        "p",
        { class: "quiet" },
        `The model was given the numbers of this machine as one document and the question \u201c${entry.question}\u201d`,
      ),
      el("blockquote", { class: "recorded" }, recordedText(entry.answer)),
      reviewNote(scenario),
    );
  }

  function select(id) {
    const scenario = byId.get(id);
    if (!scenario) return;
    current = scenario;
    state.scenario = id;
    picked = { beam: null, laser: null };
    renderControls(scenario);
    renderVerdict(scenario);
    renderDose(scenario);
    renderTests(scenario);
    renderGaps(scenario);
    renderSkyNotes(scenario);
    renderAnswer(scenario);
    renderAssistant(scenario);
    stage.setScenario(scenario, scenario.fault ? faultByKey.get(scenario.fault) : null, surveyOf(scenario, "beam"));
    showCanvases(scenario);
    api.changed();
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
    // The same readout by keyboard: the arrow keys step through the positions.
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

  // The canvases are drawn again when their size changes, which includes
  // the node maps becoming visible when their section is opened.
  onResize(dosePanel, drawAll);
  onResize(surveyPanel, drawAll);
  onThemeChange(() => {
    stage.refresh();
    drawAll();
  });
  select(current.id);

  return {
    select,
    show() {
      stage.refresh();
      stage.start();
      drawAll();
    },
    hide() {
      stage.stop();
      if (dosePanel.open) dosePanel.close();
      closePanel(false);
    },
  };
}
