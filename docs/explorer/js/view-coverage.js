// View 2, "What the tests catch": the fault-by-test table of the coverage
// study, the detection curve of the selected cell, and the findings.

import {
  FAULT_GROUPS,
  b,
  el,
  frequency,
  linear,
  magnitudeText,
  mm,
  pct,
  responsive,
  svg,
  trim,
  withTip,
} from "./util.js";

// ---- presentation choices of the detection curve (CSS pixels) ----
const CURVE_HEIGHT = 300;
const STRIP_HEIGHT = 64;
const MARGIN = { left: 48, right: 18, top: 18, bottom: 44 };
// The cell selected when the page opens: the fault that only the annual
// test catches.
const OPENING_CELL = { fault: "thermal_expansion", test: "path_verification" };

// Results of the independent check of the coverage run (6000 film-free
// trials and 300 paired trials with other seeds). They are quoted from the
// verifier's report; the check is not part of the repository or of the
// data files, so these few numbers are written here and labelled as such.
const INDEPENDENT = {
  oneCameraShiftDaily: "88.9 % [88.1 to 89.7] of 6,000 trials",
  passingLossMean: "0.8",
  passingLossLargest: "3.0",
  pairedTrials: 300,
  filmFreeTrials: "6,000",
};
// Two measurements made for the audit of the coverage study and quoted
// from its report: path verification scored by the RMS alone, and the
// daily reading on an error-free machine with one camera shifted by 3 mm.
const AUDIT = {
  thermalRmsOnly: "11 of 500",
  thermalRmsOnlyReaches: "30 K",
  ownLineOfSightMm: "0.002",
  otherLineOfSightMm: "3.000",
};

function unitSuffix(unit) {
  return unit === "fraction" ? "" : `\u00a0${unit}`;
}

export function createCoverageView(root, data, state, api) {
  const { meta, coverage } = data;
  const tests = meta.tests;
  const testIndex = new Map(tests.map((test, index) => [test.key, index]));
  const faultMeta = new Map(meta.faults.map((fault) => [fault.key, fault]));
  const rows = new Map(coverage.faults.map((fault) => [fault.key, fault]));
  const level = coverage.detection_level;
  const levelText = pct(level, 0);

  let selected = state.cell && rows.has(state.cell.fault) ? state.cell : OPENING_CELL;

  /** Trials failed, trial count and share for one fault, test and size. */
  function entry(faultKey, testKey, magnitude) {
    const row = rows.get(faultKey);
    const column = testIndex.get(testKey);
    const step = row.magnitudes.findIndex((value) => Math.abs(value - magnitude) < 1e-9);
    return {
      failed: row.failed[step][column],
      trials: coverage.trial_counts[column],
      share: row.probability[step][column],
    };
  }

  function ofTrials(faultKey, testKey, magnitude) {
    const cell = entry(faultKey, testKey, magnitude);
    return `${cell.failed} of ${cell.trials}`;
  }

  function cellSummary(row, column) {
    const smallest = row.smallest_detectable[column];
    const highest = row.highest_probability[column];
    const mark = row.undecided[column] ? "*" : "";
    if (smallest !== null) {
      return { kind: "caught", text: `${trim(smallest)}${unitSuffix(row.unit)}${mark}`, from: smallest };
    }
    if (highest > 0) return { kind: "partial", text: `${pct(highest)}${mark}` };
    return { kind: "never", text: "\u2013" };
  }

  // ------------------------------------------------------------ matrix

  const cellButtons = new Map();
  const orderedKeys = FAULT_GROUPS.flatMap((group) => group.keys);

  function focusCell(rowNumber, column) {
    const key = orderedKeys[Math.max(0, Math.min(orderedKeys.length - 1, rowNumber))];
    const test = tests[Math.max(0, Math.min(tests.length - 1, column))].key;
    select({ fault: key, test });
    cellButtons.get(`${key}/${test}`).focus();
  }

  const body = el("tbody", {});
  for (const group of FAULT_GROUPS) {
    body.append(
      el("tr", { class: "group-row" }, el("th", { colspan: String(tests.length + 2), scope: "colgroup" }, group.name)),
    );
    for (const key of group.keys) {
      const row = rows.get(key);
      const fault = faultMeta.get(key);
      const rowNumber = orderedKeys.indexOf(key);
      const days =
        row.days_at_largest === null
          ? "not caught"
          : `${trim(row.days_at_largest)} ${row.days_at_largest === 1 ? "day" : "days"}`;
      body.append(
        el(
          "tr",
          {},
          el("th", { scope: "row" }, fault.label),
          tests.map((test, column) => {
            const summary = cellSummary(row, column);
            const start = summary.kind === "caught" ? (summary.from / fault.max_magnitude) * 100 : 100;
            const button = el(
              "button",
              {
                type: "button",
                class: `cell cell-${summary.kind}`,
                "aria-label": `${fault.label}, ${test.label}: ${summary.text}`,
                onclick: () => select({ fault: key, test: test.key }),
                onkeydown: (event) => {
                  const moves = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] };
                  const move = moves[event.key];
                  if (!move) return;
                  event.preventDefault();
                  focusCell(rowNumber + move[0], column + move[1]);
                },
              },
              el("span", { class: "cell-text" }, summary.text),
              summary.kind === "caught"
                ? el(
                    "span",
                    { class: "cell-range", "aria-hidden": "true" },
                    el("span", { style: `left:${start.toFixed(0)}%` }),
                  )
                : null,
            );
            cellButtons.set(`${key}/${test.key}`, button);
            return el("td", {}, button);
          }),
          el("td", { class: "days" }, days, row.days_undecided ? "*" : ""),
        ),
      );
    }
  }

  const matrixKey = el(
    "p",
    { class: "caption", id: "matrix-key" },
    "Number: smallest size caught. Hatched: not reliably caught. Dash: never fails. Asterisk: too close to call.",
  );
  const matrix = el(
    "table",
    { class: "matrix", "aria-describedby": "matrix-key" },
    el(
      "thead",
      {},
      el(
        "tr",
        {},
        el("th", { scope: "col" }, "Fault"),
        tests.map((test) => el("th", { scope: "col" }, test.label, el("span", { class: "quiet" }, ` ${frequency(test)}`))),
        el("th", { scope: "col" }, "Days until caught"),
      ),
    ),
    body,
  );

  // ------------------------------------------------------------ detail

  const detailTitle = el("h2", { id: "curve-heading" });
  const detailText = el("p", { "aria-live": "polite" });
  const chartHost = el("div", { class: "chart-host" });
  const curveKey = el("ul", { class: "legend" });
  const moreText = el("div", { class: "stack" });

  function curveChart(width) {
    const row = rows.get(selected.fault);
    const column = testIndex.get(selected.test);
    const trials = coverage.trial_counts[column];
    const height = CURVE_HEIGHT + STRIP_HEIGHT;
    const plotBottom = CURVE_HEIGHT - MARGIN.bottom;
    const x = linear(row.magnitudes[0], row.magnitudes[10], MARGIN.left, width - MARGIN.right);
    const y = linear(0, 1, plotBottom, MARGIN.top);
    const chart = svg("svg", {
      class: "chart",
      width: String(width),
      height: String(height),
      viewBox: `0 0 ${width} ${height}`,
      role: "img",
      "aria-label": `Share of simulated machines on which the test fails, against the size of the fault`,
    });

    // Grid and axes.
    for (const tick of [0, 0.25, 0.5, 0.75, 1]) {
      chart.append(
        svg("line", { class: "grid", x1: MARGIN.left, x2: width - MARGIN.right, y1: y(tick), y2: y(tick) }),
        svg("text", { class: "tick", x: MARGIN.left - 8, y: y(tick) + 4, "text-anchor": "end" }, `${tick * 100} %`),
      );
    }
    const labelEvery = width < 520 ? 2 : 1;
    row.magnitudes.forEach((magnitude, step) => {
      chart.append(svg("line", { class: "axis", x1: x(magnitude), x2: x(magnitude), y1: plotBottom, y2: plotBottom + 4 }));
      if (step % labelEvery === 0) {
        chart.append(
          svg("text", { class: "tick", x: x(magnitude), y: plotBottom + 17, "text-anchor": "middle" }, trim(magnitude)),
        );
      }
    });
    chart.append(
      svg("line", { class: "axis", x1: MARGIN.left, x2: width - MARGIN.right, y1: plotBottom, y2: plotBottom }),
      svg(
        "text",
        { class: "axis-label", x: (MARGIN.left + width - MARGIN.right) / 2, y: plotBottom + 36, "text-anchor": "middle" },
        `size of the fault (${row.unit === "fraction" ? "fraction of the change left uncorrected" : row.unit})`,
      ),
      svg("text", { class: "axis-label", x: 4, y: 11 }, `machines failing the test, of ${trials}`),
    );

    // The detection level.
    chart.append(
      svg("line", { class: "threshold", x1: MARGIN.left, x2: width - MARGIN.right, y1: y(level), y2: y(level) }),
      svg("text", { class: "threshold-label", x: MARGIN.left + 6, y: y(level) + 14 }, `caught from ${levelText}`),
    );

    // Interval band, line and points.
    const shares = row.magnitudes.map((magnitude, step) => ({
      magnitude,
      share: row.probability[step][column],
      low: row.low[step][column],
      high: row.high[step][column],
      failed: row.failed[step][column],
    }));
    const upper = shares.map((point) => `${x(point.magnitude)},${y(point.high)}`);
    const lower = shares.map((point) => `${x(point.magnitude)},${y(point.low)}`).reverse();
    chart.append(
      svg("polygon", { class: "band", points: [...upper, ...lower].join(" ") }),
      svg("polyline", {
        class: "series-line",
        points: shares.map((point) => `${x(point.magnitude)},${y(point.share)}`).join(" "),
      }),
    );
    const smallest = row.smallest_detectable[column];
    for (const point of shares) {
      const caughtHere = smallest !== null && Math.abs(point.magnitude - smallest) < 1e-9;
      chart.append(
        svg("line", { class: "whisker", x1: x(point.magnitude), x2: x(point.magnitude), y1: y(point.low), y2: y(point.high) }),
        withTip(
          svg("circle", {
            class: caughtHere ? "dot dot-key" : "dot",
            cx: x(point.magnitude),
            cy: y(point.share),
            r: caughtHere ? 6 : 4,
            tabindex: "0",
          }),
          () =>
            `${magnitudeText(point.magnitude, row.unit)}: fails on ${point.failed} of ${trials} (${pct(point.share)}; interval ${pct(
              point.low,
            )} to ${pct(point.high)})`,
        ),
      );
    }

    // Strip: paired machines that pass all five tests at each size.
    const stripTop = CURVE_HEIGHT + 16;
    const stripBottom = height - 4;
    const bar = linear(0, coverage.paired_trial_count, 0, stripBottom - stripTop - 12);
    const barWidth = Math.max(6, Math.min(22, (width - MARGIN.left - MARGIN.right) / 14));
    chart.append(
      svg(
        "text",
        { class: "axis-label", x: 4, y: CURVE_HEIGHT + 8 },
        `machines that pass all five tests, of ${coverage.paired_trial_count} that got all five`,
      ),
    );
    row.passed_all.forEach((passed, step) => {
      const cx = x(row.magnitudes[step]);
      chart.append(
        svg("rect", {
          class: "strip-bar",
          x: cx - barWidth / 2,
          y: stripBottom - bar(passed),
          width: barWidth,
          height: Math.max(bar(passed), 1),
          rx: 2,
        }),
        svg("text", { class: "tick", x: cx, y: stripBottom - bar(passed) - 3, "text-anchor": "middle" }, String(passed)),
      );
    });
    return chart;
  }

  const redrawChart = responsive(chartHost, curveChart);

  function renderDetail() {
    const row = rows.get(selected.fault);
    const fault = faultMeta.get(selected.fault);
    const column = testIndex.get(selected.test);
    const test = tests[column];
    const trials = coverage.trial_counts[column];
    const smallest = row.smallest_detectable[column];
    const highest = row.highest_probability[column];
    const closeCall = row.undecided[column] ? " Too close to call: another run could change this." : "";
    detailTitle.textContent = `${fault.label}: ${test.label.toLowerCase()}`;

    if (smallest !== null) {
      const step = row.magnitudes.findIndex((value) => Math.abs(value - smallest) < 1e-9);
      detailText.replaceChildren(
        "Caught from ",
        b(magnitudeText(smallest, row.unit)),
        ": it fails on ",
        b(`${row.failed[step][column]} of ${trials}`),
        ` simulated machines there (${pct(row.probability[step][column])}).`,
        closeCall,
      );
    } else if (highest > 0) {
      const step = row.probability.findIndex((shares) => shares[column] === highest);
      detailText.replaceChildren(
        "Not reliably caught: at most it fails on ",
        b(`${row.failed[step][column]} of ${trials}`),
        ` simulated machines (${pct(highest)}), at ${magnitudeText(row.magnitudes[step], row.unit)}.`,
        closeCall,
      );
    } else {
      detailText.replaceChildren(`It fails on none of its ${trials} simulated machines at any size.`);
    }

    curveKey.replaceChildren(
      el("li", {}, el("span", { class: "key key-circle key-open slot-1" }), "share at one size, with its interval"),
      ...(smallest === null
        ? []
        : [
            el(
              "li",
              {},
              el("span", { class: "key key-circle slot-1" }),
              `smallest size caught: ${magnitudeText(smallest, row.unit)}`,
            ),
          ]),
    );

    const largest = magnitudeText(fault.max_magnitude, row.unit);
    const more = [];
    if (row.days_at_largest === null) {
      more.push(el("p", {}, `At the largest size, ${largest}, no test reaches ${levelText}, so no time until caught is given.`));
      if (row.days_undecided) more.push(el("p", {}, "The best entry of this row is too close to call."));
    } else {
      const last = row.probability[row.probability.length - 1];
      const catching = tests
        .filter((_, index) => last[index] >= level)
        .sort((first, second) => first.interval_days - second.interval_days)[0];
      more.push(
        el(
          "p",
          {},
          `Days until caught at the largest size, ${largest}: `,
          b(`${trim(row.days_at_largest)} ${row.days_at_largest === 1 ? "day" : "days"}`),
          `, the wait for the next ${catching.label.toLowerCase()}.`,
        ),
        el("p", {}, "Occurrences that this test misses can stay unnoticed longer."),
      );
      if (row.days_undecided) more.push(el("p", {}, "This number rests on an entry that is too close to call."));
    }
    const slip = row.slip;
    more.push(
      el(
        "p",
        {},
        `At ${magnitudeText(slip.magnitude, row.unit)}, the largest size that no single test reliably catches${
          slip.range_end ? " (the end of the range)" : ""
        }, `,
        b(`${slip.passed_count} of ${coverage.paired_trial_count}`),
        " machines pass all five tests.",
      ),
    );
    if (slip.passed) {
      more.push(
        el(
          "p",
          {},
          "On those the dose moves ",
          b(mm(slip.passed.shift_mm)),
          ` on average (largest ${mm(slip.passed.largest_shift_mm)}) and loses `,
          b(`${slip.passed.coverage_loss_points.toFixed(2)} points`),
          ` of target coverage (largest ${slip.passed.largest_coverage_loss_points.toFixed(2)}).`,
        ),
      );
    }
    more.push(el("p", {}, "These are sample values of this run, not bounds."));
    moreText.replaceChildren(...more);
  }

  function select(cell) {
    selected = cell;
    state.cell = cell;
    for (const [key, button] of cellButtons) {
      const active = key === `${cell.fault}/${cell.test}`;
      button.classList.toggle("is-active", active);
      button.setAttribute("aria-pressed", String(active));
      button.tabIndex = active ? 0 : -1;
    }
    renderDetail();
    redrawChart();
    api.changed();
  }

  // ------------------------------------------------------------ findings

  function showCell(fault, test, label) {
    return el(
      "button",
      {
        type: "button",
        class: "link",
        onclick: () => {
          select({ fault, test });
          detailTitle.scrollIntoView({ block: "nearest" });
        },
      },
      label,
    );
  }

  const thermal = rows.get("thermal_expansion");
  const oneShift = rows.get("imager_shift_one");
  const oneTilt = rows.get("imager_tilt_one");
  const stale = rows.get("stale_calibration");
  const path = testIndex.get("path_verification");
  const pathSettings = tests[path].settings;
  const gamma = tests[testIndex.get("delivery_qa")].settings.gamma;
  const slips = coverage.faults.filter((fault) => fault.slip.passed);
  const largestMeanLoss = Math.max(...slips.map((fault) => fault.slip.passed.coverage_loss_points));
  const largestSingleLoss = Math.max(...slips.map((fault) => fault.slip.passed.largest_coverage_loss_points));
  const noiseShare = (magnitude) => pct(entry("registration_noise", "ball_target", magnitude).share);
  const filmFree = coverage.trial_counts[testIndex.get("ball_target")];
  const paired = coverage.paired_trial_count;

  // Each finding: a heading, one sentence, the cells that show it, and the
  // counts behind it, which the section keeps in its closed details.
  const FINDINGS = [
    {
      title: "Two faults lean on the yearly test",
      point: ["A warm arm and an out-of-date calibration are reliably caught only by the yearly arm path check."],
      show: [
        showCell("thermal_expansion", "path_verification", "Show the warm arm"),
        showCell("stale_calibration", "path_verification", "Show the calibration"),
      ],
      counts: [
        [
          "Warm arm: the yearly check fails on ",
          b(ofTrials("thermal_expansion", "path_verification", thermal.smallest_detectable[path])),
          ` machines at ${magnitudeText(thermal.smallest_detectable[path], "K")} (too close to call) and on `,
          b(ofTrials("thermal_expansion", "path_verification", 24)),
          " at 24 K.",
        ],
        [
          "At 30 K the daily check fails on ",
          b(ofTrials("thermal_expansion", "ball_target", 30)),
          " and the monthly rehearsal on ",
          b(ofTrials("thermal_expansion", "end_to_end", 30)),
          ".",
        ],
        [
          `Out-of-date calibration: the yearly check catches it from a fraction of ${trim(stale.smallest_detectable[path])} (`,
          b(ofTrials("stale_calibration", "path_verification", stale.smallest_detectable[path])),
          ").",
        ],
        [
          "The daily check reaches the level only at the full size (",
          b(ofTrials("stale_calibration", "ball_target", 1)),
          ", too close to call), where the monthly rehearsal fails on ",
          b(ofTrials("stale_calibration", "end_to_end", 1)),
          ".",
        ],
      ],
    },
    {
      title: "How the yearly test is scored",
      point: [
        `The arm path check fails here when any single beam position misses by ${mm(pathSettings.node_mm, 1)}. That pass rule is this project's choice.`,
      ],
      show: [],
      counts: [
        [
          `It fails when any position misses by ${mm(pathSettings.node_mm, 1)} or more, or when the RMS over all positions reaches ${mm(
            pathSettings.acceptable_rms_mm,
            1,
          )}.`,
        ],
        [
          "The per-position limit is the preferred tier of the 2025 report. Its acceptable tier is the RMS alone, so this rule is stricter.",
        ],
        [
          "Scored by the RMS alone, 21 K of warming fails on ",
          b(AUDIT.thermalRmsOnly),
          " machines, against ",
          b(ofTrials("thermal_expansion", "path_verification", 21)),
          " with this rule.",
        ],
        [`The yearly test would then reach ${levelText} for warming only at ${AUDIT.thermalRmsOnlyReaches}, the end of the range.`],
        ["This comparison was run for the audit of the study and is not in the data files of this page."],
      ],
    },
    {
      title: "One camera out of place",
      point: [
        "A 3 mm shift of one X-ray camera fails the daily check on ",
        b(ofTrials("imager_shift_one", "ball_target", 3)),
        " machines. What slips through moves the dose little.",
      ],
      show: [showCell("imager_shift_one", "ball_target", "Show one camera shifted")],
      counts: [
        [
          `An independent check found ${INDEPENDENT.oneCameraShiftDaily}. The monthly rehearsal fails on `,
          b(ofTrials("imager_shift_one", "end_to_end", 3)),
          ".",
        ],
        [
          "No test reaches the level for this fault, nor for a tilt of one camera (",
          b(ofTrials("imager_tilt_one", "ball_target", oneTilt.magnitudes[10])),
          " at the largest size, too close to call).",
        ],
        ["The direction of the shift is drawn at random. A camera moved along its own line of sight sees almost the same picture."],
        [
          `Measured for the audit, without errors or noise: 3 mm along its own line of sight changes the daily reading by ${AUDIT.ownLineOfSightMm} mm; along the other camera's, ${AUDIT.otherLineOfSightMm} mm.`,
        ],
        [
          "Occurrences near that direction pass every test. A larger shift would not change that for directions on the line of sight itself.",
        ],
        [
          "On the ",
          b(`${oneShift.slip.passed_count} of ${paired}`),
          " machines that pass all five tests at 3 mm, the dose moves ",
          b(mm(oneShift.slip.passed.shift_mm)),
          ` on average (largest ${mm(oneShift.slip.passed.largest_shift_mm)}).`,
        ],
        [
          "They lose ",
          b(`${oneShift.slip.passed.coverage_loss_points.toFixed(2)} points`),
          ` of target coverage on average (largest ${oneShift.slip.passed.largest_coverage_loss_points.toFixed(2)}).`,
        ],
      ],
    },
    {
      title: "What passes all five tests",
      point: ["Where a fault passes all five tests, the target loses under one point of coverage on average."],
      show: [],
      counts: [
        ["Target coverage is the share of the target that receives the planned dose. One point is one per cent of the target."],
        ["Each fault is taken at the largest size that no single test reliably catches."],
        [
          "This run: ",
          b(largestMeanLoss.toFixed(2)),
          " points on average and ",
          b(largestSingleLoss.toFixed(2)),
          ` at most in one occurrence. An independent check with ${INDEPENDENT.pairedTrials} trials: ${INDEPENDENT.passingLossMean} and ${INDEPENDENT.passingLossLargest}.`,
        ],
        ["These are sample values that rest on few trials. They are not bounds."],
        [
          `The dose then moves less than the ${mm(coverage.end_to_end_tolerance_mm)} limit of the rehearsal. That holds by construction: the test measures this shift on the same delivery.`,
        ],
        ["The count treats the five tests as if run on the same day, and looks at one fault at a time."],
      ],
    },
    {
      title: "Jitter blurs the dose",
      point: ["Jittery target finding widens the dose edge and hardly moves its centre, so only the daily check reacts."],
      show: [showCell("registration_noise", "ball_target", "Show the jitter")],
      counts: [
        [
          "The monthly rehearsal and the dose pattern check pass it at every size (",
          b(ofTrials("registration_noise", "end_to_end", 2)),
          " at 2 mm).",
        ],
        [
          "The daily check fails on ",
          b(noiseShare(1.6)),
          ` of ${filmFree} machines at 1.6 mm, `,
          b(noiseShare(1.8)),
          " at 1.8 mm and ",
          b(noiseShare(2)),
          " at 2.0 mm.",
        ],
        [`Whether it reaches the ${levelText} level within the range is not decided by ${filmFree} trials.`],
      ],
    },
    {
      title: "Two tests see little",
      point: [
        "The dose pattern check reaches the level in one cell only. The laser check fails only for the two radiation source faults.",
      ],
      show: [
        showCell("encoder_offset_joint_1", "delivery_qa", "Show the one cell"),
        showCell("tool_offset", "laser_coincidence", "Show the laser check"),
      ],
      counts: [
        [
          `The dose pattern check uses the gamma index: a point agrees when the dose is within ${trim(
            gamma.dose_percent,
          )} % of the plan, or the same dose lies within ${trim(gamma.distance_mm)} mm.`,
        ],
        ["Its one cell is joint 1 at 2 mrad (", b(ofTrials("encoder_offset_joint_1", "delivery_qa", 2)), ", too close to call)."],
        [
          "The monthly rehearsal does not reliably catch the two source faults (",
          b(ofTrials("tool_offset", "end_to_end", 2)),
          " and ",
          b(ofTrials("tool_tilt", "end_to_end", 2)),
          " at the largest size).",
        ],
      ],
    },
    {
      title: "False alarms",
      point: [
        "With nothing broken no test failed: ",
        b(`${coverage.false_alarm.count[0]} of ${filmFree}`),
        " runs for each test without film and ",
        b(`${coverage.false_alarm.count[1]} of ${paired}`),
        " for each film test.",
      ],
      show: [],
      counts: [
        [
          `The false-alarm rate is below ${pct(coverage.false_alarm.upper_bound[0])} for the tests without film and below ${pct(
            coverage.false_alarm.upper_bound[1],
          )} for the film tests.`,
        ],
        [
          `An independent check found 0 of ${INDEPENDENT.filmFreeTrials} for each test without film and 0 of ${INDEPENDENT.pairedTrials} for all five.`,
        ],
      ],
    },
  ];

  // ------------------------------------------------------------ layout

  root.append(
    el("h1", {}, "What the tests catch"),
    el("p", { class: "lead" }, `Each cell is the smallest size of a fault that a test catches on ${levelText} of simulated machines.`),
    el(
      "div",
      { class: "split" },
      el(
        "section",
        { class: "stack", "aria-label": "Fault by test" },
        matrixKey,
        el("div", { class: "scroll", tabindex: "0", role: "region", "aria-label": "Fault by test table" }, matrix),
        el(
          "details",
          {},
          el("summary", {}, "How to read this"),
          el(
            "p",
            {},
            `Each of the ${coverage.faults.length} faults was put on simulated machines at ten sizes. A test catches a size when it fails on at least ${levelText} of them.`,
          ),
          el(
            "p",
            {},
            `The three tests without film ran on ${filmFree} machines each, the two film tests on ${paired}. Those ${paired} machines got all five tests.`,
          ),
          el("p", {}, "A hatched cell gives the largest share of machines the test fails on. The bar under a size marks the caught part of the range."),
          el("p", {}, "An asterisk marks an entry that another run, with other random draws, could change."),
          el(
            "p",
            {},
            "Days until caught: the wait for the next run of the most frequent test that catches the largest size. It is not the longest a fault can stay unnoticed.",
          ),
          el("p", {}, "A fault that no test catches is not reliably detected at this size. It is not invisible."),
          el(
            "p",
            {},
            "With 100 trials the 95 % interval of a share of 95 % runs from 89 to 98 %, and with 500 trials from 93 to 97 %.",
          ),
          el("p", {}, meta.interval_note),
        ),
      ),
      el(
        "section",
        { class: "stack", "aria-labelledby": "curve-heading" },
        detailTitle,
        detailText,
        chartHost,
        curveKey,
        el("details", {}, el("summary", {}, "More on this fault"), moreText),
      ),
    ),
    el(
      "section",
      { class: "stack", "aria-labelledby": "findings-heading" },
      el("h2", { id: "findings-heading" }, "Findings"),
      el("p", { class: "caption" }, "What this simulation shows. Select a link to see the cell behind a finding."),
      el(
        "div",
        { class: "findings" },
        FINDINGS.map((finding) =>
          el(
            "article",
            {},
            el("h3", {}, finding.title),
            el("p", {}, finding.point),
            finding.show.length ? el("p", { class: "links" }, finding.show) : null,
          ),
        ),
      ),
      el(
        "details",
        {},
        el("summary", {}, "The counts behind the findings"),
        el(
          "p",
          {},
          "Numbers marked as an independent check or as measured for the audit come from the AI reviewers' reports. They are not in the data files of this page.",
        ),
        FINDINGS.map((finding) => [
          el("h4", {}, finding.title),
          el(
            "ul",
            {},
            finding.counts.map((line) => el("li", {}, line)),
          ),
        ]),
      ),
    ),
  );

  select(selected);
  return { select, show: () => {} };
}
