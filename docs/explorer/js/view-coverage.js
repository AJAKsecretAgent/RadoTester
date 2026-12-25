// View 2, "What the tests catch": the fault-by-test matrix of the coverage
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
  technicalName,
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
      el(
        "tr",
        { class: "group-row" },
        el("th", { colspan: String(tests.length + 2), scope: "colgroup" }, group.name, el("span", { class: "hint" }, ` ${group.hint}`)),
      ),
    );
    for (const key of group.keys) {
      const row = rows.get(key);
      const fault = faultMeta.get(key);
      const rowNumber = orderedKeys.indexOf(key);
      const days =
        row.days_at_largest === null
          ? `none reaches ${levelText}`
          : `${trim(row.days_at_largest)} ${row.days_at_largest === 1 ? "day" : "days"}`;
      body.append(
        el(
          "tr",
          {},
          el(
            "th",
            { scope: "row" },
            el("span", { class: "row-label" }, fault.label),
            el("span", { class: "tech" }, `${fault.technical}, up to ${magnitudeText(fault.max_magnitude, fault.unit)}`),
          ),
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
    { class: "fine", id: "matrix-key" },
    `A size: the smallest size of the fault that the test fails on at least ${levelText} of its simulated machines; the bar under it marks that part of the fault's range. `,
    `Hatched: the test stays below ${levelText} over the whole range, and the cell gives the largest share it reaches. `,
    "A dash: the test fails on no machine at any size tried. An asterisk: not decided by this number of trials.",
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
        tests.map((test, column) =>
          el(
            "th",
            { scope: "col" },
            el("span", { class: "chip" }, frequency(test)),
            el("span", { class: "col-label" }, test.label),
            el("span", { class: "tech" }, `${technicalName(test)} \u00b7 ${coverage.trial_counts[column]} machines`),
          ),
        ),
        el("th", { scope: "col" }, el("span", { class: "col-label" }, "Time to detection"), el("span", { class: "tech" }, "at the largest size")),
      ),
    ),
    body,
  );

  // ------------------------------------------------------------ detail

  const detailTitle = el("h2", { id: "curve-heading" });
  const detailText = el("div", { class: "detail-text" });
  const chartHost = el("div", { class: "chart-host" });
  const curveKey = el("ul", { class: "legend" });
  const slipText = el("div", { class: "detail-text" });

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
      svg("text", { class: "threshold-label", x: MARGIN.left + 6, y: y(level) + 14 }, `${levelText} detection level`),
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
    const undecided = row.undecided[column];
    detailTitle.textContent = `${fault.label} against the ${test.label.toLowerCase()}`;

    const sentences = [];
    if (smallest !== null) {
      const step = row.magnitudes.findIndex((value) => Math.abs(value - smallest) < 1e-9);
      sentences.push(
        el(
          "p",
          {},
          `The ${test.label.toLowerCase()} (${technicalName(test).toLowerCase()}, ${frequency(test)}) fails on at least ${levelText} of its ${trials} simulated machines once this fault reaches `,
          b(magnitudeText(smallest, row.unit)),
          ": ",
          b(`${row.failed[step][column]} of ${trials}`),
          ` at that size (${pct(row.probability[step][column])}).`,
          undecided
            ? ` The interval of the share at that size or at the step below it contains ${levelText}, so another run could move this entry.`
            : "",
        ),
      );
    } else if (highest > 0) {
      const step = row.probability.findIndex((shares) => shares[column] === highest);
      sentences.push(
        el(
          "p",
          {},
          `The ${test.label.toLowerCase()} (${technicalName(test).toLowerCase()}, ${frequency(test)}) stays below the ${levelText} level for this fault at every size tried. At most it fails on `,
          b(`${row.failed[step][column]} of ${trials}`),
          ` simulated machines (${pct(highest)}), at ${magnitudeText(row.magnitudes[step], row.unit)}.`,
          undecided ? ` The interval of that share contains ${levelText}, so this entry is not decided.` : "",
        ),
      );
    } else {
      sentences.push(
        el(
          "p",
          {},
          `The ${test.label.toLowerCase()} (${technicalName(test).toLowerCase()}, ${frequency(test)}) fails on none of its ${trials} simulated machines at any size of this fault.`,
        ),
      );
    }

    if (row.days_at_largest === null) {
      sentences.push(
        el(
          "p",
          {},
          `Time to detection: at the largest size, ${magnitudeText(fault.max_magnitude, row.unit)}, no test reaches ${levelText}, so no time is given.`,
          row.days_undecided ? " The best entry of this row is not decided." : "",
        ),
      );
    } else {
      const last = row.probability[row.probability.length - 1];
      const catching = tests
        .filter((_, index) => last[index] >= level)
        .sort((first, second) => first.interval_days - second.interval_days)[0];
      sentences.push(
        el(
          "p",
          {},
          `Time to detection at the largest size, ${magnitudeText(fault.max_magnitude, row.unit)}: `,
          b(`${trim(row.days_at_largest)} ${row.days_at_largest === 1 ? "day" : "days"}`),
          `. That is the wait until the next run of the most frequent test that catches at least ${levelText} of the occurrences there, the ${catching.label.toLowerCase()}. `,
          "Occurrences that this test misses can stay unnoticed longer.",
          row.days_undecided ? " This number rests on an entry that is not decided." : "",
        ),
      );
    }
    detailText.replaceChildren(...sentences);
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

    const slip = row.slip;
    const slipParts = [
      el(
        "p",
        {},
        `What passes everything: at ${magnitudeText(slip.magnitude, row.unit)}, the largest size at which no single test reaches ${levelText}${
          slip.range_end ? " (the end of the range)" : ""
        }, `,
        b(`${slip.passed_count} of ${coverage.paired_trial_count}`),
        " machines pass all five tests.",
        slip.passed
          ? [
              " On those the dose moves ",
              b(mm(slip.passed.shift_mm)),
              ` on average (largest ${mm(slip.passed.largest_shift_mm)}), and `,
              b(`${slip.passed.coverage_loss_points.toFixed(2)} points`),
              ` of target coverage are lost on average (largest ${slip.passed.largest_coverage_loss_points.toFixed(2)}).`,
            ]
          : "",
        " These are sample values of this run and not bounds.",
      ),
    ];
    slipText.replaceChildren(...slipParts);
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
        class: "jump",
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
  const pathSettings = tests[testIndex.get("path_verification")].settings;
  const gamma = tests[testIndex.get("delivery_qa")].settings.gamma;
  const slips = coverage.faults.filter((fault) => fault.slip.passed);
  const largestMeanLoss = Math.max(...slips.map((fault) => fault.slip.passed.coverage_loss_points));
  const largestSingleLoss = Math.max(...slips.map((fault) => fault.slip.passed.largest_coverage_loss_points));
  const noiseShare = (magnitude) => pct(entry("registration_noise", "ball_target", magnitude).share);
  const filmFree = coverage.trial_counts[testIndex.get("ball_target")];
  const paired = coverage.paired_trial_count;

  const findings = el(
    "div",
    { class: "findings" },
    el(
      "article",
      { class: "finding" },
      el("h3", {}, "Two faults lean on the annual test"),
      el(
        "p",
        {},
        "A warm arm that has grown is caught reliably only by the annual arm path check: it fails on ",
        b(ofTrials("thermal_expansion", "path_verification", thermal.smallest_detectable[testIndex.get("path_verification")])),
        ` machines at ${magnitudeText(thermal.smallest_detectable[testIndex.get("path_verification")], "K")} (not decided) and on `,
        b(ofTrials("thermal_expansion", "path_verification", 24)),
        " at 24 K. At 30 K the daily check fails on ",
        b(ofTrials("thermal_expansion", "ball_target", 30)),
        " and the monthly rehearsal on ",
        b(ofTrials("thermal_expansion", "end_to_end", 30)),
        ".",
      ),
      el(
        "p",
        {},
        "An arm calibration that is out of date is caught by the annual check from a fraction of ",
        trim(stale.smallest_detectable[testIndex.get("path_verification")]),
        " (",
        b(ofTrials("stale_calibration", "path_verification", stale.smallest_detectable[testIndex.get("path_verification")])),
        "). The daily check reaches the level only at the full size (",
        b(ofTrials("stale_calibration", "ball_target", 1)),
        ", not decided), where the monthly rehearsal fails on ",
        b(ofTrials("stale_calibration", "end_to_end", 1)),
        ". Below the full size only the annual test catches it reliably.",
      ),
      el(
        "div",
        { class: "jumps" },
        showCell("thermal_expansion", "path_verification", "Show the warm arm"),
        showCell("stale_calibration", "path_verification", "Show the stale calibration"),
      ),
    ),
    el(
      "article",
      { class: "finding" },
      el("h3", {}, "That result depends on how the annual test is scored"),
      el(
        "p",
        {},
        `In this model the arm path check fails when any single node misses by ${mm(pathSettings.node_mm, 1)} or more, or when the RMS over all nodes reaches ${mm(
          pathSettings.acceptable_rms_mm,
          1,
        )}. The per-node limit belongs to the preferred tier of the 2025 report; its acceptable tier is the RMS alone. The pass rule is this project's choice and is stricter than that acceptable tier.`,
      ),
      el(
        "p",
        {},
        "Scored by the RMS alone, 21 K of warming fails on ",
        b(AUDIT.thermalRmsOnly),
        " machines where the model's rule fails on ",
        b(ofTrials("thermal_expansion", "path_verification", 21)),
        `, and the annual test would reach ${levelText} for warming only at ${AUDIT.thermalRmsOnlyReaches}, the end of the range. `,
        "This comparison was run for the audit of the study and is not in the data files of this page.",
      ),
    ),
    el(
      "article",
      { class: "finding" },
      el("h3", {}, "One camera out of place: caught about nine times in ten, and the rest moves the dose little"),
      el(
        "p",
        {},
        "A 3 mm shift of one X-ray camera is caught by the daily check in about nine of ten occurrences: ",
        b(ofTrials("imager_shift_one", "ball_target", 3)),
        ` in the shipped run, and ${INDEPENDENT.oneCameraShiftDaily} in an independent check. The monthly rehearsal fails on `,
        b(ofTrials("imager_shift_one", "end_to_end", 3)),
        ". Within the sizes tried no test reaches the level for this fault, nor for a tilt of one camera (",
        b(ofTrials("imager_tilt_one", "ball_target", oneTilt.magnitudes[10])),
        " at the largest size, not decided).",
      ),
      el(
        "p",
        {},
        "The direction of the shift is drawn at random. A camera moved along its own line of sight sees almost the same picture, so the target estimate and the dose hardly change: ",
        `on an error-free machine without noise, 3 mm along the camera's own line of sight changes the daily reading by ${AUDIT.ownLineOfSightMm} mm, against ${AUDIT.otherLineOfSightMm} mm along the other camera's line of sight (measured for the audit). `,
        "Occurrences near that direction pass every test and move the dose little, and a larger shift would not change that for the directions on the line of sight itself. On the ",
        b(`${oneShift.slip.passed_count} of ${paired}`),
        " machines that pass all five tests at 3 mm, the dose moves ",
        b(mm(oneShift.slip.passed.shift_mm)),
        ` on average (largest ${mm(oneShift.slip.passed.largest_shift_mm)}) and `,
        b(`${oneShift.slip.passed.coverage_loss_points.toFixed(2)} points`),
        ` of target coverage are lost on average (largest ${oneShift.slip.passed.largest_coverage_loss_points.toFixed(2)}).`,
      ),
      el("div", { class: "jumps" }, showCell("imager_shift_one", "ball_target", "Show one camera shifted")),
    ),
    el(
      "article",
      { class: "finding" },
      el("h3", {}, "What passes all five tests costs little coverage"),
      el(
        "p",
        {},
        "Target coverage is the share of the target that receives the planned dose; one point is one per cent of the target. ",
        "Take each fault at the largest size that no single test catches reliably. In the occurrences that pass all five tests, the target-coverage loss is under one point on average and a few points at most in a single occurrence (shipped run: ",
        b(largestMeanLoss.toFixed(2)),
        " points on average and ",
        b(largestSingleLoss.toFixed(2)),
        ` at most; an independent check with ${INDEPENDENT.pairedTrials} trials: ${INDEPENDENT.passingLossMean} and ${INDEPENDENT.passingLossLargest}). `,
        "These are sample values that rest on few trials. They are not bounds.",
      ),
      el(
        "p",
        {},
        `In those occurrences the dose moves by less than the ${mm(coverage.end_to_end_tolerance_mm)} tolerance of the end-to-end test. That holds by construction, because the test measures this shift on the same delivery. `,
        "The count treats the five tests as if they were run on the same day, and looks at one fault at a time.",
      ),
    ),
    el(
      "article",
      { class: "finding" },
      el("h3", {}, "Jitter blurs the dose and passes the monthly tests"),
      el(
        "p",
        {},
        "Jittery target finding widens the dose edge and hardly moves the dose centre, so the monthly rehearsal and the dose pattern check pass it at every size tried (",
        b(ofTrials("registration_noise", "end_to_end", 2)),
        " at 2 mm). Only the daily check reacts: it fails on ",
        b(noiseShare(1.6)),
        ` of ${filmFree} machines at 1.6 mm, `,
        b(noiseShare(1.8)),
        " at 1.8 mm and ",
        b(noiseShare(2)),
        ` at 2.0 mm. Whether it reaches the ${levelText} level within the range is not decided by ${filmFree} trials.`,
      ),
      el("div", { class: "jumps" }, showCell("registration_noise", "ball_target", "Show the jitter")),
    ),
    el(
      "article",
      { class: "finding" },
      el("h3", {}, "Two tests see little"),
      el(
        "p",
        {},
        `The dose pattern check compares films point by point with the gamma index: a point agrees when the delivered dose is within ${trim(
          gamma.dose_percent,
        )} % of the plan or the same dose is found within ${trim(gamma.distance_mm)} mm. It reaches the ${levelText} level in one cell only, joint 1 at 2 mrad (`,
        b(ofTrials("encoder_offset_joint_1", "delivery_qa", 2)),
        ", not decided). The laser check fails only for the two tool faults, which the monthly rehearsal does not catch reliably (",
        b(ofTrials("tool_offset", "end_to_end", 2)),
        " and ",
        b(ofTrials("tool_tilt", "end_to_end", 2)),
        " at the largest size).",
      ),
      el(
        "div",
        { class: "jumps" },
        showCell("encoder_offset_joint_1", "delivery_qa", "Show the one cell"),
        showCell("tool_offset", "laser_coincidence", "Show the laser check"),
      ),
    ),
    el(
      "article",
      { class: "finding" },
      el("h3", {}, "False alarms"),
      el(
        "p",
        {},
        `Without a fault no test failed: ${coverage.false_alarm.count[0]} of ${filmFree} runs for each of the three film-free tests (false-alarm rate below ${pct(
          coverage.false_alarm.upper_bound[0],
        )}) and ${coverage.false_alarm.count[1]} of ${paired} for each of the two film tests (below ${pct(
          coverage.false_alarm.upper_bound[1],
        )}); an independent check found 0 of ${INDEPENDENT.filmFreeTrials} for each film-free test and 0 of ${INDEPENDENT.pairedTrials} for all five.`,
      ),
    ),
  );

  // ------------------------------------------------------------ layout

  root.append(
    el(
      "header",
      { class: "view-head" },
      el("h1", {}, "What the QA programme catches"),
      el(
        "p",
        { class: "lead" },
        `Each of the ${coverage.faults.length} faults is put on simulated machines drawn from the error budget, at ten sizes. The first ${paired} machines get all five tests. `,
        `The three tests that need no film run on ${filmFree - paired} further machines, so they have ${filmFree} trials and the two film tests have ${paired}. `,
        `A test catches a fault at a size when it fails on at least ${levelText} of its machines. Select a cell to see its curve.`,
      ),
    ),
    el(
      "div",
      { class: "coverage-layout" },
      el(
        "div",
        { class: "matrix-block" },
        el("p", { class: "fine scroll-hint" }, "The table is wider than a narrow screen and scrolls sideways."),
        el("div", { class: "matrix-scroll", tabindex: "0", role: "region", "aria-label": "Fault by test matrix" }, matrix),
        matrixKey,
      ),
      el(
        "section",
        { class: "instrument detail", "aria-labelledby": "curve-heading" },
        detailTitle,
        detailText,
        chartHost,
        curveKey,
        slipText,
      ),
    ),
    el(
      "section",
      { class: "findings-block", "aria-labelledby": "findings-heading" },
      el("h2", { id: "findings-heading" }, "What the matrix says"),
      el(
        "p",
        { class: "fine" },
        "Findings of this model, with the counts behind them. Numbers marked as an independent check or as measured for the audit come from the reviewers' reports and are not in the data files of this page.",
      ),
      findings,
    ),
    el(
      "p",
      { class: "fine" },
      "With 100 trials the 95 % interval of a share of 95 % runs from 89 to 98 %, and with 500 trials from 93 to 97 %. ",
      meta.interval_note,
    ),
  );

  select(selected);
  return { select, show: () => {} };
}
