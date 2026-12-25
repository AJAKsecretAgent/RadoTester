// View 3, "The classifier": the held-out study of the network that answers
// on the first view, with its baselines, its confusions and its limits.

import { barChart, lineChart } from "./charts.js";
import { b, count, el, linear, mm, ofTotal, pct, pctInterval, responsive, signed, svg, withTip } from "./util.js";

// Short column names of the confusion matrix; the rows carry the full names.
const SHORT = {
  no_fault: "none",
  encoder_offset_joint_1: "joint 1",
  encoder_offset_joint_2: "joint 2",
  encoder_offset_joint_3: "joint 3",
  encoder_offset_joint_4: "joint 4",
  encoder_offset_joint_5: "joint 5",
  encoder_offset_joint_6: "joint 6",
  thermal_expansion: "warm arm",
  link_length: "segment",
  tool_offset: "source shift",
  tool_tilt: "source tilt",
  stale_calibration: "calibration",
  imager_shift_one: "1 cam shift",
  imager_shift_both: "2 cam shift",
  imager_tilt_one: "1 cam tilt",
  imager_tilt_both: "2 cam tilt",
  registration_noise: "jitter",
  registration_bias: "bias",
};

// Which of the three pairs is equivalent in kind in this survey, by the
// argument of the model card (docs/model_card.md, section "Groups").
const EQUIVALENT_IN_KIND = new Set(["tool_offset/tool_tilt", "imager_shift_both/registration_bias"]);

// Numbers of the model card that the data files do not hold: the smaller
// network that the local dashboard trains at start-up, scored on the same
// 9000 test surveys (docs/model_card.md, "The smaller model that the
// dashboard trains").
const DASHBOARD_MODEL = {
  exact: "81.7 % [80.9 to 82.5]",
  pair: "94.4 % [93.9 to 94.8]",
  noFaultUnanswered: "64.6 % [60.3 to 68.7]",
};

// ---- presentation choices (CSS pixels) ----
// Shares of a row above which a cell of the confusion table counts as a
// middle and as a strong tone. The style sheet gives each kind a colour for
// its number that keeps a contrast of 4.5 to 1 in both themes.
const MID_SHARE = 0.5;
const STRONG_SHARE = 0.65;
const CURVE_HEIGHT = 300;
const CALIBRATION_HEIGHT = 320;
// A bin of the calibration needs this many surveys to be drawn: the model
// card calls the 12 surveys below 0.3 too few for a rate.
const CALIBRATION_MIN_COUNT = 20;

export function createClassifierView(root, data, state, api) {
  const { classifier } = data;
  const classes = classifier.classes;
  const labelOf = new Map(classes.map((entry) => [entry.key, entry.label]));
  const perClass = classifier.recall[0].total;
  const testCount = classifier.set_sizes.test;
  const models = classifier.models;
  const oneImager = classifier.pairs.find((pair) => pair.classes.includes("imager_shift_one"));
  const gain = (models.network.accuracy.value - models.logistic_absolute.accuracy.value) * 100;

  // ------------------------------------------------------------ headline

  const stat = (label, value, detail) =>
    el("div", {}, el("p", { class: "stat-value" }, value), el("p", {}, label), el("p", { class: "quiet" }, detail));

  const headline = el(
    "div",
    { class: "stats" },
    stat(
      "Names the exact fault",
      pct(models.network.accuracy.value),
      `${pct(models.network.accuracy.low)} to ${pct(models.network.accuracy.high)}, ${ofTotal(models.network.accuracy)} surveys`,
    ),
    stat(
      "Names the fault or its look-alike",
      pct(classifier.group_accuracy.value),
      `${pct(oneImager.group_accuracy_without.value)} if the one-camera pair counts as wrong`,
    ),
    stat("A simple baseline", pct(models.logistic_absolute.accuracy.value), `The network adds ${gain.toFixed(1)} points`),
    stat(
      "Healthy machines left without an answer",
      pct(classifier.abstention.unanswered[0].value),
      `${ofTotal(classifier.abstention.unanswered[0])} surveys`,
    ),
  );

  // ------------------------------------------------------------ baselines

  const percentTicks = [0, 0.25, 0.5, 0.75, 1];
  const percentAxis = { max: 1, ticks: percentTicks, tickText: (value) => `${value * 100} %` };
  const modelRow = (label, model, kind) => ({
    label,
    value: model.accuracy.value,
    low: model.accuracy.low,
    high: model.accuracy.high,
    text: pctInterval(model.accuracy),
    tip: `${label}: ${ofTotal(model.accuracy)} right; top two ${pct(model.top_two.value)}`,
    kind,
  });
  const baselineHost = el("div", { class: "chart-host" });
  responsive(baselineHost, (width) =>
    barChart(
      width,
      [
        modelRow("The network", models.network, "key"),
        modelRow(
          classifier.reads_stereo_gaps ? "The network without the stereo gaps" : "The network with the stereo gaps",
          models.network_other_stereo,
          "plain",
        ),
        modelRow("Logistic regression with absolute values", models.logistic_absolute, "plain"),
        modelRow("Logistic regression, linear", models.logistic_linear, "ref"),
        modelRow("Always the same class", models.majority, "ref"),
      ],
      { ...percentAxis, axisLabel: `exact fault named, of ${count(testCount)} surveys it never saw`, labelWidth: 300 },
    ),
  );

  // ------------------------------------------------------------ confusion

  const pairKeys = new Set(
    classifier.pairs.flatMap((pair) => [`${pair.classes[0]}/${pair.classes[1]}`, `${pair.classes[1]}/${pair.classes[0]}`]),
  );
  const confusionNote = el("p", { class: "cell-note", "aria-live": "polite" });
  const confusionButtons = [];
  let chosen = state.confusion || { row: 12, column: 14 };

  function describeConfusion(row, column) {
    const value = classifier.confusion[row][column];
    const share = pct(value / perClass);
    const truth = classes[row].label;
    const named = classes[column].label;
    if (row === column) {
      return `\u201c${truth}\u201d: named rightly in ${value} of ${perClass} surveys (${share}).`;
    }
    const pair = pairKeys.has(`${classes[row].key}/${classes[column].key}`) ? " A look-alike pair." : "";
    return `\u201c${truth}\u201d named \u201c${named}\u201d: ${value} of ${perClass} surveys (${share}).${pair}`;
  }

  function chooseConfusion(row, column, focus) {
    chosen = { row, column };
    state.confusion = chosen;
    confusionButtons.forEach((buttons, r) =>
      buttons.forEach((button, c) => {
        const active = r === row && c === column;
        button.classList.toggle("is-active", active);
        button.tabIndex = active ? 0 : -1;
        if (active && focus) button.focus();
      }),
    );
    confusionNote.textContent = describeConfusion(row, column);
    api.changed();
  }

  const confusionTable = el(
    "table",
    { class: "confusion" },
    el(
      "thead",
      {},
      el(
        "tr",
        {},
        el("th", { class: "corner", scope: "col" }, "True fault"),
        classes.map((entry) => el("th", { scope: "col", title: entry.label }, el("span", {}, SHORT[entry.key] || entry.key))),
      ),
    ),
    el(
      "tbody",
      {},
      classes.map((entry, row) => {
        confusionButtons.push([]);
        return el(
          "tr",
          {},
          el("th", { scope: "row" }, entry.label),
          classes.map((other, column) => {
            const value = classifier.confusion[row][column];
            const share = value / perClass;
            const paired = pairKeys.has(`${entry.key}/${other.key}`);
            const button = el(
              "button",
              {
                type: "button",
                class: `cm${paired ? " cm-pair" : ""}${share > STRONG_SHARE ? " cm-strong" : share > MID_SHARE ? " cm-mid" : ""}`,
                style: `--share:${(share * 100).toFixed(1)}%`,
                "aria-label": describeConfusion(row, column),
                onclick: () => chooseConfusion(row, column, false),
                onpointerenter: () => {
                  confusionNote.textContent = describeConfusion(row, column);
                },
                onpointerleave: () => {
                  confusionNote.textContent = describeConfusion(chosen.row, chosen.column);
                },
                onkeydown: (event) => {
                  const moves = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] };
                  const move = moves[event.key];
                  if (!move) return;
                  event.preventDefault();
                  const last = classes.length - 1;
                  chooseConfusion(
                    Math.max(0, Math.min(last, row + move[0])),
                    Math.max(0, Math.min(last, column + move[1])),
                    true,
                  );
                },
              },
              value ? String(value) : "",
            );
            confusionButtons[row].push(button);
            return el("td", {}, button);
          }),
        );
      }),
    ),
  );

  // ------------------------------------------------------------ pairs

  const statementFor = (pair) =>
    classifier.statements.find(
      (statement) => statement.classes.length === 2 && pair.classes.every((key) => statement.classes.includes(key)),
    );
  const pairCards = classifier.pairs.map((pair) =>
    el(
      "article",
      {},
      el("h3", {}, pair.classes.map((key) => labelOf.get(key)).join(" and ")),
      el(
        "p",
        {},
        EQUIVALENT_IN_KIND.has(pair.classes.join("/"))
          ? "In this survey the two faults leave the same kind of trace."
          : "A limit of this network: the survey holds what separates them, and the network does not use it.",
      ),
      el(
        "dl",
        { class: "lines" },
        el("dt", {}, "Network made to choose between the two"),
        el("dd", {}, pctInterval(pair.network_forced)),
        el("dt", {}, "Boosted trees given only the four stereo gaps"),
        el("dd", {}, pctInterval(pair.gap_probe)),
        el("dt", {}, `Called by the other name, of ${count(pair.network_forced.total)} surveys`),
        el("dd", {}, String(pair.confused)),
      ),
    ),
  );
  const pairQuotes = classifier.pairs.map(statementFor).filter(Boolean);

  // ------------------------------------------------------------ node curve

  const curve = classifier.node_curve;
  const curveX = (nodes) => Math.log2(nodes);
  const curveSeries = (name, slot, marker, values) => ({
    name,
    slot,
    marker,
    points: values.map((proportion, index) => ({
      x: curveX(curve.node_counts[index]),
      y: proportion.value,
      tip: `${name}, ${curve.node_counts[index]} ${curve.node_counts[index] === 1 ? "position" : "positions"}: ${pctInterval(proportion)}`,
    })),
  });
  const nodeHost = el("div", { class: "chart-host" });
  responsive(nodeHost, (width) =>
    lineChart(
      width,
      [
        curveSeries("Spread evenly", 1, "circle", curve.even),
        curveSeries("Ranked by the model", 2, "square", curve.ranked),
        curveSeries("Drawn at random", 3, "triangle", curve.random),
      ],
      {
        height: CURVE_HEIGHT,
        label: "Exact-fault accuracy against the number of beam positions measured",
        x: {
          domain: [curveX(1) - 0.2, curveX(curve.node_counts[curve.node_counts.length - 1]) + 0.2],
          ticks: curve.node_counts.map((nodes) => ({ value: curveX(nodes), text: String(nodes) })),
          label: "beam positions measured (each step doubles the number)",
        },
        y: {
          domain: [0, 1],
          ticks: percentTicks.map((value) => ({ value, text: `${value * 100} %` })),
          label: "exact fault named",
        },
        refs: [{ y: curve.chance, label: `chance, ${pct(curve.chance)}` }],
      },
    ),
  );
  const eight = curve.node_counts.indexOf(8);
  const fromEight = [curve.even, curve.ranked, curve.random].flatMap((values) => values.slice(eight, -1).map((p) => p.value));
  const rankedMinusEven = curve.node_counts
    .slice(0, -1)
    .map((_, index) => (curve.ranked[index].value - curve.even[index].value) * 100);

  // ------------------------------------------------------------ abstention

  const abstention = classifier.abstention;
  const unansweredHost = el("div", { class: "chart-host" });
  responsive(unansweredHost, (width) =>
    barChart(
      width,
      classes.map((entry, index) => ({
        label: entry.label,
        value: abstention.unanswered[index].value,
        low: abstention.unanswered[index].low,
        high: abstention.unanswered[index].high,
        text: `${pct(abstention.unanswered[index].value)} \u00b7 ${abstention.unanswered[index].successes}`,
        tip: `${entry.label}: ${ofTotal(abstention.unanswered[index])} surveys left unanswered`,
        kind: index === 0 ? "key" : "plain",
      })),
      {
        max: 0.5,
        ticks: [0, 0.1, 0.2, 0.3, 0.4, 0.5],
        tickText: (value) => `${Math.round(value * 100)} %`,
        axisLabel: `surveys left without an answer, of ${perClass} per true fault`,
        labelWidth: 280,
      },
    ),
  );

  // ------------------------------------------------------------ calibration

  const calibration = classifier.calibration;
  const bins = calibration.counts
    .map((surveys, index) => ({ surveys, stated: calibration.stated[index], observed: calibration.observed[index] }))
    .filter((bin) => bin.surveys >= CALIBRATION_MIN_COUNT);
  const skipped = calibration.counts.filter((surveys) => surveys > 0 && surveys < CALIBRATION_MIN_COUNT);
  const middle = bins.filter((bin) => bin.stated >= 0.5 && bin.stated < 0.9);
  const middleGaps = middle.map((bin) => (bin.stated - bin.observed) * 100);
  const middleShare = middle.reduce((sum, bin) => sum + bin.surveys, 0) / testCount;
  const calibrationHost = el("div", { class: "chart-host" });
  responsive(calibrationHost, (width) => {
    const size = Math.min(width, CALIBRATION_HEIGHT + 60);
    const margin = { left: 50, right: 16, top: 22, bottom: 44 };
    const x = linear(0, 1, margin.left, size - margin.right);
    const y = linear(0, 1, CALIBRATION_HEIGHT - margin.bottom, margin.top);
    const chart = svg("svg", {
      class: "chart",
      width: String(size),
      height: String(CALIBRATION_HEIGHT),
      viewBox: `0 0 ${size} ${CALIBRATION_HEIGHT}`,
      role: "img",
      "aria-label": "Stated probability against observed accuracy",
    });
    for (const tick of percentTicks) {
      chart.append(
        svg("line", { class: "grid", x1: margin.left, x2: size - margin.right, y1: y(tick), y2: y(tick) }),
        svg("text", { class: "tick", x: margin.left - 8, y: y(tick) + 4, "text-anchor": "end" }, `${tick * 100} %`),
        svg("text", { class: "tick", x: x(tick), y: CALIBRATION_HEIGHT - margin.bottom + 17, "text-anchor": "middle" }, `${tick * 100} %`),
      );
    }
    chart.append(
      svg("line", { class: "threshold", x1: x(0), y1: y(0), x2: x(1), y2: y(1) }),
      svg("text", { class: "threshold-label", x: x(0.06), y: y(0.1) - 8 }, "stated = observed"),
      svg("text", { class: "axis-label", x: (margin.left + size - margin.right) / 2, y: CALIBRATION_HEIGHT - 8, "text-anchor": "middle" }, "probability the network states for its answer"),
      svg("text", { class: "axis-label", x: 4, y: 11 }, "share of those answers that are right"),
      svg("polyline", { class: "series-line slot-1", points: bins.map((bin) => `${x(bin.stated)},${y(bin.observed)}`).join(" ") }),
    );
    for (const bin of bins) {
      chart.append(
        withTip(
          svg("circle", { class: "marker slot-1", cx: x(bin.stated), cy: y(bin.observed), r: 3 + Math.sqrt(bin.surveys) / 9, tabindex: "0" }),
          () => `stated ${pct(bin.stated)}, observed ${pct(bin.observed)}, ${count(bin.surveys)} surveys`,
        ),
      );
    }
    const top = bins[bins.length - 1];
    chart.append(
      svg("text", { class: "point-label", x: x(top.stated) - 16, y: y(top.observed) + 4, "text-anchor": "end" }, `${count(top.surveys)} surveys`),
    );
    return chart;
  });

  // ------------------------------------------------------------ fault size

  const sizes = classifier.by_fault_size;
  const sizeRows = sizes.exact.map((exact, index) =>
    el(
      "tr",
      {},
      el("th", { scope: "row" }, `${pct(sizes.fraction_edges[index], 0)} to ${pct(sizes.fraction_edges[index + 1], 0)}`),
      el("td", {}, pctInterval(exact)),
      el("td", {}, pctInterval(sizes.group[index])),
      el("td", {}, count(exact.total)),
    ),
  );

  const quote = (entry) => el("blockquote", {}, el("b", {}, `${entry.title}. `), entry.text, el("cite", {}, " Model card"));
  const groupQuote = classifier.statements.find((entry) => entry.title === "What a group is");

  // ------------------------------------------------------------ layout

  const scrollTable = (label, table) => el("div", { class: "scroll", tabindex: "0", role: "region", "aria-label": label }, table);
  const pairShares = classifier.pairs.map((pair) => pair.right_member.value);

  root.append(
    el("h1", {}, "How good is the classifier"),
    el(
      "p",
      { class: "lead" },
      `Measured on ${count(testCount)} simulated surveys it never saw; this says nothing about real machines.`,
    ),
    headline,
    el(
      "section",
      { class: "stack", "aria-labelledby": "baseline-heading" },
      el("h2", { id: "baseline-heading" }, "Against simpler models"),
      el("p", { class: "caption" }, "Share of surveys where the exact fault is named. Whiskers: 95 % intervals."),
      baselineHost,
      el(
        "details",
        {},
        el("summary", {}, "How to read this"),
        el(
          "p",
          {},
          "The fair comparison is the third bar, a logistic regression on the survey numbers and their absolute values: ",
          b(pctInterval(models.logistic_absolute.accuracy)),
          ".",
        ),
        el("p", {}, "The network adds ", b(`${gain.toFixed(1)} points`), " to it."),
        el(
          "p",
          {},
          "A purely linear regression reaches ",
          b(pct(models.logistic_linear.accuracy.value)),
          ", because most faults occur with either sign: they change the spread of a survey and leave its mean alone.",
        ),
        el("p", {}, "That number shows that the problem is not linear. It is no yardstick for the network."),
        el("p", {}, "No stronger baseline, such as boosted trees on the whole survey, was run."),
      ),
    ),
    el(
      "section",
      { class: "stack", "aria-labelledby": "confusion-heading" },
      el("h2", { id: "confusion-heading" }, "What it mixes up"),
      el("p", { class: "caption" }, "Rows: the true fault. Columns: what the classifier named. Outlined: the three look-alike pairs."),
      scrollTable("What the classifier mixes up", confusionTable),
      confusionNote,
      el(
        "details",
        {},
        el("summary", {}, "How to read this"),
        el("p", {}, `Each row holds the ${perClass} test surveys of one true fault. A strong diagonal is good.`),
        el("p", {}, "Joint sensor faults, a warm arm, a changed segment and a stale calibration are named almost always."),
        el(
          "p",
          {},
          "Within a look-alike pair the network names the right member in ",
          b(`${pct(Math.min(...pairShares), 0)} to ${pct(Math.max(...pairShares), 0)}`),
          " of cases, little better than a coin.",
        ),
        el(
          "p",
          {},
          `\u201cNo fault\u201d is called for ${count(classifier.precision[0].total)} surveys and is right in `,
          b(pct(classifier.precision[0].value)),
          " of them.",
        ),
      ),
    ),
    el(
      "section",
      { class: "stack", "aria-labelledby": "pairs-heading" },
      el("h2", { id: "pairs-heading" }, "The three look-alike pairs"),
      el("p", { class: "caption" }, "Two pairs leave the same kind of trace; the third is this network's limit."),
      el("div", { class: "cards" }, pairCards),
      el(
        "details",
        {},
        el("summary", {}, "What the model card says"),
        el(
          "p",
          {},
          "The ",
          b(pctInterval(classifier.group_accuracy)),
          " counts every confusion within the three pairs as right. It is accuracy up to what this network confuses.",
        ),
        el(
          "p",
          {},
          "It is not accuracy up to what a survey could separate. Counting the one-camera confusions as errors gives ",
          b(pctInterval(oneImager.group_accuracy_without)),
          ".",
        ),
        el("p", {}, "Giving the network the pattern of the stereo gaps is future work."),
        groupQuote ? quote(groupQuote) : null,
        pairQuotes.map(quote),
      ),
    ),
    el(
      "div",
      { class: "two-up" },
      el(
        "section",
        { class: "stack", "aria-labelledby": "nodes-heading" },
        el("h2", { id: "nodes-heading" }, "How many beam positions it needs"),
        el("p", { class: "caption" }, "Accuracy levels off at about eight positions."),
        el(
          "ul",
          { class: "legend" },
          el("li", {}, el("span", { class: "key key-circle slot-1" }), "spread evenly"),
          el("li", {}, el("span", { class: "key key-square slot-2" }), "ranked highest by the full model"),
          el("li", {}, el("span", { class: "key key-triangle slot-3" }), `drawn at random (mean of ${curve.random_draw_count} draws)`),
        ),
        nodeHost,
        el(
          "details",
          {},
          el("summary", {}, "How to read this"),
          el(
            "p",
            {},
            "One network was refitted for each choice of positions. From 8 to 64 positions every way of choosing gives ",
            b(`${pct(Math.min(...fromEight))} to ${pct(Math.max(...fromEight))}`),
            `, against ${pct(models.network.accuracy.value)} with all ${curve.node_counts[curve.node_counts.length - 1]}.`,
          ),
          el("p", {}, "A negative result: letting the model rank the positions is no better than spreading them evenly."),
          el(
            "p",
            {},
            "Ranked minus even is between ",
            b(`${signed(Math.min(...rankedMinusEven), 1)} and ${signed(Math.max(...rankedMinusEven), 1)} points`),
            ", against intervals of about 0.8 points either way on each of the two numbers.",
          ),
        ),
      ),
      el(
        "section",
        { class: "stack", "aria-labelledby": "calibration-heading" },
        el("h2", { id: "calibration-heading" }, "Can its probabilities be believed"),
        el("p", { class: "caption" }, "Only near the top. Larger dots hold more surveys."),
        calibrationHost,
        el(
          "details",
          {},
          el("summary", {}, "How to read this"),
          el(
            "p",
            {},
            "Where the network states between 50 % and 90 %, it is ",
            b(`${Math.min(...middleGaps).toFixed(1)} to ${Math.max(...middleGaps).toFixed(1)} points`),
            " too confident, and ",
            b(pct(middleShare, 0)),
            " of the surveys fall there.",
          ),
          el("p", {}, "Expected calibration error: ", b(calibration.expected_error.toFixed(3)), "."),
          skipped.length
            ? el(
                "p",
                {},
                `Bins with fewer than ${CALIBRATION_MIN_COUNT} surveys (${skipped.join(" and ")}) are too few for a rate and are left out.`,
              )
            : null,
        ),
      ),
    ),
    el(
      "section",
      { class: "stack", "aria-labelledby": "abstention-heading" },
      el("h2", { id: "abstention-heading" }, "When it declines to answer"),
      el("p", { class: "caption" }, "Share of surveys left without an answer, by true fault, with the count."),
      unansweredHost,
      el(
        "details",
        {},
        el("summary", {}, "How to read this"),
        el(
          "p",
          {},
          "The network answers only when the probability of its answer, together with its look-alike, reaches ",
          b(pct(abstention.threshold)),
          ".",
        ),
        el(
          "p",
          {},
          `That level was set on validation data so that ${pct(abstention.target_accuracy, 0)} of the answers are right at pair level. The target was fixed before the run.`,
        ),
        el(
          "p",
          {},
          "On the test set it answers ",
          b(pctInterval(abstention.answered)),
          " of the surveys. Of those it is right at pair level in ",
          b(pctInterval(abstention.right_group)),
          ", just under its target.",
        ),
        el(
          "p",
          {},
          "The cost falls on healthy machines: ",
          b(pctInterval(abstention.unanswered[0])),
          " of the surveys without a fault get no answer.",
        ),
        el("p", {}, "When it does say \u201cno fault\u201d, it is right in ", b(pctInterval(abstention.no_fault_calls_right)), " of all such calls."),
        el(
          "p",
          {},
          "Among the calls it is confident enough to give, it is right in ",
          b(pctInterval(abstention.no_fault_answers_right)),
          ".",
        ),
        el("p", {}, "Whiskers: 95 % Wilson intervals."),
      ),
    ),
    el(
      "section",
      { class: "stack", "aria-labelledby": "sizes-heading" },
      el("h2", { id: "sizes-heading" }, "Small faults"),
      el("p", { class: "caption" }, "Accuracy by size of the fault, as a share of its range."),
      scrollTable(
        "Accuracy by size of the fault",
        el(
          "table",
          { class: "plain-table" },
          el(
            "thead",
            {},
            el(
              "tr",
              {},
              el("th", { scope: "col" }, "Size"),
              el("th", { scope: "col" }, "Exact fault named"),
              el("th", { scope: "col" }, "Fault or look-alike named"),
              el("th", { scope: "col" }, "Surveys"),
            ),
          ),
          el("tbody", {}, sizeRows),
        ),
      ),
    ),
    el(
      "section",
      { class: "stack", "aria-labelledby": "limits-heading" },
      el("h2", { id: "limits-heading" }, "Limits"),
      el(
        "ul",
        { class: "points" },
        el(
          "li",
          {},
          `It was trained on ${count(classifier.set_sizes.train)} other simulated surveys. No survey of a real machine was used anywhere.`,
        ),
        el(
          "li",
          {},
          `It always names one of its ${classes.length} classes. A fault it has never seen gets a name it knows, possibly with a high probability.`,
        ),
        el("li", {}, "Every training survey has at most one fault. Two faults at once were not evaluated."),
        el(
          "li",
          {},
          `Every survey sits on this project's error budget, and the measurement noise of ${mm(data.scenarios.survey.measurement_noise_mm, 1)} per miss is an assumption.`,
        ),
        el("li", {}, "On a machine with other everyday errors the accuracy is unknown."),
        el(
          "li",
          {},
          `A survey of the beam and the laser at all ${data.meta.nodes.count} beam positions is a simulated measurement. It is not a routine QA test.`,
        ),
        el("li", {}, `The local dashboard trains a smaller network. On the same surveys it names the exact fault in ${DASHBOARD_MODEL.exact}.`),
        el(
          "li",
          {},
          `That network names the fault or its look-alike in ${DASHBOARD_MODEL.pair} and leaves ${DASHBOARD_MODEL.noFaultUnanswered} of healthy machines without an answer (model card).`,
        ),
        el("li", {}, "The rule that forms the pairs was revised once after a test confusion matrix had been seen."),
        el(
          "li",
          {},
          "The protocol was then frozen and the whole study repeated on new data with a new seed. The numbers on this page are from that repetition.",
        ),
      ),
    ),
  );

  chooseConfusion(chosen.row, chosen.column, false);
  return { show: () => {} };
}
