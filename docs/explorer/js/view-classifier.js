// View 3, "Judge the classifier": the held-out study of the network that
// answers the scenarios, with its baselines, its confusions and its limits.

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

  const tile = (label, value, detail) =>
    el("div", { class: "tile" }, el("span", { class: "tile-label" }, label), el("span", { class: "tile-value" }, value), el("span", { class: "tile-detail" }, detail));

  const headline = el(
    "div",
    { class: "tiles" },
    tile("Exact fault named", pct(models.network.accuracy.value), `interval ${pct(models.network.accuracy.low)} to ${pct(models.network.accuracy.high)} \u00b7 ${ofTotal(models.network.accuracy)}`),
    tile(
      "Fault, or the other member of a pair this network confuses",
      pct(classifier.group_accuracy.value),
      `interval ${pct(classifier.group_accuracy.low)} to ${pct(classifier.group_accuracy.high)} \u00b7 ${pct(
        oneImager.group_accuracy_without.value,
      )} if the one-camera pair, which the survey could separate, is not forgiven`,
    ),
    tile(
      "A simple baseline, for comparison",
      pct(models.logistic_absolute.accuracy.value),
      `logistic regression on the numbers and their absolute values. The network adds ${gain.toFixed(1)} points.`,
    ),
    tile(
      "Fault-free machines left without an answer",
      pct(classifier.abstention.unanswered[0].value),
      `${ofTotal(classifier.abstention.unanswered[0])} surveys of machines with no fault`,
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
        modelRow("Logistic regression, numbers and absolute values", models.logistic_absolute, "plain"),
        modelRow("Logistic regression, numbers alone (linear)", models.logistic_linear, "ref"),
        modelRow("Always the same class (chance)", models.majority, "ref"),
      ],
      { ...percentAxis, axisLabel: `exact fault named, of ${count(testCount)} held-out surveys`, labelWidth: 300 },
    ),
  );

  // ------------------------------------------------------------ confusion

  const pairKeys = new Set(
    classifier.pairs.flatMap((pair) => [`${pair.classes[0]}/${pair.classes[1]}`, `${pair.classes[1]}/${pair.classes[0]}`]),
  );
  const confusionNote = el("p", { class: "matrix-note", "aria-live": "polite" });
  const confusionButtons = [];
  let chosen = state.confusion || { row: 12, column: 14 };

  function describeConfusion(row, column) {
    const value = classifier.confusion[row][column];
    const share = pct(value / perClass);
    const truth = classes[row].label;
    const named = classes[column].label;
    if (row === column) {
      return `True class \u201c${truth}\u201d: named rightly in ${value} of ${perClass} surveys (${share}).`;
    }
    const pair = pairKeys.has(`${classes[row].key}/${classes[column].key}`) ? " These two form one of the three pairs." : "";
    return `True class \u201c${truth}\u201d, named \u201c${named}\u201d: ${value} of ${perClass} surveys (${share}).${pair}`;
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
        el("th", { class: "corner", scope: "col" }, "True class (rows), class named (columns)"),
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
                class: `cm${row === column ? " cm-diagonal" : ""}${paired ? " cm-pair" : ""}${share > 0.55 ? " cm-strong" : ""}`,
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
  const pairCards = classifier.pairs.map((pair) => {
    const equivalent = EQUIVALENT_IN_KIND.has(pair.classes.join("/"));
    const statement = statementFor(pair);
    return el(
      "article",
      { class: `pair ${equivalent ? "pair-kind" : "pair-limit"}` },
      el("h3", {}, pair.classes.map((key) => labelOf.get(key)).join(" and ")),
      el(
        "p",
        { class: "pair-verdict" },
        el("span", { class: `stamp stamp-${equivalent ? "none" : "warn"}` }, equivalent ? "Equivalent in kind" : "A limit of this network"),
        equivalent
          ? " In this survey the two faults leave the same kind of trace."
          : " The survey holds what separates them, and this network does not use it.",
      ),
      el(
        "dl",
        { class: "pair-numbers" },
        el("dt", {}, "Network made to choose between the two"),
        el("dd", {}, pctInterval(pair.network_forced)),
        el("dt", {}, "Boosted trees given only the four stereo gaps"),
        el("dd", {}, pctInterval(pair.gap_probe)),
        el("dt", {}, `Surveys called by the name of the other member, of ${count(pair.network_forced.total)}`),
        el("dd", {}, String(pair.confused)),
      ),
      statement ? el("blockquote", {}, statement.text, el("cite", {}, "Model card")) : null,
    );
  });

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
      tip: `${name}, ${curve.node_counts[index]} ${curve.node_counts[index] === 1 ? "node" : "nodes"}: ${pctInterval(proportion)}`,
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
        label: "Exact-fault accuracy against the number of nodes measured",
        x: {
          domain: [curveX(1) - 0.2, curveX(curve.node_counts[curve.node_counts.length - 1]) + 0.2],
          ticks: curve.node_counts.map((nodes) => ({ value: curveX(nodes), text: String(nodes) })),
          label: "nodes measured (each step doubles the number)",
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
        axisLabel: `surveys left without an answer, of ${perClass} per class`,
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
  const calibrationHost = el("div", { class: "chart-host chart-square" });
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
      el("th", { scope: "row" }, `${pct(sizes.fraction_edges[index], 0)} to ${pct(sizes.fraction_edges[index + 1], 0)} of the range`),
      el("td", {}, pctInterval(exact)),
      el("td", {}, pctInterval(sizes.group[index])),
      el("td", {}, count(exact.total)),
    ),
  );

  const statement = (title) => classifier.statements.find((entry) => entry.title === title);
  const quote = (title) => {
    const entry = statement(title);
    return entry ? el("blockquote", {}, el("b", {}, `${entry.title}. `), entry.text, el("cite", {}, "Model card")) : null;
  };

  // ------------------------------------------------------------ layout

  root.append(
    el(
      "header",
      { class: "view-head" },
      el("h1", {}, "Judge the classifier fairly"),
      el(
        "p",
        { class: "lead" },
        `Everything here was measured on ${count(testCount)} simulated surveys that the network never saw, ${perClass} for each of ${classes.length} classes. `,
        `It was trained on ${count(classifier.set_sizes.train)} others. No survey of a real machine was used anywhere, so these numbers say nothing about real machines.`,
      ),
    ),
    headline,
    el(
      "section",
      { class: "instrument", "aria-labelledby": "baseline-heading" },
      el("h2", { id: "baseline-heading" }, "Against simple models"),
      el(
        "p",
        {},
        "The fair comparison is the third bar: a logistic regression given the numbers of the survey and their absolute values reaches ",
        b(pctInterval(models.logistic_absolute.accuracy)),
        ", so the network adds ",
        b(`${gain.toFixed(1)} points`),
        ". A purely linear regression reaches ",
        b(pct(models.logistic_linear.accuracy.value)),
        " because most faults occur with either sign: they change the spread of a survey and leave its mean alone. That number explains why the problem is not linear. It is no yardstick for the network. No stronger baseline, such as boosted trees on the whole survey, was run.",
      ),
      baselineHost,
      el("p", { class: "fine" }, "Whiskers: 95 % Wilson intervals."),
    ),
    el(
      "section",
      { class: "instrument", "aria-labelledby": "confusion-heading" },
      el("h2", { id: "confusion-heading" }, "What it confuses"),
      el(
        "p",
        {},
        `Each row is one true class with its ${perClass} test surveys; each column is the class the network named. A dark diagonal is good. `,
        "The outlined cells are the three pairs it confuses. Select or hover a cell for its count.",
      ),
      el(
        "div",
        { class: "confusion-layout" },
        el(
          "div",
          { class: "confusion-block" },
          el("p", { class: "fine scroll-hint" }, "The table is wider than a narrow screen and scrolls sideways."),
          el("div", { class: "matrix-scroll", tabindex: "0", role: "region", "aria-label": "Confusion matrix" }, confusionTable),
        ),
        el(
          "div",
          { class: "confusion-side" },
          el("h3", {}, "Selected cell"),
          confusionNote,
      el(
        "p",
        {},
        "Joint sensor faults, a warm arm, a changed segment and a stale calibration are named almost always. Three pairs are confused with each other, and within a pair the network names the right member in ",
        b(`${pct(Math.min(...classifier.pairs.map((pair) => pair.right_member.value)), 0)} to ${pct(Math.max(...classifier.pairs.map((pair) => pair.right_member.value)), 0)}`),
        " of cases, little better than a coin. ",
        `\u201cNo fault\u201d is called for ${count(classifier.precision[0].total)} surveys and is right in `,
        b(pct(classifier.precision[0].value)),
        " of them.",
      ),
        ),
      ),
    ),
    el(
      "section",
      { class: "instrument", "aria-labelledby": "pairs-heading" },
      el("h2", { id: "pairs-heading" }, "The three pairs: two are equivalent in kind, one is a limit of this network"),
      quote("What a group is"),
      el("div", { class: "pairs" }, pairCards),
      el(
        "p",
        {},
        "The pair-level accuracy of ",
        b(pct(classifier.group_accuracy.value)),
        " forgives every confusion within the three pairs. It is accuracy up to what this network confuses. It is not accuracy up to what a survey could separate: counting the one-camera confusions as errors gives ",
        b(pctInterval(oneImager.group_accuracy_without)),
        ". Giving the network the pattern of the stereo gaps is future work.",
      ),
    ),
    el(
      "div",
      { class: "bench-split" },
      el(
        "section",
        { class: "instrument", "aria-labelledby": "nodes-heading" },
        el("h2", { id: "nodes-heading" }, "How many nodes does it need?"),
        el(
          "p",
          {},
          "One network was refitted for each choice of nodes. Accuracy levels off at about eight nodes: from 8 to 64 nodes every way of choosing gives ",
          b(`${pct(Math.min(...fromEight))} to ${pct(Math.max(...fromEight))}`),
          `, against ${pct(models.network.accuracy.value)} with all ${curve.node_counts[curve.node_counts.length - 1]}. `,
          "A negative result: letting the model rank the nodes is no better than spreading them evenly. Ranked minus even is between ",
          b(`${signed(Math.min(...rankedMinusEven), 1)} and ${signed(Math.max(...rankedMinusEven), 1)} points`),
          ", against intervals of about 0.8 points either way on each of the two numbers.",
        ),
        el(
          "ul",
          { class: "legend" },
          el("li", {}, el("span", { class: "key key-circle slot-1" }), "spread evenly over the directions"),
          el("li", {}, el("span", { class: "key key-square slot-2" }), "the nodes the full model ranks highest"),
          el("li", {}, el("span", { class: "key key-triangle slot-3" }), `drawn at random (mean of ${curve.random_draw_count} draws)`),
        ),
        nodeHost,
      ),
      el(
        "section",
        { class: "instrument", "aria-labelledby": "calibration-heading" },
        el("h2", { id: "calibration-heading" }, "Can its probabilities be believed?"),
        el(
          "p",
          {},
          "Only at the top. Where the network states between 50 % and 90 %, it is ",
          b(`${Math.min(...middleGaps).toFixed(1)} to ${Math.max(...middleGaps).toFixed(1)} points`),
          " too confident, and ",
          b(pct(middleShare, 0)),
          " of the surveys fall there. Expected calibration error: ",
          b(calibration.expected_error.toFixed(3)),
          ". Larger dots hold more surveys.",
          skipped.length ? ` Bins with fewer than ${CALIBRATION_MIN_COUNT} surveys (${skipped.join(" and ")}) are too few for a rate and are left out.` : "",
        ),
        calibrationHost,
      ),
    ),
    el(
      "section",
      { class: "instrument", "aria-labelledby": "abstention-heading" },
      el("h2", { id: "abstention-heading" }, "Declining to answer, and what it costs"),
      el(
        "p",
        {},
        "The network answers only when the probability of its answer, together with the fault it confuses with it, reaches ",
        b(pct(abstention.threshold)),
        `. That level was set on validation data to make ${pct(abstention.target_accuracy, 0)} of the answers right at pair level; the target was fixed before the run. On the test set it answers `,
        b(pctInterval(abstention.answered)),
        " of the surveys and is right at pair level in ",
        b(pctInterval(abstention.right_group)),
        " of those, just under its target.",
      ),
      el(
        "p",
        {},
        "The cost falls on healthy machines: ",
        b(pctInterval(abstention.unanswered[0])),
        " of the surveys without a fault get no answer. When the network does say \u201cno fault\u201d, it is right in ",
        b(pctInterval(abstention.no_fault_calls_right)),
        " of all such calls and in ",
        b(pctInterval(abstention.no_fault_answers_right)),
        " of those it is confident enough to give.",
      ),
      unansweredHost,
      el("p", { class: "fine" }, "The number after each percentage is the count of unanswered surveys. Whiskers: 95 % Wilson intervals."),
    ),
    el(
      "section",
      { class: "instrument", "aria-labelledby": "limits-heading" },
      el("h2", { id: "limits-heading" }, "Small faults, and other limits"),
      el("p", { class: "fine scroll-hint" }, "The table is wider than a narrow screen and scrolls sideways."),
      el(
        "div",
        { class: "matrix-scroll", tabindex: "0", role: "region", "aria-label": "Accuracy by size of the fault" },
        el(
          "table",
          { class: "plain-table" },
          el(
            "thead",
            {},
            el("tr", {}, el("th", { scope: "col" }, "Size of the fault"), el("th", { scope: "col" }, "Exact fault named"), el("th", { scope: "col" }, "Fault or pair named"), el("th", { scope: "col" }, "Surveys")),
          ),
          el("tbody", {}, sizeRows),
        ),
      ),
      el(
        "ul",
        { class: "plain-list" },
        el("li", {}, `The network always names one of its ${classes.length} classes. A fault it has never seen gets the name of a class it knows, possibly with a high stated probability.`),
        el("li", {}, "Every training survey has at most one fault. Two faults at once were not evaluated."),
        el("li", {}, `The background of every survey is this project's error budget, and the measurement noise of ${mm(data.scenarios.survey.measurement_noise_mm, 1)} per miss is an assumption. On a machine with other everyday errors the accuracy is unknown.`),
        el("li", {}, `A survey of the beam and the laser at all ${data.meta.nodes.count} nodes is a simulated measurement. It is not a routine QA test.`),
        el(
          "li",
          {},
          `The local dashboard trains a smaller network when it starts. On the same test surveys it names the exact fault in ${DASHBOARD_MODEL.exact} and the fault or its pair in ${DASHBOARD_MODEL.pair}, and it leaves ${DASHBOARD_MODEL.noFaultUnanswered} of fault-free machines without an answer (model card).`,
        ),
        el(
          "li",
          {},
          "During development the rule that forms the pairs was revised once after a test confusion matrix had been seen. The protocol was then frozen and the whole study repeated on new data with a new seed; the numbers on this page are from that repetition.",
        ),
      ),
    ),
  );

  chooseConfusion(chosen.row, chosen.column, false);
  return { show: () => {} };
}
