// View 4, "Error budget": what each everyday inaccuracy contributes on a
// machine in working order, the end-to-end distribution, and a systematic
// against a random error of the same size.

import { barChart, lineChart } from "./charts.js";
import { decodeFilm, drawFilm } from "./film.js";
import { b, count, el, linear, mm, mm3, onResize, onThemeChange, pct, responsive, svg, withTip } from "./util.js";

// ---- presentation choices (CSS pixels) ----
const HISTOGRAM_HEIGHT = 300;
const PROFILE_HEIGHT = 300;

// Published static end-to-end results that the project's README cites
// (its references 2, 7 and 9). The band drawn on the histogram is the first
// of them; its report is the one that meta.json lists under `source`. The
// third was checked against the abstract of its paper only.
const PUBLISHED = {
  band: { from: 0.3, to: 0.7, source: "the 2011 report" },
  studies:
    "0.29 \u00b1 0.10 to 0.53 \u00b1 0.16 mm in one commissioning study of one system (Phys Med Biol 2008;53(17):4697-4718) and 0.40 \u00b1 0.18 to 0.55 \u00b1 0.20 mm in more than 200 film tests on one system (Phys Med Biol 2018;63(16):165015; abstract read only)",
};

/** Journal, volume and pages of a report of meta.json, without its authors. */
function journalOf(report) {
  const found = report ? report.citation.match(/",\s*([^,]+),\s*doi/) : null;
  return found ? found[1] : "";
}

export function createBudgetView(root, data) {
  const { meta, budget } = data;
  const bandJournal = journalOf(meta.reports.find((report) => report.name === PUBLISHED.band.source));
  const bandSource = bandJournal ? `${PUBLISHED.band.source}, ${bandJournal}` : PUBLISHED.band.source;
  const sourceMeta = new Map(meta.error_sources.map((source) => [source.key, source]));
  const alone = budget.alone;
  const ranked = alone.sources
    .map((key, index) => ({ key, value: alone.rms_mm[index] }))
    .sort((first, second) => second.value - first.value);

  // ------------------------------------------------------------ sources

  const sourcesHost = el("div", { class: "chart-host" });
  responsive(sourcesHost, (width) =>
    barChart(
      width,
      [
        ...ranked.map((entry) => ({
          label: sourceMeta.get(entry.key).label,
          value: entry.value,
          text: mm3(entry.value),
          tip: `${sourceMeta.get(entry.key).label} alone: ${mm3(entry.value)} RMS. Size assumed: ${sourceMeta.get(entry.key).nominal}.`,
          kind: "plain",
        })),
        { label: "All seven together", value: alone.all_together_rms_mm, text: mm3(alone.all_together_rms_mm), kind: "key" },
        { label: "Root sum of squares of the seven", value: alone.root_sum_square_mm, text: mm3(alone.root_sum_square_mm), kind: "ref" },
      ],
      {
        max: 0.25,
        ticks: [0, 0.05, 0.1, 0.15, 0.2, 0.25],
        tickText: (value) => value.toFixed(2),
        axisLabel: `RMS dose shift over ${alone.sample_count} simulated deliveries (mm)`,
        labelWidth: 270,
      },
    ),
  );

  // ------------------------------------------------------------ sobol

  const sobolHost = (measure) => {
    const host = el("div", { class: "chart-host" });
    const indices = budget.sobol[measure];
    responsive(host, (width) =>
      barChart(
        width,
        ranked.map((entry) => {
          const index = budget.sobol.sources.indexOf(entry.key);
          const value = indices.total_order[index];
          const half = indices.total_order_conf[index];
          return {
            label: sourceMeta.get(entry.key).label,
            value,
            low: Math.max(value - half, 0),
            high: value + half,
            text: `${value.toFixed(2)} \u00b1 ${half.toFixed(2)}`,
            kind: "plain",
          };
        }),
        {
          max: 1,
          ticks: [0, 0.25, 0.5, 0.75, 1],
          tickText: (value) => String(value),
          axisLabel: `total-order index for the ${measure === "offset" ? "dose shift" : "edge blur"}`,
          labelWidth: 270,
        },
      ),
    );
    return host;
  };
  const toolIndex = budget.sobol.sources.indexOf("tool_pose");

  // ------------------------------------------------------------ histogram

  const histogram = budget.histogram;
  const histogramHost = el("div", { class: "chart-host" });
  responsive(histogramHost, (width) => {
    const margin = { left: 50, right: 16, top: 34, bottom: 44 };
    const plotBottom = HISTOGRAM_HEIGHT - margin.bottom;
    const last = histogram.edges_mm[histogram.edges_mm.length - 1];
    const tallest = Math.max(...histogram.counts);
    const yMax = Math.ceil(tallest / 100) * 100;
    const x = linear(0, Math.max(last, 1), margin.left, width - margin.right);
    const y = linear(0, yMax, plotBottom, margin.top);
    const chart = svg("svg", {
      class: "chart",
      width: String(width),
      height: String(HISTOGRAM_HEIGHT),
      viewBox: `0 0 ${width} ${HISTOGRAM_HEIGHT}`,
      role: "img",
      "aria-label": "Histogram of the end-to-end dose shift of simulated deliveries",
    });
    chart.append(
      svg("rect", {
        class: "span",
        x: x(PUBLISHED.band.from),
        y: margin.top,
        width: x(PUBLISHED.band.to) - x(PUBLISHED.band.from),
        height: plotBottom - margin.top,
      }),
      svg(
        "text",
        { class: "span-label", x: (x(PUBLISHED.band.from) + x(PUBLISHED.band.to)) / 2, y: margin.top + 14, "text-anchor": "middle" },
        width < 520 ? "published" : `published for real machines, ${PUBLISHED.band.from} to ${PUBLISHED.band.to} mm`,
      ),
    );
    for (let tick = 0; tick <= yMax; tick += 100) {
      chart.append(
        svg("line", { class: "grid", x1: margin.left, x2: width - margin.right, y1: y(tick), y2: y(tick) }),
        svg("text", { class: "tick", x: margin.left - 8, y: y(tick) + 4, "text-anchor": "end" }, String(tick)),
      );
    }
    for (let tick = 0; tick <= 1.0001; tick += 0.1) {
      chart.append(
        svg("line", { class: "axis", x1: x(tick), x2: x(tick), y1: plotBottom, y2: plotBottom + 4 }),
        svg("text", { class: "tick", x: x(tick), y: plotBottom + 17, "text-anchor": "middle" }, tick.toFixed(1)),
      );
    }
    histogram.counts.forEach((deliveries, index) => {
      if (!deliveries) return;
      const from = histogram.edges_mm[index];
      const to = histogram.edges_mm[index + 1];
      chart.append(
        withTip(
          svg("rect", {
            class: "bar bar-plain",
            x: x(from) + 0.5,
            y: y(deliveries),
            width: Math.max(x(to) - x(from) - 1, 1),
            height: plotBottom - y(deliveries),
            tabindex: "0",
          }),
          () => `${from.toFixed(2)} to ${to.toFixed(2)} mm: ${deliveries} of ${count(histogram.sample_count)} deliveries`,
        ),
      );
    });
    chart.append(
      svg("line", { class: "axis", x1: margin.left, x2: width - margin.right, y1: plotBottom, y2: plotBottom }),
      svg("text", { class: "axis-label", x: (margin.left + width - margin.right) / 2, y: plotBottom + 36, "text-anchor": "middle" }, "distance between delivered and planned dose centre (mm)"),
      svg("text", { class: "axis-label", x: 4, y: 11 }, `deliveries per ${histogram.bin_width_mm} mm, of ${count(histogram.sample_count)}`),
      svg("line", { class: "threshold", x1: x(histogram.tolerance_mm), x2: x(histogram.tolerance_mm), y1: margin.top - 12, y2: plotBottom }),
      // On a narrow chart the top line has no room for a third label.
      svg("text", { class: "threshold-label", x: x(histogram.tolerance_mm) - 5, y: width < 520 ? margin.top + 34 : margin.top - 4, "text-anchor": "end" }, `tolerance ${histogram.tolerance_mm} mm`),
      svg("line", { class: "mark-line", x1: x(histogram.mean_mm), x2: x(histogram.mean_mm), y1: margin.top - 12, y2: plotBottom }),
      svg("text", { class: "point-label", x: x(histogram.mean_mm) - 5, y: margin.top - 4, "text-anchor": "end" }, "mean"),
      svg("line", { class: "mark-line", x1: x(histogram.percentile_95_mm), x2: x(histogram.percentile_95_mm), y1: margin.top - 12, y2: plotBottom }),
      svg("text", { class: "point-label", x: x(histogram.percentile_95_mm) + 5, y: margin.top - 4 }, "95th percentile"),
    );
    return chart;
  });

  // ------------------------------------------------------------ systematic against random

  const comparison = budget.systematic_vs_random;
  const encoding = comparison.films;
  const plane = encoding.planes.find((entry) => entry.name === comparison.film);
  const cases = [
    { key: "plan", title: "Plan", text: "no error" },
    { key: "systematic", title: "Systematic", text: `the same ${comparison.magnitude_mm} mm error at every node` },
    { key: "random", title: "Random", text: `a new ${comparison.magnitude_mm} mm error at every node` },
  ];
  const films = cases.map((entry) => ({ ...entry, values: decodeFilm(comparison.cases[entry.key].film), canvas: el("canvas", { role: "img", "aria-label": `${entry.title}: dose on the ${comparison.film} film` }) }));
  const drawFilms = () => {
    for (const film of films) {
      const offset = comparison.cases[film.key].offset_mm;
      drawFilm(film.canvas, film.values, {
        encoding,
        axes: ["x", "z"],
        planned: plane.planned_centroid_uv_mm,
        delivered: film.key === "plan" ? null : [plane.planned_centroid_uv_mm[0] + offset[0], plane.planned_centroid_uv_mm[1] + offset[2]],
        levels: comparison.blur_levels,
      });
    }
  };
  const lightbox = el(
    "div",
    { class: "lightbox lightbox-three" },
    films.map((film) =>
      el(
        "figure",
        { class: "film" },
        film.canvas,
        el(
          "figcaption",
          {},
          el("b", {}, film.title),
          ` \u00b7 ${film.text}. Shift ${mm(comparison.cases[film.key].shift_mm)}, edge ${mm(comparison.cases[film.key].blur_mm)}.`,
        ),
      ),
    ),
  );
  onResize(lightbox, drawFilms);
  onThemeChange(drawFilms);

  const profileHost = el("div", { class: "chart-host" });
  const profileEnd = comparison.profile_start_mm + comparison.profile_step_mm * (comparison.cases.plan.profile.length - 1);
  responsive(profileHost, (width) =>
    lineChart(
      width,
      cases.map((entry, index) => ({
        name: entry.title,
        slot: index + 1,
        marker: null,
        dashed: entry.key === "random",
        points: comparison.cases[entry.key].profile.map((dose, step) => ({
          x: comparison.profile_start_mm + step * comparison.profile_step_mm,
          y: dose,
        })),
      })),
      {
        height: PROFILE_HEIGHT,
        label: "Dose along a line through the target centre for the plan, a systematic and a random error",
        x: {
          domain: [comparison.profile_start_mm, profileEnd],
          ticks: [-30, -20, -10, 0, 10, 20, 30].map((value) => ({ value, text: String(value) })),
          label: "position across the film through the target centre (mm)",
        },
        y: {
          domain: [0, 1],
          ticks: [0, 0.25, 0.5, 0.75, 1].map((value) => ({ value, text: `${value * 100} %` })),
          label: "dose, as a share of the largest planned dose",
        },
      },
    ),
  );

  // ------------------------------------------------------------ layout

  const systematic = comparison.cases.systematic;
  const random = comparison.cases.random;
  root.append(
    el(
      "header",
      { class: "view-head" },
      el("h1", {}, "The error budget of a machine in working order"),
      el(
        "p",
        { class: "lead" },
        "An error budget lists what can push a beam off target on a healthy machine, with a size for each. The sizes here are assumptions, each set so that its part of the simulator matches a published measurement or sits inside a published tolerance. Nothing was tuned to the end-to-end result.",
      ),
    ),
    el(
      "section",
      { class: "instrument", "aria-labelledby": "sources-heading" },
      el("h2", { id: "sources-heading" }, "What each source contributes alone"),
      el(
        "p",
        {},
        "Each bar is the dose shift when only that source acts, as an RMS (root mean square, a typical size) over many deliveries. All seven together give ",
        b(mm3(alone.all_together_rms_mm)),
        ". Small independent errors should add as the root of the sum of their squares, which gives ",
        b(mm3(alone.root_sum_square_mm)),
        ": the two agree, which is one check that the simulator combines its errors correctly.",
      ),
      sourcesHost,
    ),
    el(
      "section",
      { class: "instrument", "aria-labelledby": "sobol-heading" },
      el("h2", { id: "sobol-heading" }, "Which source drives the shift, and which the blur"),
      el(
        "p",
        {},
        "A total-order index is the share of the spread of a result that involves one source, alone or together with others, so the shares can add up to more than one. ",
        "The shift has several drivers. The blur has one: the mounting of the radiation source, with an index of ",
        b(budget.sobol.blur.total_order[toolIndex].toFixed(2)),
        `. Computed from ${count(budget.sobol.evaluation_count)} simulated deliveries; the ranges are 95 % confidence intervals.`,
      ),
      el("div", { class: "bench-split" }, sobolHost("offset"), sobolHost("blur")),
    ),
    el(
      "section",
      { class: "instrument", "aria-labelledby": "histogram-heading" },
      el("h2", { id: "histogram-heading" }, "The end-to-end result of a healthy machine, and where it differs from published values"),
      el(
        "p",
        {},
        `Over ${count(histogram.sample_count)} simulated deliveries the dose centre lands `,
        b(mm(histogram.mean_mm)),
        " from the plan on average, with a 95th percentile of ",
        b(mm(histogram.percentile_95_mm)),
        ". ",
        b(`${histogram.count_above} of ${count(histogram.sample_count)}`),
        ` exceed the ${mm(histogram.tolerance_mm)} tolerance.`,
      ),
      histogramHost,
      el(
        "p",
        {},
        `This is lower than published measurements on real machines: ${PUBLISHED.band.from} to ${PUBLISHED.band.to} mm for a well-calibrated system (${bandSource}), ${PUBLISHED.studies}. `,
        "The likely reason, which was not tested, is that the model leaves out contributors of a real test: film and phantom set-up, CT and planning resolution, dose calculation, mechanical play, and more.",
      ),
    ),
    el(
      "section",
      { class: "instrument films-panel", "aria-labelledby": "kinds-heading" },
      el("h2", { id: "kinds-heading" }, "A shift moves the dose. Jitter blurs it."),
      el(
        "p",
        {},
        `The same ${comparison.magnitude_mm} mm error in finding the target, applied two ways. Applied the same way at every node (systematic), it moves the dose centre by `,
        b(mm(systematic.shift_mm)),
        " and leaves the edge at ",
        b(mm(systematic.blur_mm)),
        `, against ${mm(comparison.cases.plan.blur_mm)} planned. Drawn afresh at every node (random), it moves the centre by only `,
        b(mm(random.shift_mm)),
        " and widens the edge to ",
        b(mm(random.blur_mm)),
        `. The edge width is measured between the ${pct(comparison.blur_levels[0], 0)} and the ${pct(comparison.blur_levels[1], 0)} isodose lines. A test that measures where the dose centre lies sees the first kind and passes the second.`,
      ),
      lightbox,
      el(
        "ul",
        { class: "legend" },
        el("li", {}, el("span", { class: "key key-line slot-1" }), "plan"),
        el("li", {}, el("span", { class: "key key-line slot-2" }), "systematic"),
        el("li", {}, el("span", { class: "key key-line key-dashed slot-3" }), "random"),
      ),
      profileHost,
    ),
    el("p", { class: "fine" }, `Seed ${budget.seed}. `, budget.about),
  );

  return { show: drawFilms };
}
