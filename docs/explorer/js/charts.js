// Two SVG chart forms used by several views: horizontal bars with
// intervals, and lines over a numeric axis. Colours come from CSS classes
// that read the page's tokens, so the charts follow the theme by themselves.

import { linear, svg, withTip } from "./util.js";

// ---- presentation choices (CSS pixels) ----
const BAR_ROW = 30;
const BAR_ROW_STACKED = 46;
const BAR_HEIGHT = 12;
// Below this width a bar's label goes on its own line above the bar.
const STACK_BELOW = 520;
const VALUE_ROOM = 148;

/**
 * Horizontal bars on one scale.
 *
 * rows: [{label, value, low, high, text, tip, kind}]: `low` and `high`
 *       draw an interval; `text` is printed at the end of the bar; `kind`
 *       is "key" for the emphasised bar, "ref" for a reference value.
 * options: {max, ticks: [values], tickText: (value) => string,
 *           axisLabel, labelWidth, refs: [{value, label}]}
 */
export function barChart(width, rows, options) {
  const stacked = width < STACK_BELOW;
  const labelWidth = stacked ? 0 : options.labelWidth || 220;
  const rowHeight = stacked ? BAR_ROW_STACKED : BAR_ROW;
  const top = 8;
  const axisRoom = 34;
  const height = top + rows.length * rowHeight + axisRoom;
  const left = labelWidth + 4;
  const right = width - VALUE_ROOM;
  const x = linear(0, options.max, left, Math.max(right, left + 60));
  const chart = svg("svg", {
    class: "chart",
    width: String(width),
    height: String(height),
    viewBox: `0 0 ${width} ${height}`,
    role: "img",
    "aria-label": options.axisLabel,
  });
  const plotBottom = top + rows.length * rowHeight;
  // A narrow chart with many ticks labels every other one.
  const labelEvery = stacked && options.ticks.length > 5 ? 2 : 1;
  options.ticks.forEach((tick, index) => {
    chart.append(svg("line", { class: "grid", x1: x(tick), x2: x(tick), y1: top, y2: plotBottom }));
    if (index % labelEvery) return;
    chart.append(
      svg(
        "text",
        { class: "tick", x: x(tick), y: plotBottom + 14, "text-anchor": stacked && tick === 0 ? "start" : "middle" },
        options.tickText(tick),
      ),
    );
  });
  chart.append(
    stacked
      ? svg("text", { class: "axis-label", x: left, y: plotBottom + 30 }, options.axisLabel)
      : svg("text", { class: "axis-label", x: x(options.max / 2), y: plotBottom + 30, "text-anchor": "middle" }, options.axisLabel),
  );
  for (const ref of options.refs || []) {
    chart.append(
      svg("line", { class: "threshold", x1: x(ref.value), x2: x(ref.value), y1: top - 4, y2: plotBottom }),
    );
  }
  rows.forEach((row, index) => {
    const rowTop = top + index * rowHeight;
    const barY = stacked ? rowTop + 22 : rowTop + (rowHeight - BAR_HEIGHT) / 2;
    const kind = row.kind || "plain";
    if (stacked) {
      chart.append(svg("text", { class: `bar-label bar-label-${kind}`, x: left, y: rowTop + 14 }, row.label));
    } else {
      chart.append(
        svg("text", { class: `bar-label bar-label-${kind}`, x: labelWidth - 6, y: barY + BAR_HEIGHT - 2, "text-anchor": "end" }, row.label),
      );
    }
    const end = x(Math.max(row.value, 0));
    const bar = svg("rect", {
      class: `bar bar-${kind}`,
      x: left,
      y: barY,
      width: Math.max(end - left, 1),
      height: BAR_HEIGHT,
      rx: 3,
      tabindex: row.tip ? "0" : null,
    });
    chart.append(row.tip ? withTip(bar, () => row.tip) : bar);
    let textStart = end + 8;
    if (row.low !== undefined && row.low !== null) {
      const middle = barY + BAR_HEIGHT / 2;
      chart.append(
        svg("line", { class: "interval", x1: x(row.low), x2: x(row.high), y1: middle, y2: middle }),
        svg("line", { class: "interval", x1: x(row.low), x2: x(row.low), y1: middle - 4, y2: middle + 4 }),
        svg("line", { class: "interval", x1: x(row.high), x2: x(row.high), y1: middle - 4, y2: middle + 4 }),
      );
      textStart = Math.max(textStart, x(row.high) + 8);
    }
    chart.append(svg("text", { class: "bar-value", x: textStart, y: barY + BAR_HEIGHT - 2 }, row.text));
  });
  return chart;
}

const MARKERS = {
  circle: (cx, cy, r) => svg("circle", { cx, cy, r }),
  square: (cx, cy, r) => svg("rect", { x: cx - r, y: cy - r, width: 2 * r, height: 2 * r }),
  triangle: (cx, cy, r) =>
    svg("polygon", { points: `${cx},${cy - r * 1.2} ${cx + r * 1.1},${cy + r * 0.9} ${cx - r * 1.1},${cy + r * 0.9}` }),
};

/**
 * Lines over a numeric x axis.
 *
 * series: [{name, slot: 1|2|3, marker: "circle"|"square"|"triangle"|null,
 *           points: [{x, y, tip}], dashed: bool}]
 * options: {height, x: {domain, ticks: [{value, text}], label},
 *           y: {domain, ticks: [{value, text}], label},
 *           refs: [{y, label}] horizontal reference lines,
 *           spans: [{from, to, label}] shaded ranges of x,
 *           marks: [{x, label}] vertical reference lines,
 *           label: aria label}
 */
export function lineChart(width, series, options) {
  const margin = { left: 50, right: 16, top: 22, bottom: 44 };
  const height = options.height;
  const plotBottom = height - margin.bottom;
  const x = linear(options.x.domain[0], options.x.domain[1], margin.left, width - margin.right);
  const y = linear(options.y.domain[0], options.y.domain[1], plotBottom, margin.top);
  const chart = svg("svg", {
    class: "chart",
    width: String(width),
    height: String(height),
    viewBox: `0 0 ${width} ${height}`,
    role: "img",
    "aria-label": options.label,
  });
  for (const span of options.spans || []) {
    chart.append(
      svg("rect", {
        class: "span",
        x: x(span.from),
        y: margin.top,
        width: x(span.to) - x(span.from),
        height: plotBottom - margin.top,
      }),
      svg("text", { class: "span-label", x: (x(span.from) + x(span.to)) / 2, y: margin.top + 12, "text-anchor": "middle" }, span.label),
    );
  }
  for (const tick of options.y.ticks) {
    chart.append(
      svg("line", { class: "grid", x1: margin.left, x2: width - margin.right, y1: y(tick.value), y2: y(tick.value) }),
      svg("text", { class: "tick", x: margin.left - 8, y: y(tick.value) + 4, "text-anchor": "end" }, tick.text),
    );
  }
  for (const tick of options.x.ticks) {
    chart.append(
      svg("line", { class: "axis", x1: x(tick.value), x2: x(tick.value), y1: plotBottom, y2: plotBottom + 4 }),
      svg("text", { class: "tick", x: x(tick.value), y: plotBottom + 17, "text-anchor": "middle" }, tick.text),
    );
  }
  chart.append(
    svg("line", { class: "axis", x1: margin.left, x2: width - margin.right, y1: plotBottom, y2: plotBottom }),
    svg("text", { class: "axis-label", x: (margin.left + width - margin.right) / 2, y: plotBottom + 36, "text-anchor": "middle" }, options.x.label),
    svg("text", { class: "axis-label", x: 4, y: 11 }, options.y.label),
  );
  for (const ref of options.refs || []) {
    chart.append(
      svg("line", { class: "threshold", x1: margin.left, x2: width - margin.right, y1: y(ref.y), y2: y(ref.y) }),
      svg("text", { class: "threshold-label", x: width - margin.right - 4, y: y(ref.y) - 5, "text-anchor": "end" }, ref.label),
    );
  }
  for (const mark of options.marks || []) {
    chart.append(
      svg("line", { class: "threshold", x1: x(mark.x), x2: x(mark.x), y1: margin.top, y2: plotBottom }),
      svg(
        "text",
        {
          class: "threshold-label",
          x: x(mark.x) + (mark.side === "left" ? -5 : 5),
          y: margin.top + (mark.row || 0) * 14 + 10,
          "text-anchor": mark.side === "left" ? "end" : "start",
        },
        mark.label,
      ),
    );
  }
  for (const line of series) {
    chart.append(
      svg("polyline", {
        class: `series-line slot-${line.slot}${line.dashed ? " is-dashed" : ""}`,
        points: line.points.map((point) => `${x(point.x)},${y(point.y)}`).join(" "),
      }),
    );
    if (!line.marker) continue;
    for (const point of line.points) {
      const marker = MARKERS[line.marker](x(point.x), y(point.y), 4);
      marker.setAttribute("class", `marker slot-${line.slot}`);
      if (point.tip) {
        marker.setAttribute("tabindex", "0");
        withTip(marker, () => point.tip);
      }
      chart.append(marker);
    }
  }
  return chart;
}
