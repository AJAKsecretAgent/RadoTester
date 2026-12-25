// Small helpers shared by every view: DOM building, number formatting,
// colour tokens for the canvases, and the one shared tooltip.

const SVG_NS = "http://www.w3.org/2000/svg";
const NBSP = "\u00a0";

function append(node, kids) {
  for (const kid of kids.flat(Infinity)) {
    if (kid === null || kid === undefined || kid === false) continue;
    node.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return node;
}

function setProps(node, props) {
  for (const [key, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.setAttribute("class", value);
    else if (key === "text") node.textContent = value;
    else if (key === "data") Object.assign(node.dataset, value);
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
}

/** Build an HTML element: el("p", {class: "note"}, "text", child, ...). */
export function el(tag, props, ...kids) {
  const node = document.createElement(tag);
  setProps(node, props);
  return append(node, kids);
}

/** Build an SVG element the same way. */
export function svg(tag, props, ...kids) {
  const node = document.createElementNS(SVG_NS, tag);
  setProps(node, props);
  return append(node, kids);
}

/** A <b> for a number inside a sentence. */
export function b(text) {
  return el("b", { class: "num" }, text);
}

// ---------------------------------------------------------------- numbers

/** A number without trailing zeros, at most `digits` decimals. */
export function trim(value, digits = 2) {
  return String(Number(value.toFixed(digits)));
}

export function fixed(value, digits = 2) {
  return value.toFixed(digits);
}

export function mm(value, digits = 2) {
  return `${value.toFixed(digits)}${NBSP}mm`;
}

/**
 * Millimetres to three decimals from a value that the data files hold to
 * four: a trailing 5 is rounded up, as the project's figures print it.
 */
export function mm3(value) {
  return `${(Math.round(value * 1000 + 1e-6) / 1000).toFixed(3)}${NBSP}mm`;
}

/** A fraction of one as a percentage: 0.8331 -> "83.3 %". */
export function pct(value, digits = 1) {
  return `${(value * 100).toFixed(digits)}${NBSP}%`;
}

/** A counted share with its interval: "83.3 % [82.5 to 84.1]". */
export function pctInterval(proportion, digits = 1) {
  const low = (proportion.low * 100).toFixed(digits);
  const high = (proportion.high * 100).toFixed(digits);
  return `${pct(proportion.value, digits)} [${low} to ${high}]`;
}

export function count(value) {
  return value.toLocaleString("en-US");
}

// ---------------------------------------------------------------- shares from counts

// The data files hold shares and interval bounds to four decimals. A
// percentage printed from such a value can be 0.1 point away from the same
// percentage computed from its counts, so the page computes every share and
// every interval bound from the counts, with the formula of the package.

// The level of the intervals in the data files, and the two-sided point of
// the normal distribution for it, as scipy's norm.ppf(0.975) gives it.
const INTERVAL_LEVEL = 0.95;
const Z_95 = 1.959963984540054;

/**
 * The Wilson score interval of `successes` among `total` trials at the
 * 95 % level, as [low, high]. Same formula as wilson_interval in
 * src/radotester/diagnose/evaluate.py.
 */
export function wilson(successes, total) {
  const share = successes / total;
  const spread = 1 + Z_95 ** 2 / total;
  const centre = (share + Z_95 ** 2 / (2 * total)) / spread;
  const halfWidth = (Z_95 * Math.sqrt((share * (1 - share)) / total + (Z_95 / (2 * total)) ** 2)) / spread;
  return [
    successes === 0 ? 0 : Math.max(0, centre - halfWidth),
    successes === total ? 1 : Math.min(1, centre + halfWidth),
  ];
}

function isProportion(node) {
  return (
    Number.isInteger(node.successes) && Number.isInteger(node.total) && "value" in node && "low" in node && "high" in node
  );
}

function exactProportions(node) {
  if (Array.isArray(node)) {
    node.forEach(exactProportions);
  } else if (node !== null && typeof node === "object") {
    if (!isProportion(node)) {
      Object.values(node).forEach(exactProportions);
    } else if (node.total > 0) {
      node.value = node.successes / node.total;
      [node.low, node.high] = wilson(node.successes, node.total);
    }
  }
}

/**
 * Replace every share and interval bound of the loaded data that has its
 * counts beside it by the value computed from those counts: the counted
 * proportions of classifier.json and meta.json, and the detection shares
 * and false-alarm bounds of coverage.json. The counts are not changed.
 */
export function exactShares(data) {
  const { meta, classifier, coverage } = data;
  if (classifier.confidence_level === INTERVAL_LEVEL) {
    exactProportions(classifier);
    exactProportions(meta.classifier_model);
  }
  if (coverage.confidence_level === INTERVAL_LEVEL) {
    const trials = coverage.trial_counts;
    for (const fault of coverage.faults) {
      fault.failed.forEach((row, step) => {
        row.forEach((failed, column) => {
          fault.probability[step][column] = failed / trials[column];
          [fault.low[step][column], fault.high[step][column]] = wilson(failed, trials[column]);
        });
      });
      fault.highest_probability = trials.map((_, column) => Math.max(...fault.probability.map((row) => row[column])));
    }
    coverage.false_alarm.count.forEach((alarms, column) => {
      coverage.false_alarm.rate[column] = alarms / trials[column];
      coverage.false_alarm.upper_bound[column] = wilson(alarms, trials[column])[1];
    });
  }
}

/** "k of n" for a counted share. */
export function ofTotal(proportion) {
  return `${count(proportion.successes)} of ${count(proportion.total)}`;
}

/** The size of a fault with its unit: "1.2 mrad", "24 K", "fraction 0.5". */
export function magnitudeText(value, unit) {
  if (unit === "fraction") return `fraction${NBSP}${trim(value)}`;
  return `${trim(value)}${NBSP}${unit}`;
}

export function signed(value, digits = 2) {
  const text = Math.abs(value).toFixed(digits);
  return `${value < 0 ? "\u2212" : "+"}${text}`;
}

// ---------------------------------------------------------------- scales

export function linear(d0, d1, r0, r1) {
  const span = d1 - d0 || 1;
  return (value) => r0 + ((value - d0) / span) * (r1 - r0);
}

export function clamp(value, low, high) {
  return Math.min(high, Math.max(low, value));
}

export function easeInOut(t) {
  return t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2;
}

// ---------------------------------------------------------------- tokens

/** The value of a CSS custom property of the page, e.g. token("--ink"). */
export function token(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/** A colour token as [r, g, b]; the tokens are written as #rrggbb. */
export function tokenRgb(name) {
  const hex = token(name).replace("#", "");
  const full = hex.length === 3 ? [...hex].map((c) => c + c).join("") : hex;
  const value = parseInt(full, 16);
  return [(value >> 16) & 255, (value >> 8) & 255, value & 255];
}

export function mixRgb(a, b, t) {
  return [0, 1, 2].map((i) => Math.round(a[i] + (b[i] - a[i]) * t));
}

export function rgbText(rgb, alpha = 1) {
  return `rgba(${rgb[0]}, ${rgb[1]}, ${rgb[2]}, ${alpha})`;
}

const themeListeners = new Set();

/** Call `listener` whenever the theme changes, so canvases can redraw. */
export function onThemeChange(listener) {
  themeListeners.add(listener);
}

function announceTheme() {
  for (const listener of themeListeners) listener();
}

export function watchTheme() {
  new MutationObserver(announceTheme).observe(document.documentElement, {
    attributes: true,
    attributeFilter: ["data-theme"],
  });
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", announceTheme);
}

export function reducedMotion() {
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

// ---------------------------------------------------------------- canvas

// Upper limit of the device pixel ratio the canvases draw at: sharp on
// high-density screens without tripling the work on very dense ones.
const MAX_PIXEL_RATIO = 2;

/**
 * Size a canvas to its CSS box and return a context in CSS pixels, or
 * null while the canvas is hidden.
 */
export function fitCanvas(canvas) {
  const width = canvas.clientWidth;
  const height = canvas.clientHeight;
  if (!width || !height) return null;
  const ratio = Math.min(window.devicePixelRatio || 1, MAX_PIXEL_RATIO);
  const pixelWidth = Math.round(width * ratio);
  const pixelHeight = Math.round(height * ratio);
  if (canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
    canvas.width = pixelWidth;
    canvas.height = pixelHeight;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return { ctx, width, height };
}

/** Redraw when the element changes size or becomes visible. */
export function onResize(element, listener) {
  new ResizeObserver(() => listener()).observe(element);
}

/**
 * Keep an SVG chart at the real pixel width of its host, so that text
 * keeps its size on a narrow screen. `render(width)` returns the chart.
 * Returns a function that draws the chart again with new data.
 */
export function responsive(host, render) {
  let lastWidth = 0;
  const draw = (force) => {
    const width = Math.floor(host.clientWidth);
    if (!width || (!force && width === lastWidth)) return;
    lastWidth = width;
    host.replaceChildren(render(width));
  };
  onResize(host, () => draw(false));
  draw(false);
  return () => draw(true);
}

// ---------------------------------------------------------------- tooltip

let tipNode = null;

function tip() {
  if (!tipNode) {
    tipNode = el("div", { class: "tip", role: "status" });
    tipNode.hidden = true;
    document.body.append(tipNode);
  }
  return tipNode;
}

// Distance in px between the pointer and the tooltip.
const TIP_OFFSET = 14;

function placeTip(x, y) {
  const node = tip();
  const box = node.getBoundingClientRect();
  const maxX = document.documentElement.clientWidth - box.width - 8;
  const left = clamp(x + TIP_OFFSET, 8, Math.max(8, maxX));
  const above = y - box.height - TIP_OFFSET;
  const top = above > 8 ? above : y + TIP_OFFSET;
  node.style.left = `${left + window.scrollX}px`;
  node.style.top = `${top + window.scrollY}px`;
}

export function showTip(text, x, y) {
  const node = tip();
  node.textContent = text;
  node.hidden = false;
  placeTip(x, y);
}

export function hideTip() {
  if (tipNode) tipNode.hidden = true;
}

/**
 * Show `text()` beside a mark on hover and on keyboard focus. Every value
 * given this way is also printed on the page, so the tooltip is an extra.
 */
export function withTip(node, text) {
  node.addEventListener("pointerenter", (event) => showTip(text(), event.clientX, event.clientY));
  node.addEventListener("pointermove", (event) => placeTip(event.clientX, event.clientY));
  node.addEventListener("pointerleave", hideTip);
  node.addEventListener("focus", () => {
    const box = node.getBoundingClientRect();
    showTip(text(), box.left + box.width / 2, box.top);
  });
  node.addEventListener("blur", hideTip);
  return node;
}

// ---------------------------------------------------------------- wording

const FREQUENCY_WORDS = new Map([
  [1, "daily"],
  [30, "monthly"],
  [91, "quarterly"],
  [365, "annual"],
]);

/** "daily", "monthly", "quarterly" or "annual" for a test of meta.json. */
export function frequency(test) {
  return FREQUENCY_WORDS.get(test.interval_days) || test.interval;
}

/** The technical name of a test: the words before the colon of its explanation. */
export function technicalName(test) {
  return test.explanation.split(":")[0];
}

/** What a test does: the words after the colon of its explanation. */
export function testDescription(test) {
  return test.explanation.slice(test.explanation.indexOf(":") + 1).trim();
}

/** The four groups of the fault picker and of the coverage matrix. */
export const FAULT_GROUPS = [
  {
    name: "Arm",
    hint: "the six-joint robot arm",
    keys: [
      "encoder_offset_joint_1",
      "encoder_offset_joint_2",
      "encoder_offset_joint_3",
      "encoder_offset_joint_4",
      "encoder_offset_joint_5",
      "encoder_offset_joint_6",
      "thermal_expansion",
      "link_length",
    ],
  },
  {
    name: "Tool",
    hint: "the radiation source on the arm",
    keys: ["tool_offset", "tool_tilt"],
  },
  {
    name: "Calibration",
    hint: "the stored corrections of the arm",
    keys: ["stale_calibration"],
  },
  {
    name: "Imaging",
    hint: "the two X-ray cameras and the target finding",
    keys: [
      "imager_shift_one",
      "imager_shift_both",
      "imager_tilt_one",
      "imager_tilt_both",
      "registration_noise",
      "registration_bias",
    ],
  },
];
