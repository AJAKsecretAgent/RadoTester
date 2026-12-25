// The film instruments: a dose film on a light box, with a millimetre
// graticule and isodose lines, and a loupe that magnifies the few
// millimetres around the dose centre.

import { fitCanvas, mixRgb, rgbText, token, tokenRgb } from "./util.js";

// ---- presentation choices of the film drawing (CSS pixels and mm) ----
// Room for the tick labels to the left of and below the film.
const MARGIN_LEFT = 30;
const MARGIN_BOTTOM = 22;
const MARGIN_TOP = 6;
const MARGIN_RIGHT = 6;
// Graticule: a tick every 5 mm, a line and a label every 10 mm.
const TICK_MM = 5;
const LABEL_MM = 10;
// Dose, as a fraction of the largest planned dose, at which the film
// colour reaches its darkest tone.
const DARKEST_DOSE = 1.05;
// Where the four film tones sit along that range.
const TONE_STOPS = [0, 0.35, 0.7, 1];
// Half-width of the loupe's window in mm: wide enough for the largest
// dose shift among the scenarios (3.0 mm on one film).
export const LOUPE_HALF_MM = 4;

/** Decode a film of the data files: base64 of one byte per pixel. */
export function decodeFilm(base64) {
  const text = atob(base64);
  const values = new Float32Array(text.length);
  for (let i = 0; i < text.length; i += 1) values[i] = text.charCodeAt(i);
  return values;
}

/** A table from a byte count to a film colour, from the colour tokens. */
function toneTable(levelsPerUnit) {
  const tones = ["--film-0", "--film-1", "--film-2", "--film-3"].map(tokenRgb);
  const table = new Uint8ClampedArray(256 * 3);
  for (let countValue = 0; countValue < 256; countValue += 1) {
    const t = Math.min(countValue / levelsPerUnit / DARKEST_DOSE, 1);
    let stop = 0;
    while (stop < TONE_STOPS.length - 2 && t > TONE_STOPS[stop + 1]) stop += 1;
    const local = (t - TONE_STOPS[stop]) / (TONE_STOPS[stop + 1] - TONE_STOPS[stop]);
    const rgb = mixRgb(tones[stop], tones[stop + 1], Math.min(Math.max(local, 0), 1));
    table.set(rgb, countValue * 3);
  }
  return table;
}

/**
 * The line segments along which a film crosses `level` (marching squares).
 * Coordinates are pixel centres: column, then row.
 */
export function isodose(values, size, level) {
  const segments = [];
  const at = (row, col) => values[row * size + col];
  const cross = (a, b) => (level - a) / (b - a);
  for (let row = 0; row < size - 1; row += 1) {
    for (let col = 0; col < size - 1; col += 1) {
      const v0 = at(row, col);
      const v1 = at(row, col + 1);
      const v2 = at(row + 1, col + 1);
      const v3 = at(row + 1, col);
      const code =
        (v0 >= level ? 1 : 0) | (v1 >= level ? 2 : 0) | (v2 >= level ? 4 : 0) | (v3 >= level ? 8 : 0);
      if (code === 0 || code === 15) continue;
      const bottom = () => [col + cross(v0, v1), row];
      const right = () => [col + 1, row + cross(v1, v2)];
      const top = () => [col + cross(v3, v2), row + 1];
      const left = () => [col, row + cross(v0, v3)];
      const pairs = {
        1: [[left, bottom]],
        2: [[bottom, right]],
        3: [[left, right]],
        4: [[right, top]],
        5: [[left, top], [bottom, right]],
        6: [[bottom, top]],
        7: [[left, top]],
        8: [[left, top]],
        9: [[bottom, top]],
        10: [[left, bottom], [right, top]],
        11: [[right, top]],
        12: [[left, right]],
        13: [[bottom, right]],
        14: [[left, bottom]],
      }[code];
      for (const [from, to] of pairs) segments.push([...from(), ...to()]);
    }
  }
  return segments;
}

const scratch = document.createElement("canvas");

/**
 * Draw one film.
 *
 * values: Float32Array of byte counts, row 0 at v = -half.
 * options: {encoding, axes: [uLabel, vLabel], planned: [u, v] centroid,
 *           delivered: [u, v] centroid or null,
 *           levels: the two isodose levels to draw, as fractions of the
 *           largest dose on the film (the levels of the blur measurement)}
 */
export function drawFilm(canvas, values, options) {
  const fitted = fitCanvas(canvas);
  if (!fitted) return;
  const { ctx, width, height } = fitted;
  const { encoding } = options;
  const size = encoding.shape[0];
  const half = encoding.view_half_width_mm;
  const edge = half + encoding.pixel_mm / 2;
  const side = Math.min(width - MARGIN_LEFT - MARGIN_RIGHT, height - MARGIN_TOP - MARGIN_BOTTOM);
  const left = MARGIN_LEFT;
  const top = MARGIN_TOP;
  const scale = side / (2 * edge);
  const x = (u) => left + (u + edge) * scale;
  const y = (v) => top + (edge - v) * scale;

  // The film itself: one image pixel per film pixel, smoothed when enlarged.
  const table = toneTable(encoding.levels_per_unit);
  scratch.width = size;
  scratch.height = size;
  const scratchCtx = scratch.getContext("2d");
  const image = scratchCtx.createImageData(size, size);
  let largest = 0;
  for (let row = 0; row < size; row += 1) {
    for (let col = 0; col < size; col += 1) {
      const value = values[row * size + col];
      if (value > largest) largest = value;
      const index = Math.min(255, Math.max(0, Math.round(value))) * 3;
      const target = ((size - 1 - row) * size + col) * 4;
      image.data[target] = table[index];
      image.data[target + 1] = table[index + 1];
      image.data[target + 2] = table[index + 2];
      image.data[target + 3] = 255;
    }
  }
  scratchCtx.putImageData(image, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(scratch, left, top, side, side);

  const ink = tokenRgb("--film-ink");
  const mark = tokenRgb("--film-mark");

  // Graticule lines over the film.
  ctx.lineWidth = 1;
  for (let value = -half; value <= half; value += LABEL_MM) {
    ctx.strokeStyle = rgbText(ink, value === 0 ? 0.28 : 0.12);
    ctx.beginPath();
    ctx.moveTo(Math.round(x(value)) + 0.5, top);
    ctx.lineTo(Math.round(x(value)) + 0.5, top + side);
    ctx.moveTo(left, Math.round(y(value)) + 0.5);
    ctx.lineTo(left + side, Math.round(y(value)) + 0.5);
    ctx.stroke();
  }

  // The ball target, dotted.
  ctx.strokeStyle = rgbText(mark, 0.55);
  ctx.setLineDash([1.5, 3]);
  ctx.beginPath();
  ctx.arc(x(0), y(0), encoding.target_radius_mm * scale, 0, 2 * Math.PI);
  ctx.stroke();
  ctx.setLineDash([]);

  // Isodose lines: the upper level pale, the lower level dark.
  const cell = (index) => -half + index * encoding.pixel_mm;
  options.levels.forEach((level, order) => {
    ctx.strokeStyle = rgbText(order === 0 ? mark : ink, order === 0 ? 0.9 : 0.75);
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    for (const [c0, r0, c1, r1] of isodose(values, size, level * largest)) {
      ctx.moveTo(x(cell(c0)), y(cell(r0)));
      ctx.lineTo(x(cell(c1)), y(cell(r1)));
    }
    ctx.stroke();
  });

  // Edge of the film sheet.
  ctx.strokeStyle = rgbText(ink, 0.5);
  ctx.lineWidth = 1;
  ctx.strokeRect(left + 0.5, top + 0.5, side - 1, side - 1);

  // Ticks and labels in the margin.
  ctx.fillStyle = rgbText(ink, 0.8);
  ctx.strokeStyle = rgbText(ink, 0.6);
  ctx.font = `10px ${token("--font-mono")}`;
  ctx.textBaseline = "middle";
  for (let value = -half; value <= half; value += TICK_MM) {
    const major = value % LABEL_MM === 0;
    const length = major ? 6 : 3;
    ctx.beginPath();
    ctx.moveTo(left - length, Math.round(y(value)) + 0.5);
    ctx.lineTo(left, Math.round(y(value)) + 0.5);
    ctx.moveTo(Math.round(x(value)) + 0.5, top + side);
    ctx.lineTo(Math.round(x(value)) + 0.5, top + side + length);
    ctx.stroke();
    if (major && value % (2 * LABEL_MM) === 0) {
      ctx.textAlign = "right";
      ctx.fillText(String(value), left - 8, y(value));
      ctx.textAlign = "center";
      ctx.fillText(String(value), x(value), top + side + 14);
    }
  }
  ctx.textAlign = "left";
  ctx.fillText(`${options.axes[1]} mm`, 0, top + 6);
  ctx.fillText(`${options.axes[0]} mm`, 0, top + side + 14);

  // Dose centres: the plan as a cross, the delivery as a ring.
  drawCross(ctx, x(options.planned[0]), y(options.planned[1]), 6, rgbText(mark, 0.95));
  if (options.delivered) {
    ctx.strokeStyle = rgbText(mark, 1);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(x(options.delivered[0]), y(options.delivered[1]), 4, 0, 2 * Math.PI);
    ctx.stroke();
  }
}

function drawCross(ctx, cx, cy, arm, style) {
  ctx.strokeStyle = style;
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(cx - arm, cy);
  ctx.lineTo(cx + arm, cy);
  ctx.moveTo(cx, cy - arm);
  ctx.lineTo(cx, cy + arm);
  ctx.stroke();
}

/**
 * Draw the loupe of one film: the planned dose centre at the middle, the
 * tolerance circle to scale, and the delivered dose centre.
 *
 * options: {offset: [du, dv] in mm or null, tolerance: mm, passed: bool,
 *           axes: [uLabel, vLabel]}
 */
export function drawLoupe(canvas, options) {
  const fitted = fitCanvas(canvas);
  if (!fitted) return;
  const { ctx, width, height } = fitted;
  const cx = width / 2;
  const cy = height / 2;
  const radius = Math.min(width, height) / 2 - 1;
  const scale = radius / LOUPE_HALF_MM;
  const ink = tokenRgb("--ink");
  const muted = tokenRgb("--muted");
  const rule = tokenRgb("--rule");

  ctx.save();
  ctx.beginPath();
  ctx.arc(cx, cy, radius, 0, 2 * Math.PI);
  ctx.clip();
  ctx.fillStyle = token("--surface");
  ctx.fillRect(0, 0, width, height);

  // A ring every millimetre, and the two axes.
  ctx.lineWidth = 1;
  ctx.strokeStyle = rgbText(rule, 1);
  for (let ring = 1; ring <= LOUPE_HALF_MM; ring += 1) {
    ctx.beginPath();
    ctx.arc(cx, cy, ring * scale, 0, 2 * Math.PI);
    ctx.stroke();
  }
  ctx.beginPath();
  ctx.moveTo(cx - radius, Math.round(cy) + 0.5);
  ctx.lineTo(cx + radius, Math.round(cy) + 0.5);
  ctx.moveTo(Math.round(cx) + 0.5, cy - radius);
  ctx.lineTo(Math.round(cx) + 0.5, cy + radius);
  ctx.stroke();

  // The tolerance of the end-to-end test, to scale.
  ctx.strokeStyle = rgbText(ink, 0.9);
  ctx.lineWidth = 1.5;
  ctx.setLineDash([5, 3]);
  ctx.beginPath();
  ctx.arc(cx, cy, options.tolerance * scale, 0, 2 * Math.PI);
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.font = `10px ${token("--font-mono")}`;
  ctx.fillStyle = rgbText(muted, 1);
  ctx.textBaseline = "middle";
  ctx.textAlign = "right";
  for (let ring = 2; ring <= LOUPE_HALF_MM - 1; ring += 1) {
    ctx.fillText(`${ring}`, cx - ring * scale - 3, cy + 8);
  }
  ctx.textAlign = "right";
  ctx.fillText(`${options.axes[0]} mm`, cx + radius - 6, cy - 9);
  ctx.textAlign = "left";
  ctx.fillText(options.axes[1], cx + 5, cy - radius + 10);

  // Planned dose centre.
  drawCross(ctx, cx, cy, 5, rgbText(ink, 1));

  // Delivered dose centre: a ring when the test passes, a filled diamond
  // when it fails, joined to the plan by a line.
  if (options.offset) {
    const px = cx + options.offset[0] * scale;
    const py = cy - options.offset[1] * scale;
    const colour = token(options.passed ? "--pass" : "--fail");
    ctx.strokeStyle = colour;
    ctx.fillStyle = colour;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.lineTo(px, py);
    ctx.stroke();
    if (options.passed) {
      ctx.fillStyle = token("--surface");
      ctx.beginPath();
      ctx.arc(px, py, 5, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();
    } else {
      ctx.beginPath();
      ctx.moveTo(px, py - 7);
      ctx.lineTo(px + 7, py);
      ctx.lineTo(px, py + 7);
      ctx.lineTo(px - 7, py);
      ctx.closePath();
      ctx.fill();
    }
  }
  ctx.restore();
}
