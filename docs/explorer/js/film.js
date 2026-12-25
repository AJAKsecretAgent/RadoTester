// The dose pictures: a film with the planned and the delivered dose
// outline, and a loupe that magnifies the few millimetres around the
// dose centre.

import { fitCanvas, mixRgb, rgbText, token, tokenRgb } from "./util.js";

// ---- presentation choices of the film drawing (CSS pixels and mm) ----
// A faint line every 10 mm, and a scale bar of that length.
const GRID_MM = 10;
// Dose, as a fraction of the largest planned dose, at which the film
// colour reaches its strongest tone.
const STRONGEST_DOSE = 1.05;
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
    const t = Math.min(countValue / levelsPerUnit / STRONGEST_DOSE, 1);
    let stop = 0;
    while (stop < TONE_STOPS.length - 2 && t > TONE_STOPS[stop + 1]) stop += 1;
    const local = (t - TONE_STOPS[stop]) / (TONE_STOPS[stop + 1] - TONE_STOPS[stop]);
    const rgb = mixRgb(tones[stop], tones[stop + 1], Math.min(Math.max(local, 0), 1));
    table.set(rgb, countValue * 3);
  }
  return table;
}

/**
 * The lines along which a film crosses `level` (marching squares), each as
 * a list of points. Coordinates are pixel centres: column, then row.
 * Neighbouring squares compute a shared point with the same arithmetic, so
 * the pieces are joined into whole lines by their end points; a dash
 * pattern then runs along a line and does not start again at every piece.
 */
function isodose(values, size, level) {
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
      for (const [from, to] of pairs) segments.push([from(), to()]);
    }
  }

  const name = (point) => `${point[0]},${point[1]}`;
  const byEnd = new Map();
  segments.forEach((segment, index) => {
    for (const point of segment) {
      if (!byEnd.has(name(point))) byEnd.set(name(point), []);
      byEnd.get(name(point)).push(index);
    }
  });
  const used = new Array(segments.length).fill(false);
  // The far end of an unused piece that starts or ends at `point`, or null.
  const next = (point) => {
    const index = (byEnd.get(name(point)) || []).find((candidate) => !used[candidate]);
    if (index === undefined) return null;
    used[index] = true;
    const [a, b] = segments[index];
    return name(a) === name(point) ? b : a;
  };
  const lines = [];
  segments.forEach((segment, index) => {
    if (used[index]) return;
    used[index] = true;
    const line = [...segment];
    for (let point = next(line[line.length - 1]); point; point = next(point)) line.push(point);
    for (let point = next(line[0]); point; point = next(point)) line.unshift(point);
    lines.push(line);
  });
  return lines;
}

function largestOf(values) {
  let largest = 0;
  for (let i = 0; i < values.length; i += 1) if (values[i] > largest) largest = values[i];
  return largest;
}

const scratch = document.createElement("canvas");

/**
 * Draw one film, filling the canvas.
 *
 * values: Float32Array of byte counts, row 0 at v = -half.
 * options: {encoding,
 *           level: the dose outline to draw, as a fraction of the largest
 *                  dose on the film,
 *           plan: the planned film, whose outline is drawn dashed, or null,
 *           planned: [u, v] centre of the planned dose}
 */
export function drawFilm(canvas, values, options) {
  const fitted = fitCanvas(canvas);
  if (!fitted) return;
  const { ctx, width, height } = fitted;
  const { encoding } = options;
  const size = encoding.shape[0];
  const half = encoding.view_half_width_mm;
  const edge = half + encoding.pixel_mm / 2;
  const side = Math.min(width, height);
  const scale = side / (2 * edge);
  const x = (u) => (u + edge) * scale;
  const y = (v) => (edge - v) * scale;

  // The film itself: one image pixel per film pixel, smoothed when enlarged.
  const table = toneTable(encoding.levels_per_unit);
  scratch.width = size;
  scratch.height = size;
  const scratchCtx = scratch.getContext("2d");
  const image = scratchCtx.createImageData(size, size);
  for (let row = 0; row < size; row += 1) {
    for (let col = 0; col < size; col += 1) {
      const index = Math.min(255, Math.max(0, Math.round(values[row * size + col]))) * 3;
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
  ctx.drawImage(scratch, 0, 0, side, side);

  const ink = tokenRgb("--film-ink");
  const halo = tokenRgb("--film-halo");

  // A faint line every 10 mm.
  ctx.lineWidth = 1;
  ctx.strokeStyle = rgbText(ink, 0.1);
  ctx.beginPath();
  for (let value = -half; value <= half; value += GRID_MM) {
    ctx.moveTo(Math.round(x(value)) + 0.5, 0);
    ctx.lineTo(Math.round(x(value)) + 0.5, side);
    ctx.moveTo(0, Math.round(y(value)) + 0.5);
    ctx.lineTo(side, Math.round(y(value)) + 0.5);
  }
  ctx.stroke();

  // Dose outlines: the delivery solid over a halo, so that it shows on
  // every film tone, and the plan dashed on top of it.
  const cell = (index) => -half + index * encoding.pixel_mm;
  const outline = (film) => {
    const path = new Path2D();
    for (const line of isodose(film, size, options.level * largestOf(film))) {
      line.forEach(([column, row], index) => {
        if (index) path.lineTo(x(cell(column)), y(cell(row)));
        else path.moveTo(x(cell(column)), y(cell(row)));
      });
    }
    return path;
  };
  ctx.lineCap = "round";
  ctx.strokeStyle = rgbText(halo, 0.7);
  ctx.lineWidth = 4.5;
  ctx.stroke(outline(values));
  ctx.strokeStyle = rgbText(ink, 1);
  ctx.lineWidth = 2;
  ctx.stroke(outline(values));
  if (options.plan) {
    ctx.lineCap = "butt";
    ctx.setLineDash([6, 4]);
    ctx.strokeStyle = rgbText(tokenRgb("--film-plan"), 1);
    ctx.lineWidth = 2;
    ctx.stroke(outline(options.plan));
    ctx.setLineDash([]);
  }

  // The planned dose centre.
  const cx = x(options.planned[0]);
  const cy = y(options.planned[1]);
  ctx.strokeStyle = rgbText(halo, 1);
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(cx - 6, cy);
  ctx.lineTo(cx + 6, cy);
  ctx.moveTo(cx, cy - 6);
  ctx.lineTo(cx, cy + 6);
  ctx.stroke();

  // Scale bar.
  const barLeft = 8;
  const barY = side - 9;
  ctx.strokeStyle = rgbText(ink, 0.9);
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(barLeft, barY);
  ctx.lineTo(barLeft + GRID_MM * scale, barY);
  ctx.stroke();
  ctx.fillStyle = rgbText(ink, 0.9);
  ctx.font = `11px ${token("--font")}`;
  ctx.textBaseline = "middle";
  ctx.textAlign = "left";
  ctx.fillText(`${GRID_MM} mm`, barLeft + GRID_MM * scale + 6, barY);
}

/**
 * Draw the loupe of one film: the planned dose centre at the middle, the
 * tolerance circle to scale, and the delivered dose centre.
 *
 * options: {offset: [du, dv] in mm, tolerance: mm, passed: bool}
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
  const rule = tokenRgb("--rule");

  ctx.save();
  ctx.beginPath();
  ctx.arc(cx, cy, radius, 0, 2 * Math.PI);
  ctx.clip();
  ctx.fillStyle = token("--surface");
  ctx.fillRect(0, 0, width, height);

  // A ring every millimetre.
  ctx.lineWidth = 1;
  ctx.strokeStyle = rgbText(rule, 1);
  for (let ring = 1; ring <= LOUPE_HALF_MM; ring += 1) {
    ctx.beginPath();
    ctx.arc(cx, cy, ring * scale - (ring === LOUPE_HALF_MM ? 0.5 : 0), 0, 2 * Math.PI);
    ctx.stroke();
  }

  // The tolerance of the end-to-end test, to scale.
  ctx.strokeStyle = rgbText(ink, 0.9);
  ctx.lineWidth = 1.5;
  ctx.setLineDash([4, 3]);
  ctx.beginPath();
  ctx.arc(cx, cy, options.tolerance * scale, 0, 2 * Math.PI);
  ctx.stroke();
  ctx.setLineDash([]);

  // Planned dose centre.
  ctx.strokeStyle = rgbText(ink, 1);
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(cx - 5, cy);
  ctx.lineTo(cx + 5, cy);
  ctx.moveTo(cx, cy - 5);
  ctx.lineTo(cx, cy + 5);
  ctx.stroke();

  // Delivered dose centre: a ring when the test passes, a filled diamond
  // when it fails, joined to the plan by a line.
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
    ctx.arc(px, py, 4.5, 0, 2 * Math.PI);
    ctx.fill();
    ctx.stroke();
  } else {
    ctx.beginPath();
    ctx.moveTo(px, py - 6);
    ctx.lineTo(px + 6, py);
    ctx.lineTo(px, py + 6);
    ctx.lineTo(px - 6, py);
    ctx.closePath();
    ctx.fill();
  }
  ctx.restore();
}
