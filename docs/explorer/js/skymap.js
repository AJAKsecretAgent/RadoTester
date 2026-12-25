// The node map: the 140 beam directions seen from straight above the
// target, each drawn by how far its beam misses.

import { fitCanvas, mixRgb, rgbText, token, tokenRgb } from "./util.js";

// ---- presentation choices of the map (CSS pixels and mm) ----
// Length of a needle per millimetre of miss, and the miss at which the
// needle and the colour stop growing.
const NEEDLE_PX_PER_MM = 11;
const MISS_CAP_MM = 3;
// Radius of a node's dot without a miss, and how much it grows per mm.
const DOT_PX = 1.8;
const DOT_PX_PER_MM = 0.9;
// Rings of equal angle from straight overhead, in degrees.
const RINGS_DEG = [30, 60, 90];
const MARGIN = 20;
// A pointer within this distance of a node selects it.
const PICK_PX = 14;

/**
 * Where each node sits on the map, in units of the map radius: the angle
 * from straight overhead is the distance from the centre (an azimuthal
 * equidistant projection), +x of the room to the right, +y (head end) up.
 */
export function nodeDisc(sourcesMm) {
  return sourcesMm.map(([sx, sy, sz]) => {
    const length = Math.hypot(sx, sy, sz);
    const fromOverhead = Math.acos(sz / length) / (Math.PI / 2);
    const azimuth = Math.atan2(sy, sx);
    return [fromOverhead * Math.cos(azimuth), fromOverhead * Math.sin(azimuth)];
  });
}

function geometry(width, height) {
  const radius = Math.min(width, height) / 2 - MARGIN;
  return { cx: width / 2, cy: height / 2, radius };
}

/**
 * Draw one map.
 *
 * miss: Float32Array of 280 values in mm (x then y per node, in the
 *       beam's own frame, across the beam).
 * options: {disc, ringed: [node indices drawn with a ring], picked: node|null}
 */
export function drawSky(canvas, miss, options) {
  const fitted = fitCanvas(canvas);
  if (!fitted) return;
  const { ctx, width, height } = fitted;
  const { cx, cy, radius } = geometry(width, height);
  const rule = tokenRgb("--rule");
  const muted = tokenRgb("--muted");
  const ink = tokenRgb("--ink");
  const low = tokenRgb("--seq-0");
  const high = tokenRgb("--seq-1");

  // Rings and the two room axes.
  ctx.lineWidth = 1;
  ctx.strokeStyle = rgbText(rule, 1);
  ctx.font = `10px ${token("--font-mono")}`;
  ctx.fillStyle = rgbText(muted, 1);
  ctx.textBaseline = "middle";
  for (const ring of RINGS_DEG) {
    ctx.beginPath();
    ctx.arc(cx, cy, (ring / 90) * radius, 0, 2 * Math.PI);
    ctx.stroke();
  }
  ctx.beginPath();
  ctx.moveTo(cx - radius, Math.round(cy) + 0.5);
  ctx.lineTo(cx + radius, Math.round(cy) + 0.5);
  ctx.moveTo(Math.round(cx) + 0.5, cy - radius);
  ctx.lineTo(Math.round(cx) + 0.5, cy + radius);
  ctx.stroke();
  ctx.textAlign = "center";
  ctx.fillText("head end (+y)", cx, cy - radius - 10);
  ctx.textAlign = "right";
  ctx.fillText("+x", cx + radius + 16, cy - 8);

  // Nodes: a needle for the miss and a dot at the node.
  const nodeCount = options.disc.length;
  for (let node = 0; node < nodeCount; node += 1) {
    const px = cx + options.disc[node][0] * radius;
    const py = cy - options.disc[node][1] * radius;
    const mx = miss[2 * node];
    const my = miss[2 * node + 1];
    const size = Math.hypot(mx, my);
    const shown = Math.min(size, MISS_CAP_MM);
    const colour = rgbText(mixRgb(low, high, shown / MISS_CAP_MM), 1);
    if (size > 0) {
      const length = shown * NEEDLE_PX_PER_MM;
      ctx.strokeStyle = colour;
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(px, py);
      ctx.lineTo(px + (mx / size) * length, py - (my / size) * length);
      ctx.stroke();
    }
    ctx.fillStyle = colour;
    ctx.beginPath();
    ctx.arc(px, py, DOT_PX + shown * DOT_PX_PER_MM, 0, 2 * Math.PI);
    ctx.fill();
  }

  // The nodes that a routine test uses, and the node under the pointer.
  ctx.lineWidth = 1.2;
  for (const node of options.ringed || []) {
    ctx.strokeStyle = rgbText(ink, 0.9);
    ctx.beginPath();
    ctx.arc(cx + options.disc[node][0] * radius, cy - options.disc[node][1] * radius, 8, 0, 2 * Math.PI);
    ctx.stroke();
  }
  if (options.picked !== null && options.picked !== undefined) {
    const node = options.picked;
    ctx.strokeStyle = token("--accent");
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(cx + options.disc[node][0] * radius, cy - options.disc[node][1] * radius, 11, 0, 2 * Math.PI);
    ctx.stroke();
  }

  // Ring labels, on a patch of the background so that they stay readable
  // over the nodes.
  ctx.font = `10px ${token("--font-mono")}`;
  ctx.textAlign = "center";
  for (const ring of RINGS_DEG) {
    const reach = (ring / 90) * radius * Math.SQRT1_2;
    const text = `${ring}\u00b0`;
    const half = ctx.measureText(text).width / 2 + 2;
    ctx.fillStyle = token("--surface");
    ctx.fillRect(cx + reach - half, cy + reach - 7, 2 * half, 13);
    ctx.fillStyle = rgbText(muted, 1);
    ctx.fillText(text, cx + reach, cy + reach);
  }

  // Scale: a needle of one millimetre.
  const keyX = 8;
  const keyY = height - 10;
  ctx.strokeStyle = rgbText(ink, 0.9);
  ctx.lineWidth = 1.4;
  ctx.beginPath();
  ctx.moveTo(keyX, keyY);
  ctx.lineTo(keyX + NEEDLE_PX_PER_MM, keyY);
  ctx.stroke();
  ctx.fillStyle = rgbText(muted, 1);
  ctx.textAlign = "left";
  ctx.fillText("1 mm of miss", keyX + NEEDLE_PX_PER_MM + 6, keyY);
}

/** The node nearest to a point of the canvas, or null when none is near. */
export function pickNode(canvas, disc, clientX, clientY) {
  const box = canvas.getBoundingClientRect();
  const { cx, cy, radius } = geometry(box.width, box.height);
  const x = clientX - box.left;
  const y = clientY - box.top;
  let best = null;
  let bestDistance = PICK_PX;
  disc.forEach(([dx, dy], node) => {
    const distance = Math.hypot(cx + dx * radius - x, cy - dy * radius - y);
    if (distance < bestDistance) {
      best = node;
      bestDistance = distance;
    }
  });
  return best;
}

export const SKY_MISS_CAP_MM = MISS_CAP_MM;
