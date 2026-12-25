// The stage of the first view: a schematic of the machine whose arm carries
// the radiation source through the 140 planned beam positions, drawing at
// each one the planned beam (dashed) and the beam as the node survey of the
// selected machine delivered it (solid, its miss enlarged). The broken part
// is ringed. A row of the five routine tests lights up as the sweep reaches
// the positions each test uses.
//
// What is real: the 140 source positions of meta.json and, per position,
// the surveyed miss of the beam of scenarios.json. What is schematic: the
// room, the arm's links and pose (a planar two-link reach, below), the
// cameras, and the order in which the positions are visited.

import { clamp, el, frequency, mark, reducedMotion, token } from "./util.js";

// ---- presentation choices ----
// Every miss is drawn this many times larger, on every machine.
export const MISS_SCALE = 50;
// One sweep through all positions, then a pause on the finished picture.
const SWEEP_MS = 9000;
const HOLD_MS = 1600;
// Ease of the misses from one machine to the next.
const EASE_MS = 200;
// View of the room: turned about the vertical and tilted down, in degrees.
const VIEW_TURN_DEG = 28;
const VIEW_TILT_DEG = 16;
// Room parts in mm of the view plane (u to the right, v up, target at 0).
const FLOOR_V = -1050;
// The base stands to the left of every wrist position, so that the elbow,
// kept above the line from shoulder to wrist, never has to flip.
const BASE_U = -1450;
const SHOULDER_V = -200;
const UPPER_ARM_MM = 1500;
const FOREARM_MM = 1300;
// The source head: its length behind the source point, and the wrist
// behind it.
const HEAD_MM = 280;
const WRIST_MM = 150;
// The two X-ray sources in the ceiling and their imagers in the floor.
const XRAY_SOURCES = [
  [-850, 1150],
  [850, 1150],
];
const IMAGER_HALF_MM = 210;
// The scene drawn into the canvas, in mm of the view plane.
const SCENE = { left: -2450, right: 1180, bottom: -1130, top: 1440 };
// The magnified target: half its width in mm of miss.
const INSET_HALF_MM = 5;
// Bands of the visiting order (see `visitOrder`).
const BANDS = 7;

/** Stage colours: dark in both themes, read from the style sheet. */
function readColours() {
  return {
    bg: token("--stage-bg"),
    structure: token("--stage-structure"),
    ghost: token("--stage-ghost"),
    ink: token("--stage-ink"),
    muted: token("--stage-muted"),
    accent: token("--stage-accent"),
    warm: token("--stage-warm"),
    pass: token("--stage-pass"),
    fail: token("--stage-fail"),
    font: token("--font"),
    mono: token("--mono"),
  };
}

/**
 * The order in which the sweep visits the positions: bands from the top
 * down, each band by its direction around the vertical, alternately one way
 * and the other, so that the arm moves smoothly. The data give the positions,
 * not the order of a treatment, so this order is a choice of the drawing.
 */
function visitOrder(sources) {
  const nodes = sources.map(([x, y, z], index) => ({ index, z, azimuth: Math.atan2(y, x) }));
  nodes.sort((a, b) => b.z - a.z);
  const perBand = Math.ceil(nodes.length / BANDS);
  const order = [];
  for (let band = 0; band < BANDS; band += 1) {
    const part = nodes.slice(band * perBand, (band + 1) * perBand).sort((a, b) => a.azimuth - b.azimuth);
    if (band % 2) part.reverse();
    order.push(...part.map((node) => node.index));
  }
  return order;
}

/** A unit frame across each beam: x and y of the beam's own frame (chosen). */
function beamFrames(sources) {
  return sources.map(([x, y, z]) => {
    const length = Math.hypot(x, y, z);
    const w = [-x / length, -y / length, -z / length];
    // x across the beam and level, y across the beam and the other way.
    let ax = [-w[1], w[0], 0];
    let size = Math.hypot(ax[0], ax[1]);
    if (size < 1e-6) {
      ax = [1, 0, 0];
      size = 1;
    }
    ax = ax.map((value) => value / size);
    const ay = [w[1] * ax[2] - w[2] * ax[1], w[2] * ax[0] - w[0] * ax[2], w[0] * ax[1] - w[1] * ax[0]];
    return { ax, ay };
  });
}

export function createStage(host, meta, options) {
  const sources = meta.nodes.source_mm;
  const count = sources.length;
  const order = visitOrder(sources);
  const frames = beamFrames(sources);
  const turn = (VIEW_TURN_DEG * Math.PI) / 180;
  const tilt = (VIEW_TILT_DEG * Math.PI) / 180;
  const ballNodes = new Set(meta.nodes.ball_target_nodes);
  const laserNode = meta.nodes.laser_coincidence_node;
  const tests = meta.tests;

  /** A room point (mm) to the view plane: [u, v, depth toward the viewer]. */
  function view([x, y, z]) {
    const u = y * Math.cos(turn) - x * Math.sin(turn);
    const w = y * Math.sin(turn) + x * Math.cos(turn);
    return [u, z * Math.cos(tilt) - w * Math.sin(tilt), w * Math.cos(tilt) + z * Math.sin(tilt)];
  }
  const viewed = sources.map(view);

  // ------------------------------------------------------------ DOM

  const canvas = el("canvas", { class: "stage-canvas", role: "img" });
  const hudItems = tests.map((test) =>
    el("li", { class: "hud-item", data: { test: test.key } }, el("span", { class: "hud-mark" }), el("span", { class: "hud-name" }, test.label), el("span", { class: "hud-value" })),
  );
  const hud = el("ol", { class: "hud", "aria-label": "The five routine tests on this machine" }, hudItems);
  const scaleNote = el("p", { class: "stage-note" }, `Misses drawn ${MISS_SCALE} x larger. Schematic, not to scale.`);
  host.append(canvas, scaleNote, hud);

  // ------------------------------------------------------------ state

  let colours = readColours();
  let scenario = null;
  let fault = null;
  const missTarget = new Float32Array(2 * count);
  const missShown = new Float32Array(2 * count);
  const missFrom = new Float32Array(2 * count);
  let easeStart = -Infinity;
  let sweepStart = performance.now();
  let frame = 0;
  let running = false;
  let lastVisited = -1;
  let lastComplete = false;

  // ------------------------------------------------------------ geometry on screen

  let fit = null;
  // The cameras of the broken part, filled while a frame is drawn.
  const cameraRings = [];

  function layout() {
    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (!width || !height) return null;
    const ratio = Math.min(window.devicePixelRatio || 1, 2);
    const pw = Math.round(width * ratio);
    const ph = Math.round(height * ratio);
    if (canvas.width !== pw || canvas.height !== ph) {
      canvas.width = pw;
      canvas.height = ph;
    }
    const narrow = width < 700;
    // Leave room for the HUD below and for the magnified target: beside the
    // machine when wide, in a band under it when narrow.
    const insetR = narrow ? Math.min(54, width * 0.14) : clamp(Math.min(width * 0.11, height * 0.22), 70, 150);
    const hudSpace = narrow ? 2 * insetR + 24 : 76;
    const usableW = narrow ? width : width * 0.72;
    const usableH = height - hudSpace - (narrow ? 40 : 30);
    const scale = Math.min(usableW / (SCENE.right - SCENE.left), usableH / (SCENE.top - SCENE.bottom));
    const sceneW = (SCENE.right - SCENE.left) * scale;
    const left = narrow ? (width - sceneW) / 2 : Math.max(16, width * 0.36 - sceneW / 2);
    const top = (narrow ? 40 : 30) + (usableH - (SCENE.top - SCENE.bottom) * scale) / 2;
    const insetX = narrow ? width / 2 : width * 0.82;
    const insetY = narrow ? height - insetR - 12 : top + (usableH * 0.42);
    fit = {
      ratio,
      width,
      height,
      narrow,
      scale,
      x: (u) => left + (u - SCENE.left) * scale,
      y: (v) => top + (SCENE.top - v) * scale,
      inset: { x: insetX, y: insetY, r: insetR },
    };
    return fit;
  }

  /** Where the source is at sweep position `p` (0 to count), in room mm. */
  function sourceAt(p) {
    const step = Math.min(Math.floor(p), count - 1);
    const next = Math.min(step + 1, count - 1);
    const local = p - step;
    // Stop at each position, then move: a smooth step between the two.
    const t = local < 0.45 ? 0 : (local - 0.45) / 0.55;
    const s = t * t * (3 - 2 * t);
    const a = sources[order[step]];
    const b = sources[order[next]];
    const point = [0, 1, 2].map((i) => a[i] + (b[i] - a[i]) * s);
    const length = Math.hypot(...point) || 1;
    const radius = meta.nodes.source_to_target_mm;
    return { room: point.map((value) => (value / length) * radius), node: order[step], dwelling: local < 0.45 };
  }

  /** The delivered beam's miss at a node, as a room vector of mm (enlarged). */
  function missVector(node, factor) {
    const mx = missShown[2 * node] * factor;
    const my = missShown[2 * node + 1] * factor;
    const { ax, ay } = frames[node];
    return [mx * ax[0] + my * ay[0], mx * ax[1] + my * ay[1], mx * ax[2] + my * ay[2]];
  }

  /** The arm, posed so that its tool holds the source at `room`. */
  function armPose(room) {
    const s = view(room);
    const radius = Math.hypot(...room) || 1;
    const back = (distance) => view(room.map((value) => value * (1 + distance / radius)));
    const flange = back(HEAD_MM);
    const wrist = back(HEAD_MM + WRIST_MM);
    const shoulder = [BASE_U, SHOULDER_V];
    // A planar reach of two links from the shoulder to the wrist, the elbow
    // always on the same side so that the arm never flips.
    const du = wrist[0] - shoulder[0];
    const dv = wrist[1] - shoulder[1];
    const reach = clamp(Math.hypot(du, dv), Math.abs(UPPER_ARM_MM - FOREARM_MM) + 1, UPPER_ARM_MM + FOREARM_MM - 1);
    const toward = Math.atan2(dv, du);
    const bend = Math.acos(clamp((UPPER_ARM_MM ** 2 + reach ** 2 - FOREARM_MM ** 2) / (2 * UPPER_ARM_MM * reach), -1, 1));
    const elbow = [shoulder[0] + UPPER_ARM_MM * Math.cos(toward + bend), shoulder[1] + UPPER_ARM_MM * Math.sin(toward + bend)];
    const roll = [elbow[0] + (wrist[0] - elbow[0]) * 0.32, elbow[1] + (wrist[1] - elbow[1]) * 0.32];
    return {
      source: s,
      flange,
      wrist,
      // Joint 1 turns the base, 2 is the shoulder, 3 the elbow, 4 rolls the
      // forearm, 5 bends the wrist and 6 turns the flange.
      joints: [[BASE_U, FLOOR_V + 120], shoulder, elbow, roll, wrist, flange],
    };
  }

  // ------------------------------------------------------------ drawing

  function line(ctx, a, b) {
    ctx.beginPath();
    ctx.moveTo(fit.x(a[0]), fit.y(a[1]));
    ctx.lineTo(fit.x(b[0]), fit.y(b[1]));
    ctx.stroke();
  }

  function glowLine(ctx, a, b, colour, width) {
    ctx.strokeStyle = colour;
    ctx.globalAlpha = 0.22;
    ctx.lineWidth = width * 4;
    line(ctx, a, b);
    ctx.globalAlpha = 1;
    ctx.lineWidth = width;
    line(ctx, a, b);
  }

  function ring(ctx, u, v, radiusPx, pulse, colour) {
    const x = fit.x(u);
    const y = fit.y(v);
    ctx.strokeStyle = colour;
    ctx.globalAlpha = 0.25 + 0.35 * pulse;
    ctx.lineWidth = 6;
    ctx.beginPath();
    ctx.arc(x, y, radiusPx + 4 * pulse, 0, 2 * Math.PI);
    ctx.stroke();
    ctx.globalAlpha = 1;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(x, y, radiusPx + 4 * pulse, 0, 2 * Math.PI);
    ctx.stroke();
  }

  /** The camera of index `which`: X-ray source, imager and its line of sight. */
  function cameraGeometry(which, shiftMm, tiltRad) {
    const [su, sv] = XRAY_SOURCES[which];
    const length = Math.hypot(su, sv);
    const dir = [-su / length, -sv / length];
    // The imager sits where the line of sight through the target meets the floor.
    const reachFloor = (FLOOR_V + 40 - sv) / dir[1];
    const centre = [su + dir[0] * reachFloor + shiftMm, FLOOR_V + 40];
    // The panel stands across the line of sight, turned by the tilt.
    const angle = Math.atan2(dir[1], dir[0]) + Math.PI / 2 + tiltRad;
    const across = [Math.cos(angle), Math.sin(angle)];
    const panel = [
      [centre[0] - across[0] * IMAGER_HALF_MM, centre[1] - across[1] * IMAGER_HALF_MM],
      [centre[0] + across[0] * IMAGER_HALF_MM, centre[1] + across[1] * IMAGER_HALF_MM],
    ];
    return { source: [su, sv], centre, panel };
  }

  function draw(now) {
    if (!layout()) return;
    const ctx = canvas.getContext("2d");
    const { ratio, width, height, scale } = fit;
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.fillStyle = colours.bg;
    ctx.fillRect(0, 0, width, height);
    const still = reducedMotion();

    // Misses ease to the selected machine.
    const e = clamp((now - easeStart) / EASE_MS, 0, 1);
    const eased = e < 1 ? 1 - (1 - e) ** 3 : 1;
    for (let i = 0; i < missShown.length; i += 1) missShown[i] = missFrom[i] + (missTarget[i] - missFrom[i]) * eased;

    // Where the sweep is.
    const cycle = SWEEP_MS + HOLD_MS;
    const elapsed = still ? SWEEP_MS : (((now - sweepStart) % cycle) + cycle) % cycle;
    const p = still ? 0 : Math.min((elapsed / SWEEP_MS) * count, count - 1e-6);
    const complete = still || elapsed >= SWEEP_MS;
    const visited = complete ? count : Math.floor(p) + 1;
    const pulse = still ? 0.5 : 0.5 + 0.5 * Math.sin(now / 260);
    const strength = fault ? 0.45 + 0.55 * (scenario.step / 10) : 0;

    if (!still) updateHud(visited, complete);

    const group = fault ? fault.key : "";
    const cameraFault = /^imager|^registration/.test(group);
    const cameraIndexes = group.endsWith("_both") || group.startsWith("registration") ? [0, 1] : group.endsWith("_one") ? [0] : [];
    const magnitudeMm = fault ? scenario.magnitude : 0;

    // ---- floor, couch and cameras
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = colours.structure;
    ctx.lineWidth = 1;
    line(ctx, [SCENE.left, FLOOR_V], [SCENE.right, FLOOR_V]);
    // Couch: a slab under the target on a pedestal.
    ctx.fillStyle = colours.structure;
    ctx.globalAlpha = 0.55;
    ctx.fillRect(fit.x(-420), fit.y(-90), 1500 * scale, 55 * scale);
    ctx.fillRect(fit.x(560), fit.y(-145), 160 * scale, (FLOOR_V + 145) * -scale);
    ctx.globalAlpha = 1;

    for (let which = 0; which < 2; which += 1) {
      const hit = cameraIndexes.includes(which);
      const shift = hit && group.startsWith("imager_shift") ? magnitudeMm * MISS_SCALE : 0;
      const tiltRad = hit && group.startsWith("imager_tilt") ? (magnitudeMm / 1000) * MISS_SCALE : 0;
      const camera = cameraGeometry(which, shift, tiltRad);
      ctx.strokeStyle = hit ? colours.accent : colours.ghost;
      ctx.globalAlpha = hit ? 0.35 + 0.3 * pulse * strength : 0.22;
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 5]);
      line(ctx, camera.source, camera.centre);
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
      // X-ray source.
      ctx.fillStyle = hit ? colours.accent : colours.structure;
      ctx.fillRect(fit.x(camera.source[0]) - 9, fit.y(camera.source[1]) - 7, 18, 14);
      // Imager.
      ctx.strokeStyle = hit ? colours.accent : colours.ghost;
      ctx.lineWidth = 5;
      line(ctx, camera.panel[0], camera.panel[1]);
      if (hit) cameraRings.push(camera);
    }

    // ---- planned positions
    const ordinal = new Int16Array(count).fill(-1);
    for (let i = 0; i < visited; i += 1) ordinal[order[i]] = i;
    for (let node = 0; node < count; node += 1) {
      const [u, v, depth] = viewed[node];
      const near = (depth / 800 + 1) / 2;
      ctx.fillStyle = ordinal[node] >= 0 ? colours.accent : colours.ghost;
      ctx.globalAlpha = ordinal[node] >= 0 ? 0.35 + 0.35 * near : 0.18 + 0.3 * near;
      ctx.beginPath();
      ctx.arc(fit.x(u), fit.y(v), 1.2 + 1.6 * near, 0, 2 * Math.PI);
      ctx.fill();
    }
    ctx.globalAlpha = 1;

    // ---- the arm, posed to hold the source where the sweep is
    const now3 = still ? { room: sources[laserNode], node: laserNode, dwelling: false } : sourceAt(p);
    const pose = armPose(now3.room);
    const warm = group === "thermal_expansion";
    // Base column, upper arm, forearm and wrist, with a width in mm.
    const links = [
      [pose.joints[0], pose.joints[1], 110],
      [pose.joints[1], pose.joints[2], 90],
      [pose.joints[2], pose.wrist, 70],
      [pose.wrist, pose.flange, 55],
    ];
    ctx.fillStyle = colours.structure;
    ctx.fillRect(fit.x(BASE_U - 230), fit.y(FLOOR_V + 70), 460 * scale, 70 * scale);
    links.forEach(([a, b, widthMm], index) => {
      // The fault of one segment is drawn on the forearm: the data do not
      // say which link dimension was changed (it is drawn from the seed).
      const highlighted = warm || (group === "link_length" && index === 2);
      ctx.strokeStyle = highlighted ? (warm ? colours.warm : colours.accent) : colours.structure;
      ctx.globalAlpha = highlighted ? 0.55 + 0.45 * pulse * strength : 1;
      ctx.lineWidth = Math.max(3, widthMm * scale);
      line(ctx, a, b);
    });
    ctx.globalAlpha = 1;
    pose.joints.forEach(([u, v], index) => {
      ctx.fillStyle = colours.bg;
      ctx.strokeStyle = colours.ghost;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.arc(fit.x(u), fit.y(v), Math.max(3, (9 - index) * Math.min(1, scale * 3.4)), 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();
    });
    // Source head: a block along the beam, behind the source point.
    ctx.strokeStyle = group === "tool_offset" || group === "tool_tilt" ? colours.accent : colours.ink;
    ctx.lineWidth = Math.max(5, 100 * scale);
    ctx.lineCap = "butt";
    line(ctx, pose.source, pose.flange);
    ctx.lineCap = "round";

    // ---- the target
    const tx = fit.x(0);
    const ty = fit.y(0);
    ctx.strokeStyle = colours.ink;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(tx, ty, Math.max(4, 22 * scale), 0, 2 * Math.PI);
    ctx.stroke();

    // ---- beams: dashed as planned, solid as delivered
    const beam = (node, room, prominent) => {
      const s = view(room);
      const hit = view(missVector(node, MISS_SCALE));
      const beyond = 1.3;
      const far = [s[0] + (hit[0] - s[0]) * beyond, s[1] + (hit[1] - s[1]) * beyond];
      if (!prominent) {
        ctx.globalAlpha = 0.16;
        ctx.strokeStyle = colours.accent;
        ctx.lineWidth = 1;
        line(ctx, s, far);
        ctx.globalAlpha = 1;
        return;
      }
      ctx.strokeStyle = colours.ghost;
      ctx.lineWidth = 1.2;
      ctx.setLineDash([6, 6]);
      line(ctx, s, [s[0] * (1 - beyond), s[1] * (1 - beyond)]);
      ctx.setLineDash([]);
      glowLine(ctx, s, far, colours.accent, now3.dwelling ? 2.2 : 1.5);
      // Where the cameras found the target, at which this beam was aimed:
      // shown for a fault of the cameras or of the target finding.
      if (cameraFault) {
        const fx = fit.x(hit[0]);
        const fy = fit.y(hit[1]);
        ctx.strokeStyle = colours.accent;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(fx - 7, fy);
        ctx.lineTo(fx + 7, fy);
        ctx.moveTo(fx, fy - 7);
        ctx.lineTo(fx, fy + 7);
        ctx.stroke();
        ctx.font = `12px ${colours.font}`;
        ctx.fillStyle = colours.ink;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        ctx.fillText("found target", fx + 18, fy - 20);
      }
    };
    if (still) for (const node of order) beam(node, sources[node], false);
    beam(now3.node, now3.room, true);
    // The source point and the planned centre on top.
    ctx.fillStyle = colours.accent;
    ctx.beginPath();
    ctx.arc(fit.x(pose.source[0]), fit.y(pose.source[1]), 3, 0, 2 * Math.PI);
    ctx.fill();
    ctx.strokeStyle = colours.ink;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(tx - 6, ty);
    ctx.lineTo(tx + 6, ty);
    ctx.moveTo(tx, ty - 6);
    ctx.lineTo(tx, ty + 6);
    ctx.stroke();

    // A check pulse at the target when the sweep is at a test's position.
    if (now3.dwelling) {
      const index = ballNodes.has(now3.node) ? 0 : now3.node === laserNode ? 2 : -1;
      if (index >= 0) {
        const passed = scenario.qa[index].passed;
        const local = (p % 1) / 0.45;
        ctx.strokeStyle = passed ? colours.pass : colours.fail;
        ctx.globalAlpha = 1 - local;
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.arc(tx, ty, 10 + 40 * local, 0, 2 * Math.PI);
        ctx.stroke();
        ctx.globalAlpha = 1;
      }
    }

    // ---- the broken part
    if (fault) {
      const amount = 0.5 + 0.5 * pulse;
      const hl = (u, v, r) => ring(ctx, u, v, r, amount * strength, colours.accent);
      const joint = group.match(/^encoder_offset_joint_(\d)$/);
      if (joint) {
        const [u, v] = pose.joints[Number(joint[1]) - 1];
        hl(u, v, 16);
      }
      else if (group === "stale_calibration") {
        pose.joints.forEach(([u, v]) => hl(u, v, 12));
      } else if (warm) {
        hl((pose.joints[1][0] + pose.joints[2][0]) / 2, (pose.joints[1][1] + pose.joints[2][1]) / 2, 18);
      } else if (group === "link_length") {
        hl((pose.joints[2][0] + pose.wrist[0]) / 2, (pose.joints[2][1] + pose.wrist[1]) / 2, 18);
      } else if (group === "tool_offset" || group === "tool_tilt") {
        hl((pose.source[0] + pose.flange[0]) / 2, (pose.source[1] + pose.flange[1]) / 2, 24);
      } else if (cameraFault) {
        cameraRings.forEach((camera) => hl(camera.centre[0], camera.centre[1], 22));
        if (group.startsWith("registration")) hl(0, 0, Math.max(14, 40 * scale));
      }
    }
    cameraRings.length = 0;
    drawLabel(ctx);

    // ---- the magnified target: where each beam passed, seen along it
    drawInset(ctx, visited, complete, still);
  }

  function drawLabel(ctx) {
    const x = fit.narrow ? 14 : 28;
    const y = fit.narrow ? 22 : 34;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.font = `600 ${fit.narrow ? 13 : 15}px ${colours.font}`;
    const text = fault ? fault.label : "Nothing broken";
    ctx.fillStyle = colours.ink;
    ctx.fillText(text, x, y);
    const textWidth = ctx.measureText(text).width;
    if (fault) {
      ctx.font = `${fit.narrow ? 12 : 13}px ${colours.mono}`;
      ctx.fillStyle = colours.accent;
      const size = options.sizeText(scenario);
      ctx.fillText(size, x + textWidth + 10, y);
    } else {
      ctx.font = `13px ${colours.font}`;
      ctx.fillStyle = colours.muted;
      ctx.fillText("everyday errors only", x + textWidth + 10, y);
    }
  }

  function drawInset(ctx, visited, complete, still) {
    const { x, y, r } = fit.inset;
    const perMm = r / INSET_HALF_MM;
    ctx.fillStyle = colours.bg;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, 2 * Math.PI);
    ctx.fill();
    ctx.strokeStyle = colours.structure;
    ctx.lineWidth = 1;
    for (let ringMm = 1; ringMm <= INSET_HALF_MM; ringMm += 1) {
      ctx.beginPath();
      ctx.arc(x, y, ringMm * perMm, 0, 2 * Math.PI);
      ctx.stroke();
    }
    ctx.strokeStyle = colours.ghost;
    ctx.beginPath();
    ctx.moveTo(x - 8, y);
    ctx.lineTo(x + 8, y);
    ctx.moveTo(x, y - 8);
    ctx.lineTo(x, y + 8);
    ctx.stroke();

    // Each beam's hit, fading with age; the newest is brightest.
    ctx.fillStyle = colours.accent;
    let sumX = 0;
    let sumY = 0;
    for (let i = 0; i < visited; i += 1) {
      const node = order[i];
      const mx = missShown[2 * node];
      const my = missShown[2 * node + 1];
      sumX += mx;
      sumY += my;
      const size = Math.hypot(mx, my);
      const reach = Math.min(size, INSET_HALF_MM - 0.1);
      const k = size > 0 ? reach / size : 0;
      const age = (visited - 1 - i) / count;
      ctx.globalAlpha = still || complete ? 0.7 : clamp(1 - age * 0.8, 0.2, 1);
      ctx.beginPath();
      ctx.arc(x + mx * k * perMm, y - my * k * perMm, i === visited - 1 && !complete ? 3.4 : 2, 0, 2 * Math.PI);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
    // The mean of the hits so far.
    if (visited) {
      const mx = sumX / visited;
      const my = sumY / visited;
      ctx.strokeStyle = colours.ink;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.lineTo(x + mx * perMm, y - my * perMm);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(x + mx * perMm, y - my * perMm, 4, 0, 2 * Math.PI);
      ctx.stroke();
    }
    ctx.fillStyle = colours.muted;
    ctx.font = `12px ${colours.font}`;
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    if (!fit.narrow) {
      ctx.fillStyle = colours.ink;
      ctx.font = `600 13px ${colours.font}`;
      ctx.fillText("Target, seen along each beam", x, y - r - 30);
      ctx.fillStyle = colours.muted;
      ctx.font = `12px ${colours.font}`;
      ctx.fillText("Rings 1 mm apart. Open ring: mean of the hits", x, y - r - 12);
      ctx.fillText(`${visited} of ${count} beam positions`, x, y + r + 22);
    }
  }

  // ------------------------------------------------------------ HUD

  function setHud() {
    tests.forEach((test, index) => {
      const reading = scenario.qa[index];
      const item = hudItems[index];
      item.querySelector(".hud-mark").replaceChildren(mark(reading.passed ? "pass" : "fail"));
      const digits = test.unit === "%" ? 1 : 2;
      item.querySelector(".hud-value").textContent = reading.readable ? `${reading.value.toFixed(digits)}\u00a0${reading.unit}` : "unreadable";
      item.title = `${test.label}, ${frequency(test)}`;
    });
  }

  // Which positions light a test: the two of the quick aim check, the one
  // of the laser check, every position for the arm path check, and the
  // whole plan for the rehearsal and the dose pattern check.
  function updateHud(visited, complete) {
    // The last position is reached before the plan counts as complete, so a
    // change of either one updates the row.
    if (visited === lastVisited && complete === lastComplete) return;
    if (visited < lastVisited) {
      for (const item of hudItems) item.classList.remove("is-lit", "is-ping");
    }
    const ping = (index) => {
      const item = hudItems[index];
      item.classList.add("is-lit");
      item.classList.remove("is-ping");
      // Reading the size restarts the pulse animation of the style sheet.
      void item.offsetWidth;
      item.classList.add("is-ping");
    };
    const node = order[visited - 1];
    if (!complete && ballNodes.has(node)) ping(0);
    if (!complete && node === laserNode) ping(2);
    if (complete) {
      for (const index of [1, 3, 4]) if (!hudItems[index].classList.contains("is-lit")) ping(index);
      hudItems[0].classList.add("is-lit");
      hudItems[2].classList.add("is-lit");
    }
    hudItems[3].classList.toggle("is-running", !complete);
    lastVisited = visited;
    lastComplete = complete;
  }

  function lightAll() {
    for (const item of hudItems) {
      item.classList.add("is-lit");
      item.classList.remove("is-ping", "is-running");
    }
  }

  // ------------------------------------------------------------ loop

  function tick(now) {
    frame = 0;
    if (!running) return;
    draw(now);
    if (!reducedMotion()) frame = requestAnimationFrame(tick);
  }

  function start() {
    if (running) return;
    running = true;
    if (reducedMotion()) {
      lightAll();
      draw(performance.now());
      return;
    }
    frame = requestAnimationFrame(tick);
  }

  function stop() {
    running = false;
    if (frame) cancelAnimationFrame(frame);
    frame = 0;
  }

  document.addEventListener("visibilitychange", () => {
    if (document.hidden) stop();
    else if (host.isConnected && !host.closest("[hidden]")) start();
  });
  // A change of the motion preference switches between the sweep and the
  // still picture.
  window.matchMedia("(prefers-reduced-motion: reduce)").addEventListener("change", () => {
    if (!running) return;
    stop();
    start();
  });
  new ResizeObserver(() => {
    if (running && reducedMotion()) draw(performance.now());
  }).observe(canvas);

  /** Show another machine without restarting the sweep. */
  function setScenario(next, nextFault, missMm) {
    const first = scenario === null;
    scenario = next;
    fault = nextFault;
    missFrom.set(first ? missMm : missShown);
    missTarget.set(missMm);
    if (first) missShown.set(missMm);
    easeStart = first || reducedMotion() ? -Infinity : performance.now();
    setHud();
    canvas.setAttribute(
      "aria-label",
      `Schematic of the machine: the arm carries the radiation source through ${count} beam positions around the target. ` +
        (fault ? `Ringed: ${fault.label}. ` : "Nothing is broken. ") +
        `Dashed: the planned beam. Solid: the delivered beam, its miss drawn ${MISS_SCALE} times larger.`,
    );
    if (running && reducedMotion()) {
      lightAll();
      draw(performance.now());
    }
  }

  function refresh() {
    colours = readColours();
    if (running && reducedMotion()) draw(performance.now());
  }

  // Restart the sweep from the top (not used when the machine changes).
  sweepStart = performance.now();

  return { setScenario, start, stop, refresh };
}
