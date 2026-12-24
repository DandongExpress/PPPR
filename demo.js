/* PPPR demo: five synchronised views of the same radar frames, and a small radar simulator. No dependencies.
   The data files call pppr.add(...). Coordinates: radar at the origin, x away from the radar, y to the side, z up, in metres. */
"use strict";
const pppr = (() => {
  const FPS = 15, RANGE = 0.148, NR = 48, NB = 32, ND = 16, J = 26, POINTS = 64;
  const BANDS = [-1.599, -1.053, -0.663, -0.429, -0.312, -0.234, -0.156, -0.078, 0.078, 0.156, 0.234, 0.312, 0.429, 0.663, 1.053, 1.56];
  const BONES = [[1, 0], [2, 1], [3, 2], [4, 3], [6, 0], [7, 6], [8, 7], [9, 8], [11, 0], [12, 11], [13, 12], [14, 13], [15, 14], [16, 15],
    [18, 12], [19, 18], [20, 19], [21, 20], [23, 12], [24, 23], [25, 24]];
  const INK = "#16233b", SOFT = "#4b5a73", LINE = "#d3deea", AXIS = "#8a94a3", TRUTH = "#6b7687";
  const $ = id => document.getElementById(id), minus = v => String(v).replace("-", "−");
  const mix = (a, b, t) => a.map((v, i) => Math.round(v + (b[i] - v) * t));

  /* colours */
  const VIRIDIS = [[68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142], [31, 158, 137], [53, 183, 121], [110, 206, 88], [181, 222, 43], [253, 231, 37]];
  const LUT = Array.from({ length: 256 }, (_, i) => { const t = i / 255 * 9, k = Math.min(8, t | 0); return mix(VIRIDIS[k], VIRIDIS[k + 1], t - k); });
  const TOWARDS = [35, 95, 152], STILL = [168, 178, 190], AWAY = [200, 86, 15];
  const velocityColour = v => mix(STILL, v < 0 ? TOWARDS : AWAY, Math.min(1, Math.abs(v)) ** 0.7);
  const rgba = (c, a = 1) => `rgba(${c},${a})`;

  function context(canvas) {
    const box = canvas.getBoundingClientRect(), q = Math.min(3, window.devicePixelRatio || 1);
    const w = Math.round(box.width * q), h = Math.round(box.height * q);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const g = canvas.getContext("2d");
    g.setTransform(q, 0, 0, q, 0, 0); g.clearRect(0, 0, box.width, box.height);
    g.font = '12px Lato, sans-serif';
    return [g, box.width, box.height];
  }

  /* ---------- heatmaps ---------- */
  const PAD = { l: 26, r: 6, t: 6, b: 34 }, buffer = document.createElement("canvas");
  const rowOf = (h, r) => PAD.t + h * (1 - (r + RANGE / 2) / (NR * RANGE));
  const columnOf = (w, sine) => PAD.l + w * ((sine * NB / 2 + NB / 2 + 0.5) / NB);

  /* values: function (range bin, column) -> 0..255; map: 0 side angle, 1 height angle, 2 velocity */
  function paintMap(canvas, map, values, joints) {
    const [g, W, H] = context(canvas), nx = map === 2 ? ND : NB, w = W - PAD.l - PAD.r, h = H - PAD.t - PAD.b;
    buffer.width = nx; buffer.height = NR;
    const b = buffer.getContext("2d"), image = b.createImageData(nx, NR);
    for (let r = 0; r < NR; r++) for (let x = 0; x < nx; x++) {
      const c = LUT[values(r, x)], i = 4 * ((NR - 1 - r) * nx + x);
      image.data[i] = c[0]; image.data[i + 1] = c[1]; image.data[i + 2] = c[2]; image.data[i + 3] = 255;
    }
    b.putImageData(image, 0, 0);
    g.imageSmoothingEnabled = map !== 2;
    g.drawImage(buffer, PAD.l, PAD.t, w, h);
    g.fillStyle = SOFT; g.textAlign = "right";
    for (const r of [1, 2, 3, 4, 5, 6]) g.fillText(r, PAD.l - 7, rowOf(h, r) + 4);
    g.textAlign = "center";
    if (map < 2) {
      for (const d of w > 210 ? [-60, -30, 0, 30, 60] : [-45, 0, 45]) g.fillText(minus(d) + "°", columnOf(w, Math.sin(d * Math.PI / 180)), H - PAD.b + 14);
      g.fillText(map ? "Up and down" : "Side to side", PAD.l + w / 2, H - 4);
    } else {
      for (const i of w > 210 ? [0, 2, 5, 10, 13, 15] : [0, 5, 10, 15]) g.fillText(minus(BANDS[i].toFixed(1)), PAD.l + w * (i + 0.5) / ND, H - PAD.b + 14);
      g.fillText("Velocity (m/s)", PAD.l + w / 2, H - 4);
    }
    if (joints && map < 2) {
      const at = j => { const [x, y, z] = joints(j), r = Math.hypot(x, y, z); return [columnOf(w, (map ? z : y) / r), rowOf(h, r)]; };
      g.strokeStyle = "#fff"; g.globalAlpha = 0.85; g.lineWidth = 1.25; g.beginPath();
      for (const [u, v] of BONES) { g.moveTo(...at(u)); g.lineTo(...at(v)); }
      g.stroke(); g.globalAlpha = 1;
    }
  }

  function mapCell(canvas, map, event) {
    const box = canvas.getBoundingClientRect(), nx = map === 2 ? ND : NB;
    const x = Math.floor((event.clientX - box.left - PAD.l) / (box.width - PAD.l - PAD.r) * nx);
    const r = NR - 1 - Math.floor((event.clientY - box.top - PAD.t) / (box.height - PAD.t - PAD.b) * NR);
    return x < 0 || x >= nx || r < 0 || r >= NR ? null : [r, x];
  }

  /* ---------- three-dimensional views, orthographic ---------- */
  const VIEWS = { angle: [-38, 16], front: [0, 3], side: [-90, 3], top: [0, 89] };
  const state = { clip: 0, frame: 0, map: 0, view: "angle", az: -38, el: 16, truth: true, playing: false, step: 0 };

  function camera(W, H, span, centre) {
    const a = state.az * Math.PI / 180, e = state.el * Math.PI / 180, ca = Math.cos(a), sa = Math.sin(a), ce = Math.cos(e), se = Math.sin(e);
    const s = Math.min(W * 1.15, H) / span, right = [-sa, ca, 0], up = [se * ca, se * sa, ce], depth = [ce * ca, ce * sa, -se];
    const dot = (v, p) => v[0] * (p[0] - centre[0]) + v[1] * (p[1] - centre[1]) + v[2] * (p[2] - centre[2]);
    return { s, right, up, at: p => [W / 2 + s * dot(right, p), H / 2 - s * dot(up, p), dot(depth, p)] };
  }

  function floor(g, cam, x0, x1, y0, y1) {
    const line = (p, q) => { const a = cam.at(p), b = cam.at(q); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); };
    g.strokeStyle = LINE; g.lineWidth = 1; g.beginPath();
    for (let x = x0; x <= x1; x++) line([x, y0, -1.4], [x, y1, -1.4]);
    for (let y = y0; y <= y1; y++) line([x0, y, -1.4], [x1, y, -1.4]);
    g.stroke();
  }

  function skeleton(g, cam, joints) {
    g.strokeStyle = TRUTH; g.lineWidth = 1.5; g.setLineDash([4, 3]); g.beginPath();
    for (const [u, v] of BONES) { const a = cam.at(joints(u)), b = cam.at(joints(v)); g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]); }
    g.stroke(); g.setLineDash([]);
  }

  /* ---------- the player ---------- */
  const clips = [], targets = {};
  const bytes = s => Uint8Array.from(atob(s), c => c.charCodeAt(0));
  const metres = s => { const v = new Int16Array(bytes(s).buffer), o = new Float32Array(v.length); for (let i = 0; i < v.length; i++) o[i] = v[i] / 1000; return o; };
  const clip = () => clips[state.clip];
  const truth = j => { const i = 3 * (state.frame * J + j), t = clip().truth; return [t[i], t[i + 1], t[i + 2]]; };

  function drawHeatmap(id, maps) {
    const nx = state.map === 2 ? ND : NB, start = state.frame * NR * nx, m = maps[state.map];
    paintMap($(id), state.map, (r, x) => m[start + r * nx + x], state.truth ? truth : null);
  }

  function drawPoints(id, cloud) {
    const [g, W, H] = context($(id)), cam = camera(W, H, 4.3, [3.8, 0, -0.45]), list = [];
    floor(g, cam, 2, 6, -2, 2);
    if (state.truth) skeleton(g, cam, truth);
    for (let i = 0; i < POINTS; i++) {
      const q = 5 * (state.frame * POINTS + i);
      if (cloud[q] < -30) continue;
      const p = [cloud[q], cloud[q + 1], cloud[q + 2]];
      list.push([...cam.at(p), cloud[q + 3], cloud[q + 4] * 100, Math.hypot(...p)]);
    }
    list.sort((a, b) => b[2] - a[2]);
    for (const p of list) {
      g.beginPath(); g.arc(p[0], p[1], 2.5 + 3 * (1 + p[4] / 15), 0, 7);
      g.fillStyle = rgba(velocityColour(p[3]), 0.9); g.fill(); g.strokeStyle = "#fff"; g.lineWidth = 0.75; g.stroke();
    }
    targets[id] = list.map(p => [p[0], p[1], `Distance ${p[5].toFixed(2)} m\nVelocity ${minus(p[3].toFixed(2))} m/s\nPower ${minus(p[4].toFixed(1))} dB`]);
  }

  /* A Gaussian is drawn as a soft spot: the same power spread over a larger area is fainter. */
  function drawPPPR(id) {
    const c = clip(), [g, W, H] = context($(id)), centre = [0, 0, 0];
    for (let j = 0; j < J; j++) { const t = truth(j); for (let d = 0; d < 3; d++) centre[d] += t[d] / J; }
    const cam = camera(W, H, 3.1, [centre[0], centre[1], -0.3]), list = [];
    floor(g, cam, 2, 5, -2, 2);
    for (let j = 0; j < J; j++) {
      const i = state.frame * J + j, q = c.cov.subarray(6 * i, 6 * i + 6), M = [[q[0], q[1], q[2]], [q[1], q[3], q[4]], [q[2], q[4], q[5]]];
      const f = (u, v) => { let t = 0; for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) t += u[a] * M[a][b] * v[b]; return t; };
      const A = f(cam.right, cam.right), B = f(cam.right, cam.up), E = f(cam.up, cam.up), h = Math.hypot((A - E) / 2, B), m = (A + E) / 2;
      const p = [c.p[3 * i], c.p[3 * i + 1], c.p[3 * i + 2]], long = Math.sqrt(Math.max(4e-4, m + h)), short = Math.sqrt(Math.max(4e-4, m - h));
      list.push({ at: cam.at(p), long, short, turn: -Math.atan2(2 * B, A - E) / 2, v: c.speed[i], power: c.power[i] * 100, r: Math.hypot(...p) });
    }
    for (const l of [...list].sort((a, b) => b.at[2] - a.at[2])) {
      const colour = velocityColour(l.v), alpha = Math.min(0.85, (0.25 + 0.75 * Math.max(0, 1 + l.power / 20)) * Math.min(1, 0.012 / (l.long * l.short)) ** 0.55);
      g.save(); g.translate(l.at[0], l.at[1]); g.rotate(l.turn); g.scale(cam.s * l.long, cam.s * l.short);
      const spot = g.createRadialGradient(0, 0, 0, 0, 0, 2.4);
      for (let k = 0; k <= 8; k++) { const x = k / 8; spot.addColorStop(x, rgba(colour, alpha * (Math.exp(-0.5 * (2.4 * x) ** 2) - 0.056 * x))); }
      g.fillStyle = spot; g.beginPath(); g.arc(0, 0, 2.4, 0, 7); g.fill(); g.restore();
    }
    if (state.truth) skeleton(g, cam, truth);
    for (const l of list) { g.beginPath(); g.arc(l.at[0], l.at[1], 3.5, 0, 7); g.fillStyle = rgba(velocityColour(l.v)); g.fill(); g.strokeStyle = "#fff"; g.lineWidth = 1; g.stroke(); }
    targets[id] = list.map(l => [l.at[0], l.at[1], `Distance ${l.r.toFixed(2)} m\nVelocity ${minus(l.v.toFixed(2))} m/s\nPower ${minus(l.power.toFixed(1))} dB`]);
  }

  function draw() {
    const c = clip();
    if (!c || !c.p) return;
    drawHeatmap("v1", c.measured); drawPoints("v2", c.points); drawPPPR("v3"); drawHeatmap("v4", c.simulated); drawPoints("v5", c.pointsPPPR);
    $("time").value = state.frame; $("clock").textContent = (state.frame / FPS).toFixed(1) + " s";
  }

  /* ---------- controls ---------- */
  const STEPS = [
    "1 and 2 are the formats that radar networks usually read. 3 is PPPR. 4 and 5 are the same two formats again, made from PPPR. All five come from the same 32 ms of radar data. <b>Press the numbers to go through the views one by one.</b>",
    "<b>1. Heatmap.</b> The radar measures the reflected power for every distance, angle and velocity. There is only one person in the room, about 3.5 m away. The other bright areas are clutter, such as echoes that took a detour.",
    "<b>2. Point cloud.</b> The usual way to get rid of clutter: keep only the strongest cells of the heatmap. Little data is left, but clutter that is strong stays, and parts of the body that reflect weakly are gone.",
    "<b>3. PPPR.</b> One Gaussian for each of the 26 joints. Its place and shape say where the energy comes from, its colour how fast it moves, its opacity how strongly it reflects. It starts from the average body and is fitted to this frame. PPPR is the <em>input</em> of a pose network, not yet the pose: some Gaussians still pick up clutter and lie away from their joint.",
    "<b>4. PPPR-Heatmap.</b> A simulated radar looks at the 26 Gaussians and produces a heatmap again. Compare it with view 1. A network that was made for heatmaps can read it without any change.",
    "<b>5. PPPR-PC.</b> The method of view 2, applied to view 4. This is PPPR for networks that read point clouds. Compare it with view 2.",
  ];

  function choose(group, value) { for (const b of $(group).querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset.v === String(value))); }

  function setStep(k) {
    state.step = k; choose("steps", k); $("explain").innerHTML = STEPS[k];
    document.querySelectorAll(".view").forEach((v, i) => v.classList.toggle("dim", k > 0 && i + 1 !== k && !(k === 4 && i === 0) && !(k === 5 && i === 1)));
  }

  function load(k, then) {
    const c = clips[k];
    if (c.p) return then();
    const s = document.createElement("script");
    s.src = `data/${c.id}.js`; s.onload = then;
    s.onerror = () => { $("explain").textContent = "The recording could not be loaded. Please reload the page."; };
    document.head.append(s);
  }

  function add(d) {
    const c = clips.find(x => x.id === d.id);
    for (const k of ["measured", "simulated"]) c[k] = d[k].map(bytes);
    for (const k of ["truth", "points", "pointsPPPR", "cov", "speed", "power", "p"]) c[k] = metres(d[k]);
    c.frames = d.frames;
  }

  let last = 0;
  function tick(now) {
    if (!state.playing) return;
    if (!last) last = now;
    const steps = Math.floor((now - last) * FPS / 1000);
    if (steps > 0) { state.frame = (state.frame + Math.min(steps, 5)) % clip().frames; last += steps * 1000 / FPS; if (now - last > 500) last = now; draw(); }
    requestAnimationFrame(tick);
  }
  function play(on) {
    if (on === state.playing) return;
    state.playing = on; $("play").textContent = on ? "Pause" : "Play"; last = 0;
    if (on) requestAnimationFrame(tick);
  }

  function tip(event, text) {
    const t = $("tip");
    if (!text) { t.style.display = "none"; return; }
    t.textContent = text; t.style.display = "block";
    t.style.left = Math.min(innerWidth - t.offsetWidth - 8, event.clientX + 14) + "px";
    t.style.top = Math.min(innerHeight - t.offsetHeight - 8, event.clientY + 14) + "px";
  }

  function start(list) {
    clips.push(...list);
    const query = new URLSearchParams(location.search), wanted = clips.findIndex(c => c.id === query.get("clip"));
    if (wanted >= 0) state.clip = wanted;
    clips.forEach((c, i) => { const b = document.createElement("button"); b.type = "button"; b.dataset.v = i; b.textContent = c.title; $("clips").append(b); });
    const group = (id, value, act) => { choose(id, value); $(id).addEventListener("click", e => { const b = e.target.closest("button"); if (b) { choose(id, b.dataset.v); act(b.dataset.v); } }); };
    group("clips", state.clip, v => load(+v, () => { state.clip = +v; state.frame = 0; draw(); }));
    group("maps", state.map, v => { state.map = +v; draw(); });
    group("views", state.view, v => { state.view = v; [state.az, state.el] = VIEWS[v]; draw(); });
    group("steps", 0, v => setStep(+v));
    $("truth").onchange = e => { state.truth = e.target.checked; draw(); };
    $("time").oninput = e => { play(false); state.frame = +e.target.value; draw(); };
    $("play").onclick = () => { wants = !state.playing; play(wants); };
    setStep(0);

    for (const id of ["v2", "v3", "v5"]) {
      const c = $(id); let from = null;
      c.onpointerdown = e => { from = [e.clientX, e.clientY, state.az, state.el]; c.setPointerCapture(e.pointerId); };
      c.onpointerup = c.onpointercancel = () => { from = null; };
      c.onpointerleave = () => tip();
      c.onpointermove = e => {
        if (from) {
          state.az = from[2] - (e.clientX - from[0]) * 0.5; state.el = Math.max(-10, Math.min(89, from[3] + (e.clientY - from[1]) * 0.4));
          choose("views", ""); tip(); draw(); return;
        }
        const box = c.getBoundingClientRect(), x = e.clientX - box.left, y = e.clientY - box.top;
        let best = null, near = 14;
        for (const t of targets[id] || []) { const d = Math.hypot(t[0] - x, t[1] - y); if (d < near) { near = d; best = t; } }
        tip(e, best && best[2]);
      };
    }
    for (const [id, key] of [["v1", "measured"], ["v4", "simulated"]]) {
      const c = $(id);
      c.onpointerleave = () => tip();
      c.onpointermove = e => {
        const cell = clip().p && mapCell(c, state.map, e);
        if (!cell) return tip();
        const [r, x] = cell, nx = state.map === 2 ? ND : NB, v = clip()[key][state.map][state.frame * NR * nx + r * nx + x];
        const where = state.map === 2 ? `Velocity ${minus(BANDS[x].toFixed(2))} m/s` : `Angle ${minus((Math.asin((x - NB / 2) * 2 / NB) * 180 / Math.PI).toFixed(0))}°`;
        tip(e, `Distance ${(r * RANGE).toFixed(2)} m\n${where}\nPower ${v ? minus((v / 255 * 20 - 20).toFixed(1)) + " dB" : "below −20 dB"}`);
      };
    }

    let wants = !matchMedia("(prefers-reduced-motion: reduce)").matches && !query.has("still");
    load(state.clip, () => {
      state.frame = Math.min(clip().frames - 1, +(query.get("still") || 0));
      draw(); document.body.dataset.ready = "1";
      new ResizeObserver(draw).observe($("demo"));
      new IntersectionObserver(([e]) => play(wants && e.isIntersecting), { threshold: 0.15 }).observe($("demo"));
      if (document.fonts) document.fonts.ready.then(() => { draw(); simulator(); });
    });
  }

  /* ---------- one Gaussian in front of a simulated radar: the equations of pppr/radar_simulation.py ---------- */
  const ANTENNAS = [[0, 2], [0, 3], [1, 2], [1, 3], [2, 0], [2, 1], [2, 2], [2, 3], [3, 0], [3, 1], [3, 2], [3, 3]];
  const LOBE = 0.45, SPREAD = 0.3, HALF = [0.312, 0.234, 0.156, 0.078, 0.039, 0.039, 0.039, 0.039, 0.039, 0.039, 0.039, 0.039, 0.078, 0.156, 0.234, 0.273];

  function response({ distance, angle, velocity, size }) {
    const range = new Float64Array(NR), beams = new Float64Array(NB), doppler = new Float64Array(ND), sine = Math.sin(angle * Math.PI / 180);
    let total = 0;
    for (let r = 0; r < NR; r++) total += range[r] = Math.exp(-0.5 * (r - distance / RANGE) ** 2 / (LOBE ** 2 + (size / RANGE) ** 2));
    for (let r = 0; r < NR; r++) range[r] /= total;
    for (let a = 0; a < NB; a++) for (let e = 0; e < NB; e++) {
      const ka = Math.PI * sine - 2 * Math.PI * (a - NB / 2) / NB, ke = -2 * Math.PI * (e - NB / 2) / NB;
      let re = 0, im = 0;
      for (const [row, column] of ANTENNAS) { const f = ka * column + ke * row; re += Math.cos(f); im += Math.sin(f); }
      beams[a] += (re * re + im * im) / ANTENNAS.length ** 2;
    }
    total = 0;
    for (let d = 0; d < ND; d++) total += doppler[d] = Math.exp(-0.5 * (BANDS[d] - velocity) ** 2 / (HALF[d] ** 2 + SPREAD ** 2));
    for (let d = 0; d < ND; d++) doppler[d] /= total;
    return { range, beams, doppler };
  }

  function simulate(joints) {
    const angle = new Float64Array(NR * NB), speed = new Float64Array(NR * ND);
    for (const j of joints) {
      const { range, beams, doppler } = response(j), sum = beams.reduce((a, b) => a + b, 0);
      for (let r = 0; r < NR; r++) {
        for (let a = 0; a < NB; a++) angle[r * NB + a] += range[r] * beams[a];
        for (let d = 0; d < ND; d++) speed[r * ND + d] += range[r] * doppler[d] * sum;
      }
    }
    return [angle, speed];
  }

  const FIXED = { distance: 3.5, angle: -4, velocity: -0.5, size: 0.08 };
  const PRESETS = {
    one: { second: false, distance: 3.5, angle: 0, velocity: 0.5, size: 8 },
    merged: { second: true, distance: 3.5, angle: 4, velocity: -0.5, size: 8 },
    separate: { second: true, distance: 3.5, angle: 4, velocity: 0.9, size: 8 },
  };
  const TEXTS = {
    one: "One joint gives one spot. The spot is wide from side to side, because a small radar has only a few antennas. Move the sliders and watch both maps.",
    merged: "Two shoulders, half a metre apart, move together. On both maps they are one spot, so this radar cannot tell them apart.",
    separate: "The same two shoulders, but the person turns: one comes closer, one moves away. The angle map does not change, the velocity map shows two spots. This is why every Gaussian in PPPR also carries a velocity and Doppler features.",
  };
  let preset = "one";

  function simulator() {
    if (!$("s1")) return;
    const v = k => +$("s-" + k).value, joint = { distance: v("distance"), angle: v("angle"), velocity: v("velocity"), size: v("size") / 100 };
    $("o-distance").textContent = joint.distance.toFixed(1) + " m"; $("o-angle").textContent = minus(joint.angle) + "°";
    $("o-velocity").textContent = minus(joint.velocity.toFixed(1)) + " m/s"; $("o-size").textContent = v("size") + " cm";
    const maps = simulate(PRESETS[preset].second ? [joint, FIXED] : [joint]);
    maps.forEach((m, i) => {
      const top = Math.max(...m), nx = i ? ND : NB;
      paintMap($(i ? "s2" : "s1"), i ? 2 : 0, (r, x) => Math.max(0, Math.min(255, Math.round((1 + Math.log10(m[r * nx + x] / top + 1e-12) / 2) * 255))));
    });
  }

  function startSimulator() {
    const set = k => { preset = k; for (const q of ["distance", "angle", "velocity", "size"]) $("s-" + q).value = PRESETS[k][q]; $("s-text").textContent = TEXTS[k]; choose("presets", k); simulator(); };
    $("presets").addEventListener("click", e => { const b = e.target.closest("button"); if (b) set(b.dataset.v); });
    for (const q of ["distance", "angle", "velocity", "size"]) $("s-" + q).oninput = simulator;
    new ResizeObserver(simulator).observe($("s1"));
    set("one");
  }

  return { add, start, startSimulator, simulate };
})();
