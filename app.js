/* MemCWM project page: every figure is drawn here from data.js (window.RV, built by build_data.py) and the
   paper's tables. Maps are top views in metres (screen x = world y, screen up = world x, as the engines' maps). */
(() => {
"use strict";
const RV = window.RV;
const NS = "http://www.w3.org/2000/svg";
const C = { ours: "#2457e0", first: "#c8653f", base: "#7d889c", ink: "#0f1c38", ink2: "#2f3d5c", muted: "#5a6681",
            rule: "#dde3ee", paper: "#ffffff", oursN: "#7fa2ff", firstN: "#e58a63" };
/* one colour per model (dataviz validate_palette, light: lightness, chroma and normal-vision floor pass; the CVD and
   contrast warnings are relieved by a direct label on every point and the table). MemCWM cobalt, no memory grey. */
const MCOL = { "Streaming CWM": "#1baf7a", "Invoker-Render": "#eda100", "Matrix-Game 4.0": "#e87ba4",
  "Matrix-Game 3.5": "#e87ba4", "Memorizon": "#008300" };
const mcol = name => MCOL[name] || (/^MemCWM/.test(name) ? C.ours : C.base);
const $ = (s, r = document) => r.querySelector(s);
const fmt = (v, d = 3) => v == null ? "–" : (d === 3 ? v.toFixed(3).replace(/^0/, "") : v.toFixed(d));
const sec = f => (f / 24).toFixed(1) + " s";

function s(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}
function h(tag, attrs = {}, html) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (html != null) e.innerHTML = html;
  return e;
}
function text(parent, x, y, str, attrs = {}) { const t = s("text", { x, y, ...attrs }, parent); t.textContent = str; return t; }

/* ---------- tooltip ---------- */
const tip = $("#tip");
function showTip(ev, html) {
  tip.innerHTML = html; tip.classList.add("on");
  const r = tip.getBoundingClientRect();
  let x = ev.clientX + 14, y = ev.clientY + 14;
  if (x + r.width > innerWidth - 8) x = ev.clientX - r.width - 14;
  if (y + r.height > innerHeight - 8) y = ev.clientY - r.height - 14;
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
const hideTip = () => tip.classList.remove("on");
function bindTip(el, fn) {
  el.addEventListener("pointermove", ev => showTip(ev, fn()));
  el.addEventListener("pointerleave", hideTip);
  el.addEventListener("focus", () => { const r = el.getBoundingClientRect(); showTip({ clientX: r.right, clientY: r.top }, fn()); });
  el.addEventListener("blur", hideTip);
}

/* ---------- video clock ---------- */
function onClock(video, cb) {
  let raf = 0;
  const tick = () => { cb(video.currentTime); if (!video.paused) raf = requestAnimationFrame(tick); };
  video.addEventListener("play", () => { cancelAnimationFrame(raf); raf = requestAnimationFrame(tick); });
  ["seeked", "timeupdate", "loadedmetadata"].forEach(e => video.addEventListener(e, () => cb(video.currentTime)));
}

/* ---------- route map ---------- */
// walk: {path:[[x,y]..] 4/s, cam:[[x,y,yaw]..] 4/s, pairs:[{i,j,c,m,n}]}
function routeMap(svg, walk, o = {}) {
  svg.replaceChildren();
  const dark = !!o.dark, W = 300;
  const P = walk.path, CAM = walk.cam;
  const all = P.concat(CAM.map(c => [c[0], c[1]]));
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const [x, y] of all) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  const dx = Math.max(y1 - y0, 10), dy = Math.max(x1 - x0, 10);           // screen width = world y, height = world x
  const pad = 14, padB = 26, Hh = Math.max(150, Math.min(o.maxH || 300, (W - 2 * pad) * dy / dx + pad + padB));
  const k = Math.min((W - 2 * pad) / dx, (Hh - pad - padB) / dy);
  const cx = (y0 + y1) / 2, cy = (x0 + x1) / 2;
  const X = p => W / 2 + (p[1] - cx) * k, Y = p => (Hh - padB + pad) / 2 - (p[0] - cy) * k;
  svg.setAttribute("viewBox", `0 0 ${W} ${Hh}`);
  const pts = a => a.map(p => `${X(p).toFixed(1)},${Y(p).toFixed(1)}`).join(" ");
  const ink = dark ? "#f5f7fb" : C.ink, faint = dark ? "#f5f7fb55" : "#24304730";
  const ours = dark ? C.oursN : C.ours, first = dark ? C.firstN : C.first;
  s("polyline", { points: pts(P), fill: "none", stroke: faint, "stroke-width": 2.2, "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
  const trail = s("polyline", { fill: "none", stroke: ink, "stroke-width": 2.2, "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
  // scale bar: 10 m (or 20 m on big maps)
  const m = dx > 120 ? 20 : 10;
  const sb = s("g", { opacity: .7 }, svg);
  s("path", { d: `M${pad} ${Hh - 6}h${m * k}`, stroke: dark ? "#a9b8d6" : C.muted, "stroke-width": 1.5 }, sb);
  text(sb, pad + m * k + 4, Hh - 3, `${m} m`, { "font-size": 9, fill: dark ? "#a9b8d6" : C.muted, "font-family": "Inter, sans-serif" });
  const ST = walk.step || 6;
  const at = f => { const q = Math.min(P.length - 1, Math.max(0, f / ST)); const a = Math.floor(q), b = Math.min(P.length - 1, a + 1), u = q - a;
    return [P[a][0] * (1 - u) + P[b][0] * u, P[a][1] * (1 - u) + P[b][1] * u]; };
  const pairG = s("g", {}, svg), pairs = [];
  (walk.pairs || []).forEach((p, n) => {
    const a = at(p.i), b = at(p.j);
    const g = s("g", { class: "pair", "data-n": n }, pairG);
    s("line", { x1: X(a), y1: Y(a), x2: X(b), y2: Y(b), stroke: ours, "stroke-width": 1, "stroke-dasharray": "2 2", opacity: .6 }, g);
    const ca = s("circle", { cx: X(a), cy: Y(a), r: 3.2, fill: dark ? "#0f1c38" : "#ffffff", stroke: first, "stroke-width": 1.6 }, g);
    const cb = s("circle", { cx: X(b), cy: Y(b), r: 3, fill: ours }, g);
    pairs.push({ g, ca, cb, p });
  });
  const start = P[0];
  s("rect", { x: X(start) - 4, y: Y(start) - 4, width: 8, height: 8, fill: ink, transform: `rotate(45 ${X(start)} ${Y(start)})` }, svg);
  const wedge = s("path", { fill: dark ? "#ffffff" : C.ink, opacity: dark ? .16 : .12 }, svg);
  const camDot = s("circle", { r: 2.6, fill: dark ? "#a9b8d6" : C.muted }, svg);
  const hero = s("circle", { r: 4.8, fill: ink, stroke: dark ? "#0f1c38" : "#fff", "stroke-width": 1.8 }, svg);
  const tLabel = s("text", { "font-size": 10, "font-family": "Inter, sans-serif", fill: first, "font-weight": 600 }, svg);
  let active = -1;
  function update(t) {
    const f = t * 24, q = Math.min(P.length - 1, f / ST), n = Math.floor(q);
    trail.setAttribute("points", pts(P.slice(0, n + 1).concat([at(f)])));
    const pnow = at(f); hero.setAttribute("cx", X(pnow)); hero.setAttribute("cy", Y(pnow));
    const c = CAM.length ? CAM[Math.min(CAM.length - 1, Math.round(q))] : [pnow[0], pnow[1], 0];
    wedge.style.display = camDot.style.display = CAM.length ? "" : "none";
    const cxp = X(c), cyp = Y(c), yaw = c[2] * Math.PI / 180, L = Math.min(34, 6 * k), half = 39 * Math.PI / 180;
    // world heading (cos yaw, sin yaw) in (x, y) -> screen (dx = sin, dy = -cos)
    const ang = a => [cxp + Math.sin(a) * L, cyp - Math.cos(a) * L];
    const [ax, ay] = ang(yaw - half), [bx, by] = ang(yaw + half);
    wedge.setAttribute("d", `M${cxp} ${cyp}L${ax} ${ay}L${bx} ${by}Z`);
    camDot.setAttribute("cx", cxp); camDot.setAttribute("cy", cyp);
    // active return: from 0.5 s before a revisit frame to 2 s after
    let best = -1;
    pairs.forEach((r, i) => { if (f >= r.p.j - 12 && f <= r.p.j + 48 && (best < 0 || Math.abs(r.p.j - f) < Math.abs(pairs[best].p.j - f))) best = i; });
    if (o.pin != null) best = o.pin;
    if (best !== active) {
      pairs.forEach((r, i) => { const on = i === best; r.ca.setAttribute("r", on ? 5.5 : 3.2); r.cb.setAttribute("r", on ? 5.5 : 3); r.g.setAttribute("opacity", best < 0 || on ? 1 : .35); });
      if (best >= 0) { const r = pairs[best]; tLabel.textContent = `first seen ${sec(r.p.i)}`;
        const x = r.ca.getAttribute("cx") * 1, y = r.ca.getAttribute("cy") * 1;
        tLabel.setAttribute("x", Math.min(W - 80, Math.max(4, x - 36))); tLabel.setAttribute("y", Math.max(12, y - 9)); }
      else tLabel.textContent = "";
      active = best;
      if (o.onActive) o.onActive(best >= 0 ? pairs[best].p : null);
    }
  }
  update(0);
  return { update, pin(n) { o.pin = n; active = -2; }, pairs };
}
function mapKey(el, dark) {
  el.innerHTML =
    `<span><svg width="12" height="12"><circle cx="6" cy="6" r="4.5" fill="${C.ink}"/></svg>walker now</span>` +
    `<span><svg width="14" height="12"><path d="M2 11L7 1L12 11Z" fill="${C.ink}" opacity=".18"/></svg>camera</span>` +
    `<span><svg width="12" height="12"><circle cx="6" cy="6" r="3.5" fill="#fff" stroke="${C.first}" stroke-width="1.6"/></svg>first visit</span>` +
    `<span><svg width="12" height="12"><circle cx="6" cy="6" r="3.5" fill="${C.ours}"/></svg>return</span>`;
}

/* ---------- hero: the walk drawn as it is walked (no video) ---------- */
(function hero() {
  if (!$("#hero-map")) return;
  const walk = RV.loop.find(w => w.id === "clip_loop_017");          // the two-minute loop shown in the hero
  const st = $("#hero-status"), tt = $("#hero-t"), T = walk.frames / 24, SPEED = 14;
  const map = routeMap($("#hero-map"), walk, { dark: true, maxH: 230, onActive: p => {
    if (p) { st.textContent = `Back: first drawn ${Math.round((p.j - p.i) / 24)} s ago`; st.classList.add("back"); }
    else { st.textContent = "Exploring"; st.classList.remove("back"); }
  } });
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) { map.update(T); tt.textContent = `t = ${Math.round(T)} s`; return; }
  let t0 = null, hold = 0;
  const tick = now => {
    if (t0 == null) t0 = now;
    let t = (now - t0) / 1000 * SPEED;
    if (t > T + 2 * SPEED) { t0 = now; t = 0; }                     // hold the finished walk ~2 s, then start again
    const tc = Math.min(t, T);
    map.update(tc); tt.textContent = `t = ${Math.round(tc)} s`;
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
})();

/* ---------- come back ---------- */
(function back() {
  const backs = RV.backs, seg = $("#back-seg"), grids = [...document.querySelectorAll("#backs .back-grid")];
  backs.forEach((b, n) => {
    $(`#back${n}-n`).textContent = `return ${fmt(b.n)}`; $(`#back${n}-m`).textContent = `return ${fmt(b.m)}`;
    $(`#back${n}-gap`).textContent = `, back after ${Math.round((b.j - b.i) / 24)} s`;
  });
  const when = $("#back-when");
  let mode = "auto", showB = false, timer = 0;
  const paint = () => { grids.forEach(g => g.classList.toggle("show-b", showB));
    when.innerHTML = showB ? "Showing the <b>return</b>" : "Showing the <b>first visit</b>"; };
  const loop = () => { showB = !showB; paint(); timer = setTimeout(loop, showB ? 3200 : 2200); };
  seg.querySelectorAll("button").forEach(btn => btn.addEventListener("click", () => {
    seg.querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", x === btn));
    mode = btn.dataset.v; clearTimeout(timer);
    if (mode === "auto") loop(); else { showB = mode === "b"; paint(); }
  }));
  paint(); timer = setTimeout(loop, 2200);
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) { clearTimeout(timer); }
})();

/* ---------- what each model reads ---------- */
(function span() {
  if (!$("#span")) return;
  const xs = t => (t < -8 ? (t + 30) * 0.2 : 4.4 + (t + 8) * 0.95);
  const X = t => (xs(t) / xs(2.667) * 100);
  const root = $("#span");
  const blk = (lane, a, b, cls, label = "") => { const d = h("div", { class: "blk " + cls }, label);
    d.style.left = X(a) + "%"; d.style.width = `calc(${X(b) - X(a)}% - 2px)`; lane.appendChild(d); return d; };
  const rows = [
    { name: "Streaming CWM", sub: "proxy → video, 33B", lanes: 3, sum: ["4.3 s", "last 4.3 s and the first frame; 0 memory tokens"], draw(L) {
        blk(L[0], -3.54, 0.71, "cap-b", "one caption for the take");
        for (let k = 0; k < 6; k++) blk(L[1], -3.54 + .708 * k, -3.54 + .708 * (k + 1), "prx");
        blk(L[2], -30, 0, "past", "older frames are forgotten"); blk(L[2], -30, -28.8, "anc");
        for (let k = 0; k < 5; k++) blk(L[2], -3.54 + .708 * k, -3.54 + .708 * (k + 1), "hist");
        blk(L[2], 0, 0.71, "new"); } },
    { name: "Memorizon", sub: "camera → video, 5B", lanes: 3, sum: ["+6 latents", "whole take by camera retrieval, as extra tokens"], draw(L) {
        blk(L[0], -1, 1, "cap-b", "one caption");
        blk(L[1], -1, 0, "cam"); blk(L[1], 0, 1, "cam");
        blk(L[2], -30, 0, "past", ""); blk(L[2], -30, -28.8, "anc");
        for (const t of [-25.5, -21, -16.5, -12.5, -6.6, -4.2]) { const d = h("div", { class: "ret", title: "retrieved latent" }); d.style.left = X(t) + "%";
          d.style.background = "transparent"; d.style.border = `2px solid ${C.ours}`; L[2].appendChild(d); }
        blk(L[2], -1, 0, "hist"); blk(L[2], 0, 1, "new"); } },
    { name: "MemCWM", sub: "proxy → video, 22B", lanes: 4, ours: true, sum: ["0 tokens", "whole take by voxel retrieval; memory replaces proxy pixels in the reference"], draw(L) {
        for (let k = 0; k < 4; k++) blk(L[0], -8 + 2.667 * k, -8 + 2.667 * (k + 1), "cap-b", `caption ${k + 1}`);
        for (let k = 0; k < 4; k++) blk(L[1], -8 + 2.667 * k, -8 + 2.667 * (k + 1), "pxm", "proxy ⊕ memory");
        blk(L[2], -30, -8, "past", "leave the window …");
        for (let k = 0; k < 3; k++) blk(L[2], -8 + 2.667 * k, -8 + 2.667 * (k + 1), "hist", "own, noised");
        blk(L[2], 0, 2.667, "new", "new segment");
        blk(L[3], -4, 0, "gate", "gate: seen < 4 s ago");
        for (let k = 0; k < 52; k++) { const t = -29.75 + .5 * k; if (t > -4) break;
          const on = (k >= 3 && k <= 9) || (k >= 29 && k <= 36);
          const d = h("div", { class: "kf" + (on ? " on" : "") }); d.style.left = X(t) + "%"; L[3].appendChild(d); } } },
  ];
  for (const r of rows) {
    const row = h("div", { class: "span-row" + (r.ours ? " ours-row" : "") });
    row.appendChild(h("div", { class: "span-name" + (r.ours ? " ours-t" : "") }, `${r.name}<small>${r.sub}</small>`));
    const tr = h("div", { class: "span-track" }); tr.style.height = (r.lanes * 24 - 6) + "px";
    const L = []; for (let k = 0; k < r.lanes; k++) { const l = h("div", { class: "lane" }); l.style.top = (k * 24) + "px"; tr.appendChild(l); L.push(l); }
    const now = h("div", { class: "span-now" }); now.style.left = X(0) + "%"; tr.appendChild(now);
    r.draw(L); row.appendChild(tr);
    row.appendChild(h("div", { class: "span-sum" }, `<b class="${r.ours ? "ours-t" : ""}">${r.sum[0]}</b>${r.sum[1]}`));
    root.appendChild(row);
  }
  const ax = h("div", { class: "span-axis" });
  for (const [t, l] of [[-30, "−30 s"], [-20, "−20"], [-8, "−8"], [-4, "−4"], [0, "now"], [2.667, "+2.7"]]) {
    const sp = h("span", {}, l); sp.style.left = X(t) + "%"; ax.appendChild(sp); }
  root.appendChild(ax);
  $("#span-key").innerHTML = [
    ["background:var(--ink)", "chunk generated now"], ["background:repeating-linear-gradient(135deg,#cfc4b4 0 3px,#e9e1d5 3px 7px)", "own past frames in context"],
    ["background:linear-gradient(90deg,#5b5450,#b7aea6)", "proxy: depth + classes from the code"], [`background:${C.ours}`, "memory read from earlier frames"],
    [`background:${C.first}`, "camera poses (no proxy)"], ["background:#fff;border:1px solid #cfc4b4", "text caption"],
    ["background:#ece5da", "generated earlier, no longer read"],
  ].map(([st, l]) => `<span><i style="${st}"></i>${l}</span>`).join("");
})();

/* ---------- method pipeline (inline SVG): steps light their path; memory on/off; output shows first visit ---------- */
(function pipeline() {
  const svg = document.getElementById("msvg"); if (!svg) return;
  const btns = [...document.querySelectorAll("#msteps button")];
  let cur = 0, timer = null, user = false;
  const set = n => {
    cur = n; if (n) svg.setAttribute("data-step", n); else svg.removeAttribute("data-step");
    btns.forEach(b => b.setAttribute("aria-pressed", +b.dataset.s === n));
  };
  const stop = () => { user = true; clearTimeout(timer); timer = null; };
  btns.forEach(b => {
    b.addEventListener("click", () => { stop(); set(cur === +b.dataset.s ? 0 : +b.dataset.s); });
    b.addEventListener("mouseenter", () => { if (user) set(+b.dataset.s); });
  });
  document.getElementById("msteps").addEventListener("mouseleave", () => { if (user && !btns.some(b => b.matches(":focus"))) set(cur); });
  // auto-play the four steps while the figure is on screen (2.6 s each, then the whole pipeline for 10 s, again),
  // paused off screen, stopped for good once the reader takes over
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (!reduce && "IntersectionObserver" in window) {
    let k = 0, seen = false;
    const tick = () => {
      timer = null; if (user || !seen) return;
      k = k % 5 + 1;                                  // 1..4 = steps, 5 = all lit
      set(k === 5 ? 0 : k);
      timer = setTimeout(tick, k === 5 ? 10000 : 2600);
    };
    new IntersectionObserver(es => es.forEach(e => {
      seen = e.isIntersecting;
      if (seen && !user && !timer) tick();
      if (!seen && timer) { clearTimeout(timer); timer = null; }
    }), { threshold: 0.45 }).observe(svg);
  }
  // memory on / off: the reference becomes the bare proxy and the memory path fades
  const ref = document.getElementById("m-ref");
  document.querySelectorAll(".mfig-bar [data-mem]").forEach(b => b.addEventListener("click", () => {
    const on = b.dataset.mem === "on";
    svg.classList.toggle("memoff", !on);
    ref.setAttribute("href", `media/figures/method/${on ? "reference" : "reference_off"}.jpg`);
    document.querySelectorAll(".mfig-bar [data-mem]").forEach(x => x.setAttribute("aria-pressed", x === b));
  }));
  // output: click to compare the return with the first visit
  const out = document.getElementById("m-out"), img = document.getElementById("m-out-img"), cap = document.getElementById("m-out-cap");
  let first = false;
  const flip = () => { first = !first; img.setAttribute("href", `media/figures/method/${first ? "out_first" : "out"}.jpg`);
    cap.textContent = first ? "first visit at 15.0 s" : "return at 46.7 s"; };
  out.addEventListener("click", flip);
  out.addEventListener("keydown", e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); flip(); } });
})();

/* ---------- method schematic ---------- */
// Top view of one street corner. Left: the scene (walk round a block, a facade, a tree that hides part of it from
// keyframe K). Right: what is done with it (read note, then the reference and the renderer). Steps add layers.
(function method() {
  const svg = $("#method-svg");
  if (!svg) return;                                   // the page now shows the paper's pipeline figure
  const L = n => s("g", { class: "m-layer", "data-step": n }, svg);
  const F = { "font-family": "Inter, sans-serif" };
  const t = (g, x, y, str, a = {}) => text(g, x, y, str, { "font-size": 11.5, fill: C.muted, ...F, ...a });
  const base = L(0);
  s("rect", { x: 0, y: 0, width: 720, height: 460, fill: "#edf1f6" }, base);
  // walk round the block (dashed centre line on a pale street)
  const walkPath = "M40 395 H430 V45 H70 V330";
  s("path", { d: walkPath, fill: "none", stroke: "#2430471a", "stroke-width": 16, "stroke-linejoin": "round" }, base);
  s("path", { d: walkPath, fill: "none", stroke: "#24304766", "stroke-width": 1.4, "stroke-dasharray": "5 5" }, base);
  s("path", { d: "M418 210l12 -14l12 14", fill: "none", stroke: "#24304788", "stroke-width": 1.4 }, base);
  t(base, 40, 424, "start");
  t(base, 250, 30, "165 s loop", { "text-anchor": "middle" });
  s("rect", { x: 120, y: 85, width: 250, height: 150, fill: "#d9e0ea", stroke: "#c9d1dd" }, base);
  t(base, 245, 112, "building", { "text-anchor": "middle" });
  s("path", { d: "M120 235H370", stroke: C.ink, "stroke-width": 4 }, base);
  t(base, 362, 228, "facade", { "text-anchor": "end", fill: C.ink2, "font-weight": 600 });
  s("circle", { cx: 205, cy: 312, r: 12, fill: "#d5dbe4", stroke: "#aeb8c6" }, base);
  t(base, 222, 316, "tree", { "font-size": 10.5 });
  s("line", { x1: 452, x2: 452, y1: 20, y2: 440, stroke: C.rule }, base);

  // 1. store: keyframes every 0.5 s along the first pass; keyframe K at 12 s sees the facade
  const g1 = L(1);
  for (let x = 60; x <= 420; x += 30) if (x !== 270) s("circle", { cx: x, cy: 395, r: 3.2, fill: "#f6c3a6" }, g1);
  s("path", { d: "M270 395 L170 235 L360 235 Z", fill: C.first, opacity: .13 }, g1);
  s("path", { d: "M270 395 L170 235 M270 395 L360 235", stroke: C.first, "stroke-width": 1.2 }, g1);
  s("rect", { x: 262, y: 387, width: 16, height: 16, rx: 3, fill: C.first }, g1);
  t(g1, 270, 424, "keyframe K at 12 s", { "text-anchor": "middle", fill: C.first, "font-weight": 600, "font-size": 12 });
  t(g1, 60, 380, "keyframe every 0.5 s", { fill: C.ours, "font-size": 10.5 });

  // the return camera R near the end of the loop, farther from the facade, looking at it at an angle (steps 2-4)
  const gR = L(2);
  s("path", { d: "M70 330 L130 235 L300 235 Z", fill: C.ours, opacity: .1 }, gR);
  s("path", { d: "M70 330 L130 235 M70 330 L300 235", stroke: C.ours, "stroke-width": 1.2 }, gR);
  s("circle", { cx: 70, cy: 330, r: 8, fill: C.ours }, gR);
  t(gR, 84, 352, "return at 140 s", { fill: C.ours, "font-weight": 600, "font-size": 12 });

  // 2. retrieve: facade voxels seen at the return vote for the keyframes that saw them
  const g2 = L(2);
  for (let x = 150; x < 300; x += 21) s("rect", { x, y: 222, width: 17, height: 10, fill: C.ours, opacity: .28, stroke: C.ours, "stroke-width": .8 }, g2);
  for (const kx of [210, 240, 300, 330])
    s("path", { d: `M${kx} 387 Q ${kx - 10} 300 ${Math.max(160, kx - 50)} 233`, fill: "none", stroke: C.ours, "stroke-width": 1, opacity: .5, "stroke-dasharray": "3 3" }, g2);
  for (const kx of [210, 240, 300, 330]) s("circle", { cx: kx, cy: 395, r: 5, fill: C.ours }, g2);
  t(g2, 245, 176, "voxel map", { "text-anchor": "middle", fill: C.ours, "font-weight": 600 });

  // 3. read through the proxy: rays from R end at proxy depth on the facade; each point is projected into K
  const g3 = L(3);
  for (const x of [235, 270, 300]) {
    s("line", { x1: 70, y1: 330, x2: x, y2: 235, stroke: C.ours, "stroke-width": 1.6 }, g3);
    s("line", { x1: x, y1: 235, x2: 270, y2: 395, stroke: C.first, "stroke-width": 1.3, "stroke-dasharray": "4 3" }, g3);
    s("circle", { cx: x, cy: 235, r: 4.5, fill: "#fff", stroke: C.ink, "stroke-width": 1.6 }, g3);
  }
  // a facade point K could not see: the tree is in the way, the depths disagree, the colour is not kept
  s("line", { x1: 70, y1: 330, x2: 160, y2: 235, stroke: C.ours, "stroke-width": 1.6 }, g3);
  s("line", { x1: 160, y1: 235, x2: 197, y2: 298, stroke: C.first, "stroke-width": 1.3, "stroke-dasharray": "4 3" }, g3);
  s("path", { d: "M152 248l16 -16M168 248l-16 -16", stroke: C.ink, "stroke-width": 2.4 }, g3);
  t(g3, 160, 214, "occluded", { "text-anchor": "middle", fill: C.ink, "font-weight": 600, "font-size": 10.5 });

  // 4. gate, composite into the reference, render
  const g4 = L(4);
  const bx = 472, by = 34, bw = 228;
  t(g4, bx, by, "Reference", { fill: C.ink, "font-weight": 600, "font-size": 12.5 });
  const defs = s("defs", {}, g4);
  const grad = s("linearGradient", { id: "pg", x1: 0, x2: 0, y1: 0, y2: 1 }, defs);
  s("stop", { offset: 0, "stop-color": "#d9dee6" }, grad); s("stop", { offset: 1, "stop-color": "#3b4252" }, grad);
  const mk = s("marker", { id: "ar", viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 6, markerHeight: 6, orient: "auto" }, defs);
  s("path", { d: "M0 0L10 5L0 10Z", fill: C.ink }, mk);
  s("rect", { x: bx, y: by + 14, width: bw, height: 110, rx: 3, fill: "url(#pg)" }, g4);
  for (const [x, y, w, hh] of [[60, 18, 40, 34], [104, 10, 46, 44], [154, 22, 34, 30]])
    s("rect", { x: bx + x, y: by + 14 + y, width: w, height: hh, fill: C.ours }, g4);
  t(g4, bx + 8, by + 114, "proxy", { fill: "#fff", "font-size": 10.5 });
  t(g4, bx + bw - 8, by + 34 + 50, "memory", { fill: "#fff", "font-size": 10.5, "text-anchor": "end", "font-weight": 600 });
  t(g4, bx + bw / 2 + 10, by + 191, "revisit gate", { fill: C.ours, "font-weight": 600, "font-size": 11 });
  s("line", { x1: bx + bw / 2, x2: bx + bw / 2, y1: by + 132, y2: by + 197, stroke: C.ink, "stroke-width": 1.5, "marker-end": "url(#ar)" }, g4);
  s("rect", { x: bx, y: by + 200, width: bw, height: 50, rx: 4, fill: C.ink }, g4);
  t(g4, bx + bw / 2, by + 221, "Causal renderer", { "text-anchor": "middle", fill: C.paper, "font-weight": 600, "font-size": 12.5 });
  t(g4, bx + bw / 2, by + 239, "4 steps, no new tokens", { "text-anchor": "middle", fill: "#a9b8d6", "font-size": 10.5 });
  s("line", { x1: bx + bw / 2, x2: bx + bw / 2, y1: by + 252, y2: by + 274, stroke: C.ink, "stroke-width": 1.5, "marker-end": "url(#ar)" }, g4);
  t(g4, bx + bw / 2, by + 292, "the return, as first drawn", { "text-anchor": "middle", fill: C.ours, "font-weight": 600, "font-size": 11 });

  const caps = {
    1: "<b>Store.</b> Frames of the first pass, with proxy depth and camera.",
    2: "<b>Retrieve.</b> Back at the facade, a voxel map finds the views that saw it.",
    3: "<b>Read.</b> Pixels warp into keyframe K through proxy depth; the tree is skipped.",
    4: "<b>Render.</b> Memory goes into the reference the renderer already reads.",
  };
  const set = n => {
    svg.querySelectorAll(".m-layer").forEach(g => { const k = +g.dataset.step; g.classList.toggle("m-off", k > n); g.classList.toggle("m-now", k === n && n > 0); });
    $("#method-cap").innerHTML = caps[n];
    $("#steps").querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", +b.dataset.s === n));
  };
  $("#steps").querySelectorAll("button").forEach(b => b.addEventListener("click", () => set(+b.dataset.s)));
  set(Math.min(4, Math.max(1, +new URLSearchParams(location.search).get("step") || 4)));   // full picture first
})();

/* ---------- video players with maps (CARLA-Revisit, Unreal) ---------- */
function player(prefix, walks, labelOf) {
  const seg = $(`#${prefix}-seg`), v = $(`#${prefix}-video`), list = $(`#${prefix}-returns`), tl = $(`#${prefix}-t`);
  mapKey($(`#${prefix}-key`));
  let map = null, btns = [];
  const load = (w, autoplay) => {
    v.poster = w.video + ".jpg"; v.src = w.video + ".mp4";
    if (autoplay) v.play().catch(() => {});
    map = routeMap($(`#${prefix}-map`), w, { maxH: 260, onActive: p => btns.forEach(b => b.classList.toggle("on", b._p === p)) });
    list.replaceChildren(); btns = [];
    const ps = [...w.pairs].sort((a, b) => a.j - b.j);
    if (!ps.length) list.appendChild(h("li", {}, `<span class="cap">No scored returns in the part shown.</span>`));
    for (const p of ps) {
      const li = h("li"), b = h("button", { type: "button" },
        `<span>${sec(p.i)} → ${sec(p.j)}</span><span class="v">${fmt(p.n)} → <b>${fmt(p.m)}</b></span>`);
      b._p = p; b.title = "Jump to this return";
      b.addEventListener("click", () => { v.currentTime = Math.max(0, p.j / 24 - 1); v.play().catch(() => {}); });
      li.appendChild(b); list.appendChild(li); btns.push(b);
    }
    const head = h("li", {}, `<span class="cap" style="display:block;margin:8px 0 4px">Returns, first visit → return. LPIPS without → <b class="ours-t">with</b> memory</span>`);
    list.prepend(head);
  };
  walks.forEach((w, i) => {
    const b = h("button", { type: "button", "aria-pressed": i === 0 }, labelOf(w));
    b.addEventListener("click", () => { seg.querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", x === b)); load(w, true); });
    seg.appendChild(b);
  });
  onClock(v, t => { tl.textContent = t.toFixed(1) + " s"; if (map) map.update(t); });
  load(walks[0], false);
}
player("d1", RV.d1, w => w.label);
player("ue", RV.ue, w => w.label);

/* ---------- generic axis helpers ---------- */
const lin = (d0, d1, r0, r1) => v => r0 + (v - d0) / (d1 - d0) * (r1 - r0);
const logS = (d0, d1, r0, r1) => v => r0 + (Math.log(v) - Math.log(d0)) / (Math.log(d1) - Math.log(d0)) * (r1 - r0);
const font = { "font-family": "Inter, sans-serif" };

/* ---------- CARLA-Revisit: methods (paper Table 1) ---------- */
const T1 = [
  // name, input, psnr, fid, all, <8, >=8, revisit, gain, kind
  ["Streaming CWM", "proxy", 15.48, .517, .579, .533, .631, .56, .44, "b"],
  ["Invoker-Render", "proxy", 14.21, .544, .536, .487, .595, .57, .43, "b"],
  ["Matrix-Game 4.0", "proxy", 10.10, .666, .585, .591, .578, .32, .22, "b"],
  ["Memorizon", "camera", 11.81, .681, .649, .636, .675, .42, .17, "c"],
  ["Matrix-Game 3.5", "camera", 12.69, .666, .611, .564, .667, .51, .44, "c"],
  ["MemCWM (4 steps)", "proxy", 16.01, .426, .474, .401, .560, .72, .61, "o"],
  ["MemCWM teacher (30 steps)", "proxy", 16.17, .447, .490, .419, .573, .71, .62, "t"],
  ["LTX-CWM (no memory)", "proxy", 15.17, .462, .542, .487, .610, .64, .52, "n"],
];
(function table() {
  const tb = $("#d1-table");
  for (const r of T1) {
    const tr = h("tr", { class: r[9] === "o" ? "ours-r" : r[9] === "c" ? "dim" : "" });
    const sw = r[9] === "c" || r[9] === "t" ? `border:2px solid ${mcol(r[0])};background:#fff` : `background:${mcol(r[0])}`;
    tr.innerHTML = `<td><i class="mdot" style="${sw}"></i>${r[0]}${r[1] === "camera" ? " <small>(camera)</small>" : ""}</td><td>${r[2].toFixed(2)}</td><td>${fmt(r[3])}</td><td>${fmt(r[4])}</td>` +
      `<td>${r[7].toFixed(2).replace(/^0/, "")}</td><td>${r[8].toFixed(2).replace(/^0/, "")}</td>`;
    tb.appendChild(tr);
  }
  const gt = h("tr", { class: "dim" }); gt.innerHTML = "<td>Ground truth (reference)</td><td>–</td><td>–</td><td>.336</td><td>.77</td><td>.68</td>";
  tb.appendChild(gt);
})();

function pointStyle(kind, name) {
  if (kind === "o") return { fill: C.ours, stroke: "#fff", r: 7.5 };
  if (kind === "t") return { fill: "#fff", stroke: C.ours, r: 6 };
  if (kind === "n") return { fill: C.base, stroke: "#fff", r: 6.5 };
  if (kind === "c") return { fill: "#fff", stroke: mcol(name), r: 6 };     // camera input only: hollow
  return { fill: mcol(name), stroke: "#fff", r: 7 };
}
function rowTip(r) {
  return `<b>${r[0]}</b> · ${r[1]} input<br>Consistency LPIPS <b>${fmt(r[4])}</b> (&lt;8 s ${fmt(r[5])}, ≥8 s ${fmt(r[6])})<br>` +
    `Fidelity LPIPS <b>${fmt(r[3])}</b>, PSNR ${r[2].toFixed(2)}<br>Revisit ${r[7].toFixed(2)}, Gain ${r[8].toFixed(2)}`;
}
(function scatter() {
  if (!$("#d1-scatter")) return;
  const W = 560, H = 380, m = { l: 52, r: 20, t: 16, b: 46 };
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Consistency against fidelity LPIPS per method" });
  const x = lin(.40, .70, m.l, W - m.r), y = lin(.46, .66, H - m.b, m.t);
  for (const v of [.40, .45, .50, .55, .60, .65, .70]) { s("line", { x1: x(v), x2: x(v), y1: m.t, y2: H - m.b, stroke: "#24304714" }, svg);
    text(svg, x(v), H - m.b + 18, fmt(v, 3), { "text-anchor": "middle", "font-size": 12, ...font }); }
  for (const v of [.48, .52, .56, .60, .64]) { s("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: "#24304714" }, svg);
    text(svg, m.l - 8, y(v) + 4, fmt(v, 3), { "text-anchor": "end", "font-size": 12, ...font }); }
  s("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, stroke: C.ink }, svg);
  text(svg, (m.l + W - m.r) / 2, H - 6, "Fidelity LPIPS: revisit against ground truth →  worse", { "text-anchor": "middle", "font-size": 12, fill: C.muted, ...font });
  const yl = text(svg, 14, (m.t + H - m.b) / 2, "Consistency LPIPS ↓", { "text-anchor": "middle", "font-size": 12, fill: C.muted, ...font });
  yl.setAttribute("transform", `rotate(-90 14 ${(m.t + H - m.b) / 2})`);
  // memory arrow: LTX-CWM -> ours
  const n = T1.find(r => r[9] === "n"), o = T1.find(r => r[9] === "o");
  const mk = s("marker", { id: "ar2", viewBox: "0 0 10 10", refX: 8, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto" }, s("defs", {}, svg));
  s("path", { d: "M0 0L10 5L0 10Z", fill: C.ours }, mk);
  s("line", { x1: x(n[3]) - 2, y1: y(n[4]) + 8, x2: x(o[3]) + 4, y2: y(o[4]) - 10, stroke: C.ours, "stroke-width": 1.6, "marker-end": "url(#ar2)" }, svg);
  text(svg, (x(n[3]) + x(o[3])) / 2 + 10, (y(n[4]) + y(o[4])) / 2 + 4, "+ memory", { "font-size": 12, fill: C.ours, ...font, "font-weight": 600 });
  const lab = { "Streaming CWM": [8, -8, "start"], "Invoker-Render": [8, -8, "start"], "Matrix-Game 4.0": [-9, 4, "end"],
    "Memorizon": [-9, 4, "end"], "Matrix-Game 3.5": [0, -11, "middle"], "MemCWM (4 steps)": [11, 15, "start"],
    "MemCWM teacher (30 steps)": [9, -2, "start"], "LTX-CWM (no memory)": [10, -8, "start"] };
  for (const r of T1) {
    const st = pointStyle(r[9], r[0]);
    const g = s("g", { tabindex: 0, role: "img", "aria-label": `${r[0]}: consistency ${fmt(r[4])}, fidelity ${fmt(r[3])}` }, svg);
    s("circle", { cx: x(r[3]), cy: y(r[4]), r: st.r + 2, fill: "#ffffff" }, g);
    s("circle", { cx: x(r[3]), cy: y(r[4]), r: st.r, fill: st.fill, stroke: st.stroke, "stroke-width": 2 }, g);
    const [dx, dy, an] = lab[r[0]];
    const short = r[0].replace(" (4 steps)", "").replace(" (30 steps)", "").replace(" (no memory)", ", no memory");
    text(g, x(r[3]) + dx, y(r[4]) + dy, short, { "text-anchor": an, "font-size": 12, fill: r[9] === "o" ? C.ours : C.ink2,
      ...font, "font-weight": r[9] === "o" ? 700 : 500 });
    s("circle", { cx: x(r[3]), cy: y(r[4]), r: 16, class: "hit" }, g);
    bindTip(g, () => rowTip(r));
  }
  $("#d1-scatter").appendChild(svg);
})();

function dumbbellRows(el, rows, o) {
  // rows: {label, n, m, g?, tip}; o: {x0, x1, W}
  const W = 560, rh = o.rh || 40, m = { l: o.left || 120, r: 60, t: 8, b: 30 }, H = m.t + rows.length * rh + m.b;
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.aria || "" });
  const x = lin(o.x0, o.x1, m.l, W - m.r);
  for (const v of o.ticks) { s("line", { x1: x(v), x2: x(v), y1: m.t, y2: H - m.b, stroke: "#24304714" }, svg);
    text(svg, x(v), H - m.b + 18, fmt(v, 3), { "text-anchor": "middle", "font-size": 12, ...font }); }
  s("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, stroke: C.ink }, svg);
  rows.forEach((r, i) => {
    const cy = m.t + i * rh + rh / 2;
    const g = s("g", { tabindex: 0 }, svg);
    text(g, m.l - 12, cy + 4, r.label, { "text-anchor": "end", "font-size": 13, fill: C.ink2, ...font });
    if (r.g != null) { s("line", { x1: x(r.g), x2: x(r.g), y1: cy - 9, y2: cy + 9, stroke: C.first, "stroke-width": 2.5 }, g); }
    s("line", { x1: x(r.n), x2: x(r.m), y1: cy, y2: cy, stroke: "#2457e066", "stroke-width": 3, "stroke-linecap": "round" }, g);
    s("circle", { cx: x(r.n), cy, r: 6, fill: C.base, stroke: "#fff", "stroke-width": 1.5 }, g);
    s("circle", { cx: x(r.m), cy, r: 6.5, fill: C.ours, stroke: "#fff", "stroke-width": 1.5 }, g);
    text(g, W - m.r + 8, cy + 4, "−" + fmt(r.n - r.m), { "font-size": 12, fill: C.ours, ...font, "font-weight": 600 });
    s("rect", { x: 0, y: cy - rh / 2, width: W, height: rh, class: "hit" }, g);
    bindTip(g, () => r.tip);
  });
  el.appendChild(svg);
}
function legend(el, items) {
  el.innerHTML = items.map(([kind, l]) => {
    const sw = kind === "n" ? `<circle cx="11" cy="6" r="5" fill="${C.base}"/>` : kind === "m" ? `<circle cx="11" cy="6" r="5" fill="${C.ours}"/>`
      : `<line x1="11" x2="11" y1="0" y2="12" stroke="${C.first}" stroke-width="2.5"/>`;
    return `<span><svg viewBox="0 0 22 12">${sw}</svg>${l}</span>`; }).join("");
}
(function bins() {
  if (!$("#d1-bins")) return;
  const el = $("#d1-bins"); const lg = h("div", { class: "legend" }); el.appendChild(lg);
  legend(lg, [["n", "LTX-CWM, no memory"], ["m", "MemCWM"], ["g", "ground truth's own consistency"]]);
  const rows = [["all returns", .542, .474, .336], ["away < 8 s", .487, .401, .275], ["away ≥ 8 s", .610, .560, .413]].map(([l, n, m, g]) => ({
    label: l, n, m, g, tip: `<b>${l}</b><br><span class="g">no memory</span> ${fmt(n)} → <span class="o">with memory</span> <b>${fmt(m)}</b><br><span class="f">ground truth</span> ${fmt(g)}` }));
  dumbbellRows(el, rows, { x0: .25, x1: .65, ticks: [.3, .4, .5, .6], rh: 54, left: 110, aria: "Consistency by absence" });
  el.appendChild(h("p", { class: "cap" }, "Even the ground truth is not perfectly consistent with itself (lighting, moving actors); memory closes part of the gap within the history and beyond it."));
})();

/* ---------- loop study ---------- */
(function loops() {
  const walks = [...RV.loop].sort((a, b) => (b.n - b.m) - (a.n - a.m));
  const ul = $("#walks"); legend($("#loop-legend"), [["n", "without memory"], ["m", "with memory"]]);
  const x0 = .38, x1 = .74, X = v => (v - x0) / (x1 - x0) * 100;
  const v = $("#loop-video");
  let cur = null, map = null;
  const tl = $("#loop-timeline");
  function timeline(w) {
    tl.replaceChildren();
    const W = 560, H = 120, m = { l: 8, r: 8, t: 10, b: 26 }, T = w.frames / 24;
    const x = lin(0, T, m.l, W - m.r), base = H - m.b;
    const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Returns along the walk's timeline" });
    s("line", { x1: m.l, x2: W - m.r, y1: base, y2: base, stroke: C.ink }, svg);
    for (let t = 0; t <= T; t += 30) { s("line", { x1: x(t), x2: x(t), y1: base, y2: base + 4, stroke: C.ink }, svg);
      text(svg, x(t), base + 17, t + (t === 0 ? " s" : ""), { "text-anchor": "middle", "font-size": 11, ...font, fill: C.muted }); }
    const maxG = Math.max(...w.pairs.map(p => p.n - p.m), .05);
    const sorted = [...w.pairs].sort((a, b) => (a.n - a.m) - (b.n - b.m));
    for (const p of sorted) {
      const a = x(p.i / 24), b = x(p.j / 24), gain = p.n - p.m, hh = 12 + Math.max(0, gain) / maxG * (base - m.t - 16);
      const g = s("g", { tabindex: 0 }, svg);
      s("path", { d: `M${a} ${base} C ${a} ${base - hh}, ${b} ${base - hh}, ${b} ${base}`, fill: "none",
        stroke: gain > 0 ? C.ours : C.base, "stroke-width": 1.4, opacity: gain > 0 ? .3 + .6 * gain / maxG : .5 }, g);
      s("circle", { cx: a, cy: base, r: 2.6, fill: C.first }, g);
      s("circle", { cx: b, cy: base, r: 2.6, fill: C.ours }, g);
      const hit = s("path", { d: `M${a} ${base} C ${a} ${base - hh}, ${b} ${base - hh}, ${b} ${base}`, fill: "none", stroke: "transparent", "stroke-width": 10 }, g);
      hit.style.cursor = w.video ? "pointer" : "default";
      bindTip(g, () => `<b>first visit ${sec(p.i)} → return ${sec(p.j)}</b><br>away ${Math.round((p.j - p.i) / 24)} s${p.c ? ", close pose" : ""}<br>` +
        `<span class="g">without memory</span> ${fmt(p.n)} → <span class="o">with</span> <b>${fmt(p.m)}</b>` + (w.video ? "<br><i>click to play</i>" : ""));
      g.addEventListener("click", () => { if (w.video) { v.currentTime = Math.max(0, p.j / 24 - 1); v.play().catch(() => {}); v.scrollIntoView({ behavior: "smooth", block: "center" }); } });
    }
    tl.appendChild(svg);
    tl.appendChild(h("p", { class: "cap", style: "margin-top:6px" }, `Each arc joins a first visit (orange) to its return (blue); taller, darker arcs gained more from memory.`));
  }
  function select(w) {
    cur = w;
    ul.querySelectorAll(".walk").forEach(b => b.setAttribute("aria-pressed", b._w === w));
    $("#loop-title").textContent = `Walk ${w.id.slice(-3)}, ${w.map.replace("_Opt", "")}`;
    map = routeMap($("#loop-map"), w, { maxH: 320 });
    map.update(w.video ? v.currentTime : w.frames / 24);
    $("#loop-t").textContent = w.video ? "follows the video" : `${Math.round(w.frames / 24)} s walk`;
    timeline(w);
  }
  for (const w of walks) {
    const li = h("li"), b = h("button", { class: "walk", type: "button", "aria-pressed": "false" });
    b._w = w;
    b.innerHTML = `<span class="wn">${w.video ? "▶ " : ""}Walk ${w.id.slice(-3)} <span class="muted">${w.map.replace("_Opt", "").replace("Town", "T")}</span></span>` +
      `<svg viewBox="0 0 100 14" preserveAspectRatio="none"><line x1="${X(w.n)}" x2="${X(w.m)}" y1="7" y2="7" stroke="#2457e066" stroke-width="3" vector-effect="non-scaling-stroke"/></svg>` +
      `<span class="wv">${fmt(w.n)} → <b>${fmt(w.m)}</b></span>`;
    // dots drawn as HTML so they stay round in the stretched svg
    const svgEl = b.querySelector("svg"); const wrap = h("span", { style: "position:relative;display:block" }); svgEl.replaceWith(wrap); wrap.appendChild(svgEl);
    for (const [val, col, r] of [[w.n, C.base, 10], [w.m, C.ours, 11]]) {
      const d = h("i", { style: `position:absolute;top:50%;left:${X(val)}%;width:${r}px;height:${r}px;margin:-${r / 2}px 0 0 -${r / 2}px;border-radius:50%;background:${col};border:1.5px solid #fff` });
      wrap.appendChild(d); }
    b.addEventListener("click", () => select(w));
    bindTip(b, () => `<b>Walk ${w.id.slice(-3)}</b>, ${w.map.replace("_Opt", "")} · ${w.pairs.length} returns, longest absence ${w.absence} s<br>` +
      `<span class="g">without memory</span> ${fmt(w.n)} → <span class="o">with</span> <b>${fmt(w.m)}</b>`);
    li.appendChild(b); ul.appendChild(li);
  }
  const ax = $("#walk-axis"); ax.innerHTML = "<span></span><span class='ticks'></span><span></span>";
  for (const t of [.4, .5, .6, .7]) { const sp = h("span", {}, fmt(t)); sp.style.left = X(t) + "%"; ax.querySelector(".ticks").appendChild(sp); }
  mapKey($("#loop-key"));
  onClock(v, t => { if (cur && cur.video && map) map.update(t); });
  select(walks.find(w => w.video));
})();

/* ---------- Unreal: all walks ---------- */
(function ue() {
  if (!$("#ue-dumbbell")) return;
  const NAMES = { AnchientRuins: "Ancient ruins", AsianTemple: "Temple", City: "City of Brass", CyberpunkIndustries: "Cyberpunk ind.",
    Downtown: "Downtown", JapaneseKit: "Cyberpunk village", TrainStation: "Train station", Village: "Village" };
  const cnt = {};
  const rows = RV.ue_walks.map(w => { const nm = NAMES[w.id] || w.id; cnt[nm] = (cnt[nm] || 0) + 1; return { ...w, nm, k: cnt[nm] }; })
    .map(w => ({ label: cnt[w.nm] > 1 ? `${w.nm} ${w.k}` : w.nm, n: w.n, m: w.m,
      tip: `<b>${cnt[w.nm] > 1 ? w.nm + " " + w.k : w.nm}</b> · ${w.np} returns<br><span class="g">without memory</span> ${fmt(w.n)} → <span class="o">with</span> <b>${fmt(w.m)}</b>` }))
    .sort((a, b) => (b.n - b.m) - (a.n - a.m));
  const el = $("#ue-dumbbell"); const lg = h("div", { class: "legend" }); el.appendChild(lg);
  legend(lg, [["n", "without memory"], ["m", "with memory"]]);
  dumbbellRows(el, rows, { x0: .38, x1: .78, ticks: [.4, .5, .6, .7], rh: 24, left: 140, aria: "Unreal walks: consistency without and with memory" });
})();

/* ---------- cost ---------- */
(function cost() {
  if (!$("#cost-scatter")) return;
  const R = [ // name, GPU-s/s, consistency, kind
    ["Streaming CWM", 35.0, .579, "b"], ["Invoker-Render", 39.1, .536, "b"], ["Matrix-Game 4.0", 2.7, .585, "b"],
    ["Memorizon", 6.3, .649, "c"], ["Matrix-Game 3.5", 23.1, .611, "c"], ["LTX-CWM (no memory)", 4.7, .542, "n"],
    ["MemCWM", 5.1, .474, "o"],
    ["LTX-CWM, history 16 s", 4.7 + 6.1 / 2.667, .585, "h"],     // LTX-CWM plus its extra 6.1 s per 2.67 s segment
  ];
  const W = 560, H = 380, m = { l: 52, r: 20, t: 16, b: 46 };
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Consistency against cost" });
  const x = logS(2, 50, m.l, W - m.r), y = lin(.46, .66, H - m.b, m.t);
  for (const v of [2, 5, 10, 20, 50]) { s("line", { x1: x(v), x2: x(v), y1: m.t, y2: H - m.b, stroke: "#24304714" }, svg);
    text(svg, x(v), H - m.b + 18, v, { "text-anchor": "middle", "font-size": 12, ...font }); }
  for (const v of [.48, .52, .56, .60, .64]) { s("line", { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: "#24304714" }, svg);
    text(svg, m.l - 8, y(v) + 4, fmt(v), { "text-anchor": "end", "font-size": 12, ...font }); }
  s("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, stroke: C.ink }, svg);
  text(svg, (m.l + W - m.r) / 2, H - 6, "GPU-seconds per second of video (log) →  slower", { "text-anchor": "middle", "font-size": 12, fill: C.muted, ...font });
  const yl = text(svg, 14, (m.t + H - m.b) / 2, "Consistency LPIPS", { "text-anchor": "middle", "font-size": 12, fill: C.muted, ...font });
  yl.setAttribute("transform", `rotate(-90 14 ${(m.t + H - m.b) / 2})`);
  const lab = { "Streaming CWM": [-9, 4, "end"], "Invoker-Render": [-9, 4, "end"], "Matrix-Game 4.0": [0, -11, "middle"], "Memorizon": [9, 4, "start"],
    "Matrix-Game 3.5": [-9, 4, "end"], "LTX-CWM (no memory)": [9, 4, "start"], "MemCWM": [9, 4, "start"], "LTX-CWM, history 16 s": [9, 4, "start"] };
  for (const r of R) {
    const st = r[3] === "h" ? { fill: "#fff", stroke: C.base, r: 5.5 } : pointStyle(r[3], r[0]);
    const g = s("g", { tabindex: 0 }, svg);
    s("circle", { cx: x(r[1]), cy: y(r[2]), r: st.r + 2, fill: "#ffffff" }, g);
    s("circle", { cx: x(r[1]), cy: y(r[2]), r: st.r, fill: st.fill, stroke: st.stroke, "stroke-width": 2 }, g);
    const [dx, dy, an] = lab[r[0]];
    text(g, x(r[1]) + dx, y(r[2]) + dy, r[0], { "text-anchor": an, "font-size": 12, fill: r[3] === "o" ? C.ours : C.ink2, ...font, "font-weight": r[3] === "o" ? 700 : 500 });
    s("circle", { cx: x(r[1]), cy: y(r[2]), r: 16, class: "hit" }, g);
    bindTip(g, () => `<b>${r[0]}</b><br>${r[1].toFixed(1)} GPU-s per second of video<br>consistency LPIPS <b>${fmt(r[2])}</b>` +
      (r[3] === "h" ? "<br>history doubled at inference (never trained); time = LTX-CWM plus its extra time" : ""));
  }
  $("#cost-scatter").appendChild(svg);
})();

/* ---------- paste vs render ---------- */
(function paste() {
  if (!$("#paste-bars")) return;
  const M = [ // metric, no memory, pasted, ours, note
    ["Consistency LPIPS", .542, .459, .474, "against own first visit"],
    ["Fidelity LPIPS", .462, .458, .426, "against ground truth"],
    ["Jump at segment boundaries", null, 1.55, 1.03, "relative to the frame-to-frame change"],
    ["Flicker along memory edges", null, 1.78, 1.17, "relative to elsewhere in the frame"],
  ];
  const el = $("#paste-bars"); const lg = h("div", { class: "legend" }); el.appendChild(lg);
  lg.innerHTML = `<span><svg viewBox="0 0 22 12"><rect width="22" height="12" rx="2" fill="${C.base}" opacity=".45"/></svg>no memory</span>` +
    `<span><svg viewBox="0 0 22 12"><rect width="22" height="12" rx="2" fill="${C.ink2}"/></svg>memory pasted</span>` +
    `<span><svg viewBox="0 0 22 12"><rect width="22" height="12" rx="2" fill="${C.ours}"/></svg>memory rendered (ours)</span>`;
  const W = 560, bh = 14, gap = 4, m = { l: 0, r: 56 };
  let H = 0; const blocks = M.map(r => { const n = r[1] == null ? 2 : 3; const hh = 26 + n * (bh + gap) + 14; H += hh; return hh; });
  const svg = s("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Pasting against rendering memory" });
  let y0 = 0;
  M.forEach((r, k) => {
    text(svg, 0, y0 + 16, r[0], { "font-size": 13, fill: C.ink, ...font, "font-weight": 600 });
    text(svg, W, y0 + 16, r[4], { "font-size": 11.5, fill: C.muted, ...font, "text-anchor": "end" });
    const vals = [[r[1], C.base, .45, "no memory"], [r[2], C.ink2, 1, "pasted"], [r[3], C.ours, 1, "rendered (ours)"]].filter(q => q[0] != null);
    const mx = Math.max(...vals.map(q => q[0])) * 1.04;
    vals.forEach(([v, col, op, nm], i) => {
      const y = y0 + 26 + i * (bh + gap), w = v / mx * (W - m.r);
      const g = s("g", { tabindex: 0 }, svg);
      s("rect", { x: 0, y, width: w, height: bh, rx: 2, fill: col, opacity: op }, g);
      text(g, w + 6, y + bh - 3, r[0].includes("LPIPS") ? fmt(v) : v.toFixed(2), { "font-size": 12, fill: C.ink2, ...font, "font-weight": nm.includes("ours") ? 600 : 400 });
      s("rect", { x: 0, y: y - 2, width: W, height: bh + 4, class: "hit" }, g);
      bindTip(g, () => `<b>${r[0]}</b> · ${nm}: <b>${r[0].includes("LPIPS") ? fmt(v) : v.toFixed(2)}</b>`);
    });
    y0 += blocks[k];
  });
  el.appendChild(svg);
})();

/* ---------- styles gallery ---------- */
const STYLES = [   // all 57 s takes of the high-resolution models (2026-12-05, 2026-12-07, 2026-12-08) except Naruto (one-minute take)
  ["luffy_watercolor_2s0", "Luffy", "watercolour"], ["mario_clay_2s1", "Mario", "claymation"],
  ["link_lowpoly_2s0", "Link", "low-poly"], ["goku_retro90s_2s1", "Goku", "90s anime"],
  ["naruto_anime2d_2s0", "Naruto", "2D anime"], ["gojo_spiderverse_2s0", "Gojo", "Spider-Verse"],
  ["spiderman_pixel_2s2", "Spider-Man", "pixel art"], ["pikachu_vangogh_s0", "Pikachu", "Van Gogh"],
  ["thanos_ukiyoe_2s0", "Thanos", "ukiyo-e"], ["ironman_realistic_2s0", "Iron Man", "photoreal"],
  ["batman_gotham_2s2", "Batman", "night animation"], ["tanjiro_anime2d_2s0", "Tanjiro", "2D anime"],
  ["capamerica_realistic_2s2", "Captain America", "photoreal"], ["sasuke_anime2d_2s0", "Sasuke", "2D anime"],
];
const SHORT = new Set(STYLES.map(x => x[0]).filter(k => k !== "naruto_anime2d_2s0"));
/* ---------- characters and styles: one featured take, its first visit and revisit, and a strip of all takes ---------- */
(function gallery() {
  const v = $("#st-video"), strip = $("#st-thumbs"); if (!v) return;
  let meta = {}, btns = [];
  const sel = (k, play) => {
    const [, who, style] = STYLES.find(x => x[0] === k), m = meta[k];
    v.poster = `media/videos/style_${k}.jpg?v=10`; v.src = `media/videos/style_${k}.mp4?v=10`;
    if (play) v.play().catch(() => {});
    $("#st-cap").innerHTML = `<span><b>${who}</b>, ${style}</span><span>${SHORT.has(k) ? "57-second" : "one-minute"} walk, memory on</span>`;
    $(".fs").style.visibility = m ? "" : "hidden";                     // a walk that never returns: no pair
    if (m) { $("#st-a").src = `media/figures/style_first_${k}.jpg?v=10`; $("#st-b").src = `media/figures/style_back_${k}.jpg?v=10`; }
    $("#st-ta").textContent = m ? `${(m.i / 24).toFixed(1)} s` : "";
    $("#st-tb").textContent = m ? `${(m.j / 24).toFixed(1)} s, ${m.absence_s} s out of view` : "";
    btns.forEach(b => b.setAttribute("aria-pressed", b.dataset.k === k));
  };
  for (const [k, who, style] of STYLES) {
    const b = h("button", { type: "button", "data-k": k, "aria-pressed": false, title: `${who}, ${style}` },
      `<img src="media/videos/style_${k}.jpg?v=10" alt=""><span><b>${who}</b>${style}</span>`);
    b.addEventListener("click", () => sel(k, true)); strip.appendChild(b); btns.push(b);
  }
  fetch("media/figures/style_pairs.json?v=10").then(r => r.json()).then(m => { meta = m; sel(STYLES[0][0], false); })
    .catch(() => sel(STYLES[0][0], false));
})();

/* ---------- bibtex, nav ---------- */
$("#copy-bib").addEventListener("click", e => {
  navigator.clipboard?.writeText($("#bib").textContent).then(() => { e.target.textContent = "Copied"; setTimeout(() => e.target.textContent = "Copy BibTeX", 1600); });
});
const links = [...document.querySelectorAll(".mast nav a")];
const io = new IntersectionObserver(es => es.forEach(en => { if (en.isIntersecting) links.forEach(a => a.classList.toggle("on", a.getAttribute("href") === "#" + en.target.id)); }),
  { rootMargin: "-40% 0px -55% 0px" });
document.querySelectorAll("section[id]").forEach(sec => io.observe(sec));
})();
