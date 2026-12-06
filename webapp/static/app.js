"use strict";
const $ = (id) => document.getElementById(id);
const STAGES = [
  ["prepare", "Prepare video"], ["track", "Track motion"], ["smooth", "Smooth camera path"],
  ["crop", "Fit crop"], ["render", "Render"],
];
const state = { methods: [], method: null, upload: null, meta: null, runs: {}, current: null, polling: false, chart: "speed" };

async function api(path, options) {
  const response = await fetch(path, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.error || `Request failed (${response.status})`);
  return body;
}

// ---------------------------------------------------------------- setup panel
async function init() {
  const [{ methods, default: preferred }, { samples }] = await Promise.all([api("/api/methods"), api("/api/samples")]);
  state.methods = methods;
  state.method = preferred;
  $("methods").innerHTML = methods.map((m) => `
    <label class="method${m.key === preferred ? " active" : ""}" data-key="${m.key}">
      <input type="radio" name="method" value="${m.key}"${m.key === preferred ? " checked" : ""}>
      <span class="name">${m.label}${m.key === preferred ? '<span class="badge">Recommended</span>' : ""}</span>
      <span class="desc">${m.summary}</span>
    </label>`).join("");
  $("methods").addEventListener("change", (e) => {
    state.method = e.target.value;
    document.querySelectorAll(".method").forEach((el) => el.classList.toggle("active", el.dataset.key === state.method));
    updateButton();
  });
  $("samples").innerHTML = samples.map((s) => `<button class="chip" data-key="${s.key}" title="${s.summary}">${s.label}</button>`).join("");
  $("samples").addEventListener("click", (e) => {
    const chip = e.target.closest(".chip");
    if (!chip) return;
    document.querySelectorAll("#samples .chip").forEach((c) => c.classList.toggle("active", c === chip));
    startUpload(api(`/api/uploads?sample=${chip.dataset.key}`, { method: "POST" }), chip.textContent);
  });
  $("area").addEventListener("input", () => { $("areaOut").textContent = `${$("area").value}%`; });
  $("go").addEventListener("click", startRun);

  const drop = $("drop");
  $("file").addEventListener("change", () => $("file").files[0] && uploadFile($("file").files[0]));
  ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => e.dataTransfer.files[0] && uploadFile(e.dataTransfer.files[0]));
  setupPlayer();
}

function uploadFile(file) {
  document.querySelectorAll("#samples .chip").forEach((c) => c.classList.remove("active"));
  startUpload(api("/api/uploads", {
    method: "POST", body: file, headers: { "X-Filename": file.name, "Content-Type": "application/octet-stream" },
  }), file.name);
}

function updateButton() {
  $("go").disabled = !(state.upload && state.meta && state.method) || state.polling;
  $("go").textContent = state.meta ? "Stabilize" : state.upload ? "Preparing video…" : "Stabilize";
}

function showProgress(stage, progress, done = false) {
  $("progress").hidden = false;
  $("error").hidden = true;
  const index = STAGES.findIndex(([key]) => key === stage);
  $("stages").innerHTML = STAGES.map(([key, label], i) =>
    `<li class="${i < index || (done && i <= index) ? "done" : i === index ? "active" : ""}">${label}</li>`).join("");
  const overall = done ? 1 : (Math.max(index, 0) + Math.min(progress, 1)) / STAGES.length;
  $("barFill").style.width = `${Math.round(100 * overall)}%`;
}

function showError(message) {
  $("progress").hidden = false;
  $("error").hidden = false;
  $("error").textContent = message;
  state.polling = false;
  updateButton();
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function startUpload(request, name) {
  state.upload = null; state.meta = null; state.runs = {}; state.current = null;
  $("videoInfo").hidden = true;
  $("results").hidden = true; $("empty").hidden = false;
  state.polling = true; updateButton();
  showProgress("prepare", 0);
  try {
    const { upload_id } = await request;
    state.upload = upload_id; updateButton();
    for (;;) {
      const s = await api(`/api/uploads/${upload_id}`);
      if (s.state === "error") throw new Error(s.error);
      if (s.state === "ready") { state.meta = s.meta; state.original = s.original; break; }
      showProgress(s.stage || "prepare", s.progress || 0);
      await sleep(400);
    }
    const m = state.meta;
    $("videoInfo").hidden = false;
    $("videoInfo").innerHTML = `<b>${escapeHtml(name)}</b><br>${m.width}×${m.height} · ${m.fps.toFixed(2)} fps · ${m.frames} frames · ${m.duration_s} s`
      + (m.unreliable_steps ? ` · ${m.unreliable_steps} unreliable steps` : "");
    state.polling = false;
    showProgress("track", 1, true);
    updateButton();
    startRun();
  } catch (error) { showError(error.message); }
}

async function startRun() {
  if (!state.meta) return;
  state.polling = true; updateButton();
  showProgress("smooth", 0);
  try {
    const { run_id } = await api("/api/runs", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ upload_id: state.upload, method: state.method, minimum_area: $("area").value / 100 }),
    });
    for (;;) {
      const s = await api(`/api/runs/${state.upload}/${run_id}`);
      if (s.state === "error") throw new Error(s.error);
      if (s.state === "done") { state.runs[run_id] = s; break; }
      showProgress(s.stage || "smooth", s.progress || 0);
      await sleep(300);
    }
    showProgress("render", 1, true);
    state.polling = false; updateButton();
    showRun(run_id);
  } catch (error) { showError(error.message); }
}

// ---------------------------------------------------------------- results
function showRun(runId) {
  const run = state.runs[runId];
  const r = run.result;
  state.current = runId;
  const time = $("vOriginal").currentTime || 0;
  $("empty").hidden = true; $("results").hidden = false;
  if (!$("vOriginal").src.endsWith(state.original)) $("vOriginal").src = state.original;
  $("vStable").src = run.files.stabilized;
  $("stableCaption").textContent = `Stabilized · ${r.label}`;
  pause();
  [$("vOriginal"), $("vStable")].forEach((v) => v.addEventListener("loadedmetadata", () => { v.currentTime = time; }, { once: true }));

  $("runs").innerHTML = Object.entries(state.runs).map(([id, s]) =>
    `<button class="chip${id === runId ? " active" : ""}" data-run="${id}">${s.result.label}<small>${Math.round(100 * s.result.minimum_area)}%</small></button>`).join("");

  const pct = (v) => `${(100 * v).toFixed(1)}%`;
  $("cards").innerHTML = [
    ["hero", "Shake reduction", pct(r.shake_reduction), `${r.shake_before.toFixed(2)} → ${r.shake_after.toFixed(2)} px/frame²`],
    ["", "Picture kept", pct(r.kept_area), `minimum ${pct(r.minimum_area)}`],
    ["", "Shrunk frames", r.shrunk_frames, r.shrunk_frames ? "correction reduced to fit the crop" : "every correction fit the crop"],
    ["", "Smoothing time", `${(1000 * r.timing_s.smooth).toFixed(0)} ms`, `render ${r.timing_s.render.toFixed(1)} s`],
    ["", "Video", `${state.meta.width}×${state.meta.height}`, `${state.meta.frames} frames · ${state.meta.fps.toFixed(0)} fps`],
  ].map(([cls, k, v, s]) => `<div class="card ${cls}"><div class="k">${k}</div><div class="v">${v}</div><div class="s">${s}</div></div>`).join("");

  drawCharts();
  $("downloads").innerHTML = `
    <a href="${run.files.stabilized}?download=1" download>⬇ Stabilized video</a>
    <a href="${run.files.side_by_side}?download=1" download>⬇ Side-by-side video</a>`;
}

$("runs").addEventListener("click", (e) => { const c = e.target.closest("[data-run]"); if (c) showRun(c.dataset.run); });

const diff = (values) => values.slice(1).map((v, i) => v - values[i]);

function drawCharts() {
  if (!state.current) return;
  const { original, stabilized } = state.runs[state.current].result.series;
  const speed = state.chart === "speed";
  const series = (values) => (speed ? diff(values) : values);
  const unit = speed ? " per frame" : "";
  drawChart("chartX", `Horizontal ${speed ? "motion" : "position"} (px${unit})`, series(original.x), series(stabilized.x));
  drawChart("chartY", `Vertical ${speed ? "motion" : "position"} (px${unit})`, series(original.y), series(stabilized.y));
  drawChart("chartR", `Rotation (°${unit})`, series(original.rotation), series(stabilized.rotation));
  $("chartHint").textContent = speed
    ? "How far the picture center moves between consecutive frames. Shake shows up as a jagged line; a stabilized camera moves smoothly. Click a chart to jump to that moment."
    : "Where the picture center is over time. Intended motion (walking, panning) dominates here; the shake is the small wobble on top. Click a chart to jump to that moment.";
}

document.addEventListener("click", (e) => {
  const button = e.target.closest("#chartTabs button");
  if (!button) return;
  state.chart = button.dataset.chart;
  document.querySelectorAll("#chartTabs button").forEach((b) => b.classList.toggle("active", b === button));
  drawCharts();
});

function drawChart(id, title, original, stable) {
  const width = 1000, height = 120, pad = { l: 46, r: 8, t: 18, b: 6 };
  const all = original.concat(stable);
  let lo = Math.min(...all), hi = Math.max(...all);
  if (hi - lo < 1e-6) { lo -= 1; hi += 1; }
  const margin = (hi - lo) * 0.08; lo -= margin; hi += margin;
  const n = original.length;
  const x = (i) => pad.l + (i / Math.max(n - 1, 1)) * (width - pad.l - pad.r);
  const y = (v) => pad.t + (1 - (v - lo) / (hi - lo)) * (height - pad.t - pad.b);
  const line = (values) => values.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("");
  const ticks = [lo + margin, (lo + hi) / 2, hi - margin];
  $(id).innerHTML = `
    <svg viewBox="0 0 ${width} ${height}" preserveAspectRatio="none">
      <text class="label" x="${pad.l}" y="12">${title}</text>
      ${ticks.map((t) => `<line class="grid" x1="${pad.l}" x2="${width - pad.r}" y1="${y(t)}" y2="${y(t)}"/>
        <text class="label" x="${pad.l - 6}" y="${y(t) + 4}" text-anchor="end">${fmt(t)}</text>`).join("")}
      <path class="orig" d="${line(original)}" vector-effect="non-scaling-stroke"/>
      <path class="stab" d="${line(stable)}" vector-effect="non-scaling-stroke"/>
      <line class="head" x1="${pad.l}" x2="${pad.l}" y1="${pad.t}" y2="${height - pad.b}" vector-effect="non-scaling-stroke"/>
    </svg>`;
  const svg = $(id).querySelector("svg");
  svg.dataset.frames = n;
  svg.addEventListener("click", (e) => {
    const box = svg.getBoundingClientRect();
    const fraction = ((e.clientX - box.left) / box.width * width - pad.l) / (width - pad.l - pad.r);
    pause();
    seek(Math.max(0, Math.min(1, fraction)) * duration());
  });
}

function fmt(v) { return Math.abs(v) >= 10 ? v.toFixed(0) : v.toFixed(Math.abs(v) >= 1 ? 1 : 2); }
function escapeHtml(s) { return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]); }

// ---------------------------------------------------------------- player
const videos = () => [$("vOriginal"), $("vStable")];
const duration = () => $("vOriginal").duration || 0;
const playing = () => !$("vOriginal").paused;

function play() {
  videos().forEach((v) => { v.playbackRate = +$("speed").value; v.play().catch(() => {}); });
  $("play").textContent = "❚❚";
}
function pause() { videos().forEach((v) => v.pause()); $("play").textContent = "▶"; }
function seek(t) { videos().forEach((v) => { v.currentTime = Math.max(0, Math.min(t, (v.duration || t) - 0.001)); }); }
function step(direction) {
  pause();
  const fps = state.meta ? state.meta.fps : 30;
  seek((Math.round($("vOriginal").currentTime * fps) + direction) / fps + 0.001);
}

function setupPlayer() {
  $("play").addEventListener("click", () => (playing() ? pause() : play()));
  $("prev").addEventListener("click", () => step(-1));
  $("next").addEventListener("click", () => step(1));
  $("speed").addEventListener("change", () => videos().forEach((v) => { v.playbackRate = +$("speed").value; }));
  $("seek").addEventListener("input", () => { pause(); seek(duration() * $("seek").value / 1000); });
  $("vOriginal").addEventListener("ended", () => { if ($("loop").checked) { seek(0); play(); } else pause(); });
  document.addEventListener("keydown", (e) => {
    if (["INPUT", "SELECT"].includes(e.target.tagName) && e.target.type !== "range") return;
    if ($("results").hidden) return;
    if (e.code === "Space") { e.preventDefault(); playing() ? pause() : play(); }
    if (e.code === "ArrowLeft") { e.preventDefault(); step(-1); }
    if (e.code === "ArrowRight") { e.preventDefault(); step(1); }
  });
  $("viewTabs").addEventListener("click", (e) => {
    const button = e.target.closest("button");
    if (!button) return;
    document.querySelectorAll("#viewTabs button").forEach((b) => b.classList.toggle("active", b === button));
    $("viewer").className = `viewer ${button.dataset.view}`;
  });
  const viewer = $("viewer");
  let dragging = false;
  const moveWipe = (clientX) => {
    const box = viewer.getBoundingClientRect();
    viewer.style.setProperty("--wipe", `${Math.max(0, Math.min(100, 100 * (clientX - box.left) / box.width))}%`);
  };
  $("wipeHandle").addEventListener("pointerdown", (e) => { dragging = true; e.target.setPointerCapture(e.pointerId); });
  window.addEventListener("pointermove", (e) => { if (dragging) moveWipe(e.clientX); });
  window.addEventListener("pointerup", () => { dragging = false; });
  viewer.addEventListener("click", (e) => { if (viewer.classList.contains("wipe") && e.target.tagName === "VIDEO") moveWipe(e.clientX); });

  const tick = () => {
    const main = $("vOriginal"), other = $("vStable");
    if (main.duration) {
      if (playing() && Math.abs(other.currentTime - main.currentTime) > 0.05) other.currentTime = main.currentTime;
      $("seek").value = Math.round(1000 * main.currentTime / main.duration);
      const fps = state.meta ? state.meta.fps : 30;
      $("clock").textContent = `${main.currentTime.toFixed(2)} s · frame ${Math.round(main.currentTime * fps)}`;
      const fraction = main.currentTime / main.duration;
      document.querySelectorAll(".chart svg").forEach((svg) => {
        const head = svg.querySelector(".head");
        const xPos = 46 + fraction * (1000 - 46 - 8);
        head.setAttribute("x1", xPos); head.setAttribute("x2", xPos);
      });
    }
    requestAnimationFrame(tick);
  };
  tick();
}

init().catch((error) => showError(error.message));
