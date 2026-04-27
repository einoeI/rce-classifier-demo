// RCE Live Demo - thin client for the Flask backend.
// All algorithmic decisions live in Python; this file only renders state and
// sends user actions to /api/*.

const COLORS = {
  classes: ["#e63946", "#4cc9f0", "#80ed99"], // A, B, C
  proto_fill: ["rgba(230,57,70,0.18)", "rgba(76,201,240,0.18)", "rgba(128,237,153,0.20)"],
  accent: "#ffd166",
  test: "#22d3ee",
};

const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

// ----- Local UI state ------------------------------------------------------
let state = null;          // last server state
let mode = "add";          // "add" | "test"
let currentClass = 0;      // 0..2
let lastEvent = null;      // for highlighting affected prototype
let lastTest = null;       // {x, label, status, firing}

// ----- Helpers -------------------------------------------------------------
async function api(path, body) {
  const opts = { method: body !== undefined ? "POST" : "GET" };
  if (body !== undefined) {
    opts.headers = { "Content-Type": "application/json" };
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(path, opts);
  return res.json();
}

function projection(viewport) {
  const w = viewport.xmax - viewport.xmin;
  const h = viewport.ymax - viewport.ymin;
  const scale = Math.min(canvas.width / w, canvas.height / h) * 0.95;
  const offsetX = (canvas.width - scale * w) / 2;
  const offsetY = (canvas.height - scale * h) / 2;
  return {
    toCanvas: (x, y) => ({
      px: offsetX + (x - viewport.xmin) * scale,
      py: offsetY + (viewport.ymax - y) * scale,
    }),
    fromCanvas: (px, py) => ({
      x: viewport.xmin + (px - offsetX) / scale,
      y: viewport.ymax - (py - offsetY) / scale,
    }),
    scale,
    offsetX,
    offsetY,
    width: scale * w,
    height: scale * h,
  };
}

function clearCanvas() {
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
}

function drawAxes(proj, viewport) {
  ctx.strokeStyle = "#e3e8ef";
  ctx.lineWidth = 1;
  ctx.strokeRect(proj.offsetX, proj.offsetY, proj.width, proj.height);
  ctx.fillStyle = "#9aa3b2";
  ctx.font = "11px ui-monospace, monospace";
  ctx.fillText(viewport.xmin.toFixed(2), proj.offsetX + 2, proj.offsetY + proj.height - 2);
  ctx.fillText(viewport.xmax.toFixed(2),
               proj.offsetX + proj.width - 28, proj.offsetY + proj.height - 2);
  ctx.fillText(viewport.ymax.toFixed(2), proj.offsetX + 2, proj.offsetY + 11);
  ctx.fillText(viewport.ymin.toFixed(2), proj.offsetX + 2, proj.offsetY + proj.height - 14);
}

// ----- Rendering -----------------------------------------------------------
function render() {
  clearCanvas();
  if (!state) return;
  const proj = projection(state.viewport);
  drawAxes(proj, state.viewport);

  // Hyperspheres (translucent fills) - draw first so points sit on top.
  state.prototypes.forEach((p, i) => {
    const cls = state.classes[i];
    const r_world = state.radii[i];
    const r_canvas = r_world * proj.scale;
    const { px, py } = proj.toCanvas(p[0], p[1]);
    ctx.fillStyle = COLORS.proto_fill[cls % 3];
    ctx.beginPath();
    ctx.arc(px, py, r_canvas, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = COLORS.classes[cls % 3];
    ctx.lineWidth = 1.4;
    ctx.setLineDash([4, 3]);
    ctx.stroke();
    ctx.setLineDash([]);
  });

  // Last-event highlight (yellow ring) and dashed link to the offending sample
  if (lastEvent) {
    const affected = (lastEvent.actions || [])
      .filter(a => a.prototype_index !== undefined && a.prototype_index !== null)
      .map(a => a.prototype_index);
    affected.forEach(idx => {
      const p = state.prototypes[idx];
      if (!p) return;
      const r_canvas = state.radii[idx] * proj.scale;
      const { px, py } = proj.toCanvas(p[0], p[1]);
      ctx.strokeStyle = COLORS.accent;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(px, py, r_canvas + 4, 0, Math.PI * 2);
      ctx.stroke();
    });
    if (lastEvent.x && affected.length > 0) {
      const sample = proj.toCanvas(lastEvent.x[0], lastEvent.x[1]);
      affected.forEach(idx => {
        const p = state.prototypes[idx];
        if (!p) return;
        const target = proj.toCanvas(p[0], p[1]);
        ctx.strokeStyle = COLORS.accent;
        ctx.setLineDash([6, 4]);
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(sample.px, sample.py);
        ctx.lineTo(target.px, target.py);
        ctx.stroke();
        ctx.setLineDash([]);
      });
    }
  }

  // Training points
  state.X.forEach((pt, i) => {
    const cls = state.y[i];
    const { px, py } = proj.toCanvas(pt[0], pt[1]);
    ctx.fillStyle = COLORS.classes[cls % 3];
    ctx.strokeStyle = "#1a2236";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(px, py, 5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  });

  // Prototype centers (+)
  state.prototypes.forEach((p, i) => {
    const cls = state.classes[i];
    const { px, py } = proj.toCanvas(p[0], p[1]);
    ctx.strokeStyle = COLORS.classes[cls % 3];
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(px - 7, py);
    ctx.lineTo(px + 7, py);
    ctx.moveTo(px, py - 7);
    ctx.lineTo(px, py + 7);
    ctx.stroke();
  });

  // Just-processed sample (in step trace)
  if (lastEvent && lastEvent.x && lastEvent.y !== null && lastEvent.y !== undefined) {
    const { px, py } = proj.toCanvas(lastEvent.x[0], lastEvent.x[1]);
    ctx.strokeStyle = COLORS.accent;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(px, py, 9, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Test point + firing-prototype outlines
  if (lastTest) {
    const { px, py } = proj.toCanvas(lastTest.x[0], lastTest.x[1]);
    ctx.strokeStyle = COLORS.test;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(px - 8, py - 8);
    ctx.lineTo(px + 8, py + 8);
    ctx.moveTo(px - 8, py + 8);
    ctx.lineTo(px + 8, py - 8);
    ctx.stroke();
    (lastTest.firing || []).forEach(idx => {
      const p = state.prototypes[idx];
      if (!p) return;
      const r_canvas = state.radii[idx] * proj.scale;
      const center = proj.toCanvas(p[0], p[1]);
      ctx.strokeStyle = COLORS.test;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(center.px, center.py, r_canvas + 2, 0, Math.PI * 2);
      ctx.stroke();
    });
  }
}

// ----- Stats / event UI ----------------------------------------------------
function setBanner(kind, message) {
  const banner = document.getElementById("banner");
  banner.className = `banner ${kind}`;
  banner.textContent = message;
}

function refreshSidebar() {
  document.getElementById("statProtos").textContent = state ? state.prototypes.length : 0;
  document.getElementById("statPoints").textContent = state ? state.X.length : 0;
  document.getElementById("statEpochs").textContent = state ? state.n_epochs : 0;
  document.getElementById("statCommits").textContent = state ? state.n_commits : 0;
  document.getElementById("statShrinks").textContent = state ? state.n_shrinks : 0;
  document.getElementById("statStatus").textContent =
      state && state.stepping ? "stepping" : (state && state.prototypes.length > 0 ? "trained" : "idle");
}

function describeEvent(ev) {
  const line = document.getElementById("eventLine");
  if (!ev) {
    line.innerHTML = `<span class="noop">(idle - press Step or Run all)</span>`;
    return;
  }
  if (ev.converged) {
    line.innerHTML = `<span class="converged">CONVERGED</span> after ${ev.n_epochs} epoch${ev.n_epochs === 1 ? "" : "s"} - ${ev.prototypes.length} prototype${ev.prototypes.length === 1 ? "" : "s"}, ${ev.n_commits} commits, ${ev.n_shrinks} shrinks.`;
    return;
  }
  if (ev.actions && ev.actions[0] && ev.actions[0].action === "max_epochs") {
    line.innerHTML = `<span class="shrink">Max epochs reached</span> - ${ev.prototypes.length} prototypes.`;
    return;
  }
  const tag = `<span class="epoch">epoch ${ev.epoch}, sample ${ev.sample_index} (class ${ev.y})</span><br>`;
  const parts = (ev.actions || []).map(a => {
    if (a.action === "noop") return `<span class="noop">noop (already covered)</span>`;
    if (a.action === "shrink") return `<span class="shrink">SHRINK p${a.prototype_index}</span> &nbsp; old=${a.old_radius.toFixed(3)} -> new=${a.new_radius.toFixed(3)} &nbsp; (d=${a.distance.toFixed(3)})`;
    if (a.action === "commit") {
      const dStr = a.distance !== null ? `, nearest enemy d=${a.distance.toFixed(3)}` : "";
      return `<span class="commit">COMMIT p${a.prototype_index}</span> at (${ev.x[0].toFixed(2)}, ${ev.x[1].toFixed(2)}), &lambda;=${a.new_radius.toFixed(3)}${dStr}`;
    }
    return `<span class="noop">${a.action}</span>`;
  });
  line.innerHTML = tag + parts.join("<br>");
}

// ----- Server interactions -------------------------------------------------
async function refreshState() {
  state = await api("/api/state");
  document.getElementById("lambda0").value = state.lambda0;
  document.getElementById("lambda0V").textContent = state.lambda0.toFixed(2);
  document.getElementById("epsilon").value = state.epsilon;
  document.getElementById("epsilonV").textContent = state.epsilon.toFixed(3);
  refreshSidebar();
  render();
}

async function applyConfig() {
  const lambda0 = parseFloat(document.getElementById("lambda0").value);
  const epsilon = parseFloat(document.getElementById("epsilon").value);
  state = await api("/api/config", { lambda0, epsilon });
  lastEvent = null;
  describeEvent(null);
  refreshSidebar();
  render();
}

async function loadDemo() {
  const name = document.getElementById("demoSelect").value;
  state = await api("/api/load_demo", { name });
  lastEvent = null;
  lastTest = null;
  describeEvent(null);
  setBanner("idle", "Demo loaded - press Step or Run all to train.");
  refreshSidebar();
  render();
}

async function stepOnce() {
  if (!state.stepping) {
    const init = await api("/api/step_init", {});
    if (init.error) { alert(init.error); return; }
    state = init;
  }
  const res = await api("/api/step", {});
  if (res.error) { alert(res.error); return; }
  state = res.state;
  lastEvent = res.event;
  describeEvent(res.event);
  refreshSidebar();
  render();
}

async function runAll() {
  const res = await api("/api/run", {});
  if (res.error) { alert(res.error); return; }
  // Animate events at ~70ms each, capped to ~6 seconds total.
  const events = res.events || [];
  const total = events.length;
  const interval = Math.max(40, Math.min(120, 6000 / Math.max(1, total)));
  let i = 0;
  function tick() {
    if (i >= total) {
      state = res.state;
      refreshSidebar();
      render();
      return;
    }
    const ev = events[i++];
    state = {
      ...state,
      prototypes: ev.prototypes,
      radii: ev.radii,
      classes: ev.classes,
      n_epochs: ev.n_epochs,
      n_commits: ev.n_commits,
      n_shrinks: ev.n_shrinks,
      stepping: false,
    };
    lastEvent = ev;
    describeEvent(ev);
    refreshSidebar();
    render();
    setTimeout(tick, interval);
  }
  tick();
}

async function resetTraining() {
  await applyConfig();
  setBanner("idle", "Training reset. Data kept. Press Step or Run all.");
}

async function clearAll() {
  state = await api("/api/clear", {});
  lastEvent = null;
  lastTest = null;
  describeEvent(null);
  setBanner("idle", "Cleared. Click the canvas to add points or load a demo.");
  refreshSidebar();
  render();
}

async function predictAt(x, y) {
  const res = await api("/api/predict", { x: [x, y] });
  lastTest = { x: [x, y], ...res };
  if (res.status === "identified") {
    const cls = ["A", "B", "C"][res.label] || `class ${res.label}`;
    setBanner("identified", `IDENTIFIED as class ${cls} - ${res.firing.length} prototype(s) firing.`);
  } else if (res.status === "uncertain") {
    setBanner("uncertain", `UNCERTAIN - ${res.firing.length} prototypes firing across multiple classes.`);
  } else {
    setBanner("unknown", `UNKNOWN - no prototype fires this point.`);
  }
  render();
}

// ----- UI wiring -----------------------------------------------------------
document.querySelectorAll("#classButtons button").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#classButtons button").forEach(b => b.classList.remove("on"));
    btn.classList.add("on");
    currentClass = parseInt(btn.dataset.cls, 10);
  });
});

document.getElementById("modeAdd").addEventListener("click", () => {
  mode = "add";
  document.getElementById("modeAdd").classList.add("on");
  document.getElementById("modeTest").classList.remove("on");
});
document.getElementById("modeTest").addEventListener("click", () => {
  mode = "test";
  document.getElementById("modeTest").classList.add("on");
  document.getElementById("modeAdd").classList.remove("on");
});

document.getElementById("lambda0").addEventListener("input", e => {
  document.getElementById("lambda0V").textContent = parseFloat(e.target.value).toFixed(2);
});
document.getElementById("lambda0").addEventListener("change", applyConfig);
document.getElementById("epsilon").addEventListener("input", e => {
  document.getElementById("epsilonV").textContent = parseFloat(e.target.value).toFixed(3);
});
document.getElementById("epsilon").addEventListener("change", applyConfig);

document.getElementById("loadDemo").addEventListener("click", loadDemo);
document.getElementById("step").addEventListener("click", stepOnce);
document.getElementById("runAll").addEventListener("click", runAll);
document.getElementById("resetTraining").addEventListener("click", resetTraining);
document.getElementById("clearAll").addEventListener("click", clearAll);

canvas.addEventListener("click", async (ev) => {
  const rect = canvas.getBoundingClientRect();
  const px = ev.clientX - rect.left;
  const py = ev.clientY - rect.top;
  const proj = projection(state.viewport);
  const { x, y } = proj.fromCanvas(px, py);
  if (mode === "add") {
    state = await api("/api/add_point", { x: [x, y], y: currentClass });
    lastEvent = null;
    lastTest = null;
    describeEvent(null);
    setBanner("idle", "Added training point. Press Step or Run all to retrain.");
    refreshSidebar();
    render();
  } else {
    if (!state.prototypes.length) {
      setBanner("unknown", "No prototypes yet - train first (Step / Run all).");
      return;
    }
    await predictAt(x, y);
  }
});

// Bootstrap
refreshState();
