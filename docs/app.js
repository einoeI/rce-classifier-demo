// RCE Live Demo - browser-only build for GitHub Pages.
// All algorithm logic comes from rce.js; this file just renders state and
// reacts to UI events. No server, no fetch.
import { RCEClassifier, DEMOS } from "./rce.js";

const COLORS = {
  classes: ["#e63946", "#4cc9f0", "#80ed99"], // A, B, C
  proto_fill: [
    "rgba(230,57,70,0.18)",
    "rgba(76,201,240,0.18)",
    "rgba(128,237,153,0.20)",
  ],
  accent: "#ffd166",
  test: "#22d3ee",
};

const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

// ---------------------------------------------------------------------------
// State - lives entirely in the browser.
// ---------------------------------------------------------------------------
const state = {
  lambda0: 0.18,
  epsilon: 0.005,
  lambdaMin: 1e-3,
  maxEpochs: 100,
  viewport: { xmin: 0.0, xmax: 1.0, ymin: 0.0, ymax: 1.0 },
  X: [],
  y: [],
  classifier: null,
  iterator: null,
  lastEvent: null,
  lastTest: null,
  mode: "add",
  currentClass: 0,
};

function makeClassifier() {
  return new RCEClassifier({
    lambda0: state.lambda0,
    epsilon: state.epsilon,
    lambdaMin: state.lambdaMin,
    maxEpochs: state.maxEpochs,
  });
}

function resetClassifier() {
  state.classifier = makeClassifier();
  state.iterator = null;
  state.lastEvent = null;
}
state.classifier = makeClassifier();

// ---------------------------------------------------------------------------
// Geometry
// ---------------------------------------------------------------------------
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
  ctx.fillText(
    viewport.xmin.toFixed(2),
    proj.offsetX + 2,
    proj.offsetY + proj.height - 2
  );
  ctx.fillText(
    viewport.xmax.toFixed(2),
    proj.offsetX + proj.width - 28,
    proj.offsetY + proj.height - 2
  );
  ctx.fillText(viewport.ymax.toFixed(2), proj.offsetX + 2, proj.offsetY + 11);
  ctx.fillText(
    viewport.ymin.toFixed(2),
    proj.offsetX + 2,
    proj.offsetY + proj.height - 14
  );
}

// ---------------------------------------------------------------------------
// Render
// ---------------------------------------------------------------------------
function render() {
  clearCanvas();
  const proj = projection(state.viewport);
  drawAxes(proj, state.viewport);

  const c = state.classifier;
  // Hyperspheres
  c.prototypes.forEach((p, i) => {
    const cls = c.classes[i];
    const r_canvas = c.radii[i] * proj.scale;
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

  // Last-event highlight
  if (state.lastEvent) {
    const affected = (state.lastEvent.actions || [])
      .filter((a) => a.prototype_index !== undefined && a.prototype_index !== null)
      .map((a) => a.prototype_index);
    affected.forEach((idx) => {
      const p = c.prototypes[idx];
      if (!p) return;
      const r_canvas = c.radii[idx] * proj.scale;
      const { px, py } = proj.toCanvas(p[0], p[1]);
      ctx.strokeStyle = COLORS.accent;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(px, py, r_canvas + 4, 0, Math.PI * 2);
      ctx.stroke();
    });
    if (state.lastEvent.x && affected.length > 0) {
      const sample = proj.toCanvas(state.lastEvent.x[0], state.lastEvent.x[1]);
      affected.forEach((idx) => {
        const p = c.prototypes[idx];
        if (!p) return;
        const t = proj.toCanvas(p[0], p[1]);
        ctx.strokeStyle = COLORS.accent;
        ctx.setLineDash([6, 4]);
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        ctx.moveTo(sample.px, sample.py);
        ctx.lineTo(t.px, t.py);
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

  // Prototype centres
  c.prototypes.forEach((p, i) => {
    const cls = c.classes[i];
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

  // Just-processed sample (yellow ring)
  if (
    state.lastEvent &&
    state.lastEvent.x &&
    state.lastEvent.y !== null &&
    state.lastEvent.y !== undefined
  ) {
    const { px, py } = proj.toCanvas(state.lastEvent.x[0], state.lastEvent.x[1]);
    ctx.strokeStyle = COLORS.accent;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(px, py, 9, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Test point
  if (state.lastTest) {
    const { px, py } = proj.toCanvas(state.lastTest.x[0], state.lastTest.x[1]);
    ctx.strokeStyle = COLORS.test;
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(px - 8, py - 8);
    ctx.lineTo(px + 8, py + 8);
    ctx.moveTo(px - 8, py + 8);
    ctx.lineTo(px + 8, py - 8);
    ctx.stroke();
    (state.lastTest.firing || []).forEach((idx) => {
      const p = c.prototypes[idx];
      if (!p) return;
      const r_canvas = c.radii[idx] * proj.scale;
      const center = proj.toCanvas(p[0], p[1]);
      ctx.strokeStyle = COLORS.test;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(center.px, center.py, r_canvas + 2, 0, Math.PI * 2);
      ctx.stroke();
    });
  }
}

// ---------------------------------------------------------------------------
// Sidebar / banner
// ---------------------------------------------------------------------------
function setBanner(kind, message) {
  const banner = document.getElementById("banner");
  banner.className = `banner ${kind}`;
  banner.textContent = message;
}

function refreshSidebar() {
  const c = state.classifier;
  document.getElementById("statProtos").textContent = c.prototypes.length;
  document.getElementById("statPoints").textContent = state.X.length;
  document.getElementById("statEpochs").textContent = c.nEpochs;
  document.getElementById("statCommits").textContent = c.nCommits;
  document.getElementById("statShrinks").textContent = c.nShrinks;
  document.getElementById("statStatus").textContent =
    state.iterator ? "stepping" : c.prototypes.length > 0 ? "trained" : "idle";
}

function describeEvent(ev) {
  const line = document.getElementById("eventLine");
  if (!ev) {
    line.innerHTML = `<span class="noop">(idle - press Step or Run all)</span>`;
    return;
  }
  if (ev.converged) {
    line.innerHTML = `<span class="converged">CONVERGED</span> after ${ev.n_epochs} epoch${
      ev.n_epochs === 1 ? "" : "s"
    } - ${ev.prototypes.length} prototype${
      ev.prototypes.length === 1 ? "" : "s"
    }, ${ev.n_commits} commits, ${ev.n_shrinks} shrinks.`;
    return;
  }
  if (ev.actions && ev.actions[0] && ev.actions[0].action === "max_epochs") {
    line.innerHTML = `<span class="shrink">Max epochs reached</span> - ${ev.prototypes.length} prototypes.`;
    return;
  }
  const tag = `<span class="epoch">epoch ${ev.epoch}, sample ${ev.sample_index} (class ${ev.y})</span><br>`;
  const parts = (ev.actions || []).map((a) => {
    if (a.action === "noop") return `<span class="noop">noop (already covered)</span>`;
    if (a.action === "shrink")
      return `<span class="shrink">SHRINK p${a.prototype_index}</span> &nbsp; old=${a.old_radius.toFixed(
        3
      )} -> new=${a.new_radius.toFixed(3)} &nbsp; (d=${a.distance.toFixed(3)})`;
    if (a.action === "commit") {
      const dStr = a.distance !== null ? `, nearest enemy d=${a.distance.toFixed(3)}` : "";
      return `<span class="commit">COMMIT p${a.prototype_index}</span> at (${ev.x[0].toFixed(
        2
      )}, ${ev.x[1].toFixed(2)}), &lambda;=${a.new_radius.toFixed(3)}${dStr}`;
    }
    return `<span class="noop">${a.action}</span>`;
  });
  line.innerHTML = tag + parts.join("<br>");
}

// ---------------------------------------------------------------------------
// Actions (replace the old fetch handlers)
// ---------------------------------------------------------------------------
function applyConfigUI() {
  const lambda0 = parseFloat(document.getElementById("lambda0").value);
  const epsilon = parseFloat(document.getElementById("epsilon").value);
  state.lambda0 = lambda0;
  state.epsilon = epsilon;
  resetClassifier();
  state.lastTest = null;
  describeEvent(null);
  refreshSidebar();
  render();
}

function loadDemo() {
  const name = document.getElementById("demoSelect").value;
  const demo = DEMOS[name]();
  state.X = demo.X.map((p) => p.slice());
  state.y = demo.y.slice();
  state.viewport = demo.viewport;
  state.lambda0 = demo.lambda0;
  state.epsilon = demo.epsilon;
  syncSliders();
  resetClassifier();
  state.lastTest = null;
  describeEvent(null);
  setBanner("idle", "Demo loaded - press Step or Run all to train.");
  refreshSidebar();
  render();
}

function syncSliders() {
  const l0 = document.getElementById("lambda0");
  const eps = document.getElementById("epsilon");
  // Allow sliders to reach the demo's lambda0 even if outside the default range.
  if (state.lambda0 > parseFloat(l0.max)) l0.max = state.lambda0.toFixed(2);
  if (state.lambda0 < parseFloat(l0.min)) l0.min = state.lambda0.toFixed(2);
  l0.value = state.lambda0;
  document.getElementById("lambda0V").textContent = state.lambda0.toFixed(2);
  if (state.epsilon > parseFloat(eps.max)) eps.max = state.epsilon.toFixed(3);
  eps.value = state.epsilon;
  document.getElementById("epsilonV").textContent = state.epsilon.toFixed(3);
}

function stepOnce() {
  if (!state.X.length) {
    setBanner("unknown", "No training data - click the canvas or load a demo.");
    return;
  }
  if (!state.iterator) {
    resetClassifier();
    state.iterator = state.classifier.trainIter(state.X, state.y);
  }
  const next = state.iterator.next();
  if (next.done) {
    state.iterator = null;
    refreshSidebar();
    render();
    return;
  }
  state.lastEvent = next.value;
  describeEvent(next.value);
  if (next.value.converged) state.iterator = null;
  refreshSidebar();
  render();
}

function runAll() {
  if (!state.X.length) {
    setBanner("unknown", "No training data - click the canvas or load a demo.");
    return;
  }
  resetClassifier();
  const events = [...state.classifier.trainIter(state.X, state.y)];
  state.iterator = null;
  const total = events.length;
  const interval = Math.max(40, Math.min(120, 6000 / Math.max(1, total)));
  let i = 0;
  function tick() {
    if (i >= total) {
      refreshSidebar();
      render();
      return;
    }
    const ev = events[i++];
    state.lastEvent = ev;
    describeEvent(ev);
    refreshSidebar();
    render();
    setTimeout(tick, interval);
  }
  tick();
}

function resetTraining() {
  resetClassifier();
  state.lastTest = null;
  describeEvent(null);
  setBanner("idle", "Training reset. Data kept. Press Step or Run all.");
  refreshSidebar();
  render();
}

function clearAll() {
  state.X = [];
  state.y = [];
  resetClassifier();
  state.lastTest = null;
  describeEvent(null);
  setBanner("idle", "Cleared. Click the canvas to add points or load a demo.");
  refreshSidebar();
  render();
}

function predictAt(x, y) {
  const res = state.classifier.predictOneWithDetails([x, y]);
  state.lastTest = { x: [x, y], ...res };
  if (res.status === "identified") {
    const cls = ["A", "B", "C"][res.label] || `class ${res.label}`;
    setBanner(
      "identified",
      `IDENTIFIED as class ${cls} - ${res.firing.length} prototype(s) firing.`
    );
  } else if (res.status === "uncertain") {
    setBanner(
      "uncertain",
      `UNCERTAIN - ${res.firing.length} prototypes firing across multiple classes.`
    );
  } else {
    setBanner("unknown", `UNKNOWN - no prototype fires this point.`);
  }
  render();
}

// ---------------------------------------------------------------------------
// UI wiring
// ---------------------------------------------------------------------------
document.querySelectorAll("#classButtons button").forEach((btn) => {
  btn.addEventListener("click", () => {
    document
      .querySelectorAll("#classButtons button")
      .forEach((b) => b.classList.remove("on"));
    btn.classList.add("on");
    state.currentClass = parseInt(btn.dataset.cls, 10);
  });
});

document.getElementById("modeAdd").addEventListener("click", () => {
  state.mode = "add";
  document.getElementById("modeAdd").classList.add("on");
  document.getElementById("modeTest").classList.remove("on");
});
document.getElementById("modeTest").addEventListener("click", () => {
  state.mode = "test";
  document.getElementById("modeTest").classList.add("on");
  document.getElementById("modeAdd").classList.remove("on");
});

document.getElementById("lambda0").addEventListener("input", (e) => {
  document.getElementById("lambda0V").textContent = parseFloat(e.target.value).toFixed(2);
});
document.getElementById("lambda0").addEventListener("change", applyConfigUI);
document.getElementById("epsilon").addEventListener("input", (e) => {
  document.getElementById("epsilonV").textContent = parseFloat(e.target.value).toFixed(3);
});
document.getElementById("epsilon").addEventListener("change", applyConfigUI);

document.getElementById("loadDemo").addEventListener("click", loadDemo);
document.getElementById("step").addEventListener("click", stepOnce);
document.getElementById("runAll").addEventListener("click", runAll);
document.getElementById("resetTraining").addEventListener("click", resetTraining);
document.getElementById("clearAll").addEventListener("click", clearAll);

canvas.addEventListener("click", (ev) => {
  const rect = canvas.getBoundingClientRect();
  const px = ev.clientX - rect.left;
  const py = ev.clientY - rect.top;
  const proj = projection(state.viewport);
  const { x, y } = proj.fromCanvas(px, py);
  if (state.mode === "add") {
    state.X.push([x, y]);
    state.y.push(state.currentClass);
    resetClassifier();
    state.lastTest = null;
    describeEvent(null);
    setBanner("idle", "Added training point. Press Step or Run all to retrain.");
    refreshSidebar();
    render();
  } else {
    if (!state.classifier.prototypes.length) {
      setBanner("unknown", "No prototypes yet - train first (Step / Run all).");
      return;
    }
    predictAt(x, y);
  }
});

// Bootstrap
syncSliders();
refreshSidebar();
render();
