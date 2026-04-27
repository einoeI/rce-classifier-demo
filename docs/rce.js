// Restricted Coulomb Energy (RCE) classifier - textbook variant.
// JavaScript port of rce.py (Reilly, Cooper & Elbaum 1982; Hudak 1992 eq. 7).
//
// Three training rules per (x, c):
//   Rule 1 (already covered): exists p_j of class c with ||x - p_j|| < lambda_j -> noop.
//   Rule 2 (wrong-class hit) : for each p_w with class != c and ||x - p_w|| < lambda_w,
//                              shrink lambda_w := max(lambda_min, ||x - p_w|| - epsilon).
//   Rule 3 (uncovered)       : if no same-class prototype covers x, COMMIT new prototype
//                              p_new = x with lambda_new = min(lambda_0, min_w ||x - p_w||).
//
// Inference outcomes:
//   Identified : firing prototypes all share one class -> that class.
//   Uncertain  : firing prototypes span >= 2 classes -> uncertainLabel.
//   Unknown    : no prototype fires -> unknownLabel.

export class RCEClassifier {
  constructor({
    lambda0 = 1.5,
    epsilon = 1e-3,
    lambdaMin = 1e-3,
    maxEpochs = 100,
    unknownLabel = -1,
    uncertainLabel = -2,
  } = {}) {
    this.lambda0 = lambda0;
    this.epsilon = epsilon;
    this.lambdaMin = lambdaMin;
    this.maxEpochs = maxEpochs;
    this.unknownLabel = unknownLabel;
    this.uncertainLabel = uncertainLabel;
    this._reset();
  }

  _reset() {
    this.prototypes = [];
    this.radii = [];
    this.classes = [];
    this.nEpochs = 0;
    this.nCommits = 0;
    this.nShrinks = 0;
  }

  static distance(a, b) {
    let s = 0;
    for (let i = 0; i < a.length; i++) {
      const d = a[i] - b[i];
      s += d * d;
    }
    return Math.sqrt(s);
  }

  _snapshot() {
    return {
      prototypes: this.prototypes.map((p) => p.slice()),
      radii: this.radii.slice(),
      classes: this.classes.slice(),
      n_epochs: this.nEpochs,
      n_commits: this.nCommits,
      n_shrinks: this.nShrinks,
    };
  }

  _step(x, c) {
    const actions = [];

    if (this.prototypes.length === 0) {
      this.prototypes.push(x.slice());
      this.radii.push(this.lambda0);
      this.classes.push(c);
      this.nCommits += 1;
      actions.push({
        action: "commit",
        prototype_index: 0,
        new_radius: this.lambda0,
        old_radius: null,
        distance: null,
      });
      return actions;
    }

    const d = this.prototypes.map((p) => RCEClassifier.distance(x, p));
    const firing = d.map((di, i) => di < this.radii[i]);
    const sameClass = this.classes.map((cj) => cj === c);
    const otherFiring = firing.map((f, i) => f && !sameClass[i]);

    // Rule 2 - shrink wrong-class firing prototypes. The `newR >= oldR` guard
    // is the same convergence fix as in rce.py: duplicate-coordinate samples
    // can repeatedly "fire" a prototype already at lambda_min without actually
    // changing its radius, so we skip those non-shrinks to avoid spurious
    // "change" counts that prevent epoch convergence.
    for (let j = 0; j < this.prototypes.length; j++) {
      if (!otherFiring[j]) continue;
      const oldR = this.radii[j];
      const newR = Math.max(this.lambdaMin, d[j] - this.epsilon);
      if (newR >= oldR) continue;
      this.radii[j] = newR;
      this.nShrinks += 1;
      actions.push({
        action: "shrink",
        prototype_index: j,
        old_radius: oldR,
        new_radius: newR,
        distance: d[j],
      });
    }

    // Rule 1 - already covered by a same-class prototype.
    const sameFiring = firing.map((f, i) => f && sameClass[i]);
    if (sameFiring.some((v) => v)) return actions;

    // Rule 3 - COMMIT new prototype.
    let dNearestOther = null;
    let dMin = Infinity;
    for (let i = 0; i < this.prototypes.length; i++) {
      if (d[i] < dMin) dMin = d[i];
      if (sameClass[i]) continue;
      if (dNearestOther === null || d[i] < dNearestOther) dNearestOther = d[i];
    }
    let newRadius =
      dNearestOther !== null ? Math.min(this.lambda0, dNearestOther) : this.lambda0;
    newRadius = Math.max(this.lambdaMin, newRadius);
    const newIdx = this.prototypes.length;
    this.prototypes.push(x.slice());
    this.radii.push(newRadius);
    this.classes.push(c);
    this.nCommits += 1;
    actions.push({
      action: "commit",
      prototype_index: newIdx,
      new_radius: newRadius,
      old_radius: null,
      distance: dMin,
    });
    return actions;
  }

  *trainIter(X, y) {
    if (X.length !== y.length)
      throw new Error("X and y must have the same length");
    this._reset();
    const order = X.map((_, i) => i); // shuffle=False semantics for reproducibility
    for (let epoch = 1; epoch <= this.maxEpochs; epoch++) {
      this.nEpochs = epoch;
      let epochChanges = 0;
      for (const sampleIndex of order) {
        const x = X[sampleIndex];
        const c = y[sampleIndex];
        const actions = this._step(x, c);
        const nonNoop = actions.filter((a) => a.action !== "noop");
        epochChanges += nonNoop.length;
        yield {
          epoch,
          sample_index: sampleIndex,
          x: x.slice(),
          y: c,
          actions: actions.length ? actions : [{ action: "noop" }],
          converged: false,
          ...this._snapshot(),
        };
      }
      if (epochChanges === 0) {
        yield {
          epoch,
          sample_index: -1,
          x: null,
          y: null,
          actions: [{ action: "converged" }],
          converged: true,
          ...this._snapshot(),
        };
        return;
      }
    }
    yield {
      epoch: this.nEpochs,
      sample_index: -1,
      x: null,
      y: null,
      actions: [{ action: "max_epochs" }],
      converged: false,
      ...this._snapshot(),
    };
  }

  fit(X, y) {
    // eslint-disable-next-line no-unused-vars
    for (const _ of this.trainIter(X, y)) {
      // drain the generator
    }
    return this;
  }

  predictOneWithDetails(x) {
    const out = {
      label: this.unknownLabel,
      status: "unknown",
      firing: [],
      distances: [],
    };
    if (this.prototypes.length === 0) return out;
    const d = this.prototypes.map((p) => RCEClassifier.distance(x, p));
    const firing = d.map((di, i) => di < this.radii[i]);
    out.distances = d;
    out.firing = firing
      .map((f, i) => (f ? i : -1))
      .filter((i) => i >= 0);
    if (!firing.some((f) => f)) return out;
    const firingClasses = firing
      .map((f, i) => (f ? this.classes[i] : null))
      .filter((c) => c !== null);
    const unique = [...new Set(firingClasses)];
    if (unique.length === 1) {
      out.label = unique[0];
      out.status = "identified";
    } else {
      out.label = this.uncertainLabel;
      out.status = "uncertain";
    }
    return out;
  }
}

// ---------------------------------------------------------------------------
// Demo presets - identical to server.py DEMOS, with random points pre-baked
// so the output is reproducible without a seeded RNG.
// ---------------------------------------------------------------------------

// Mulberry32 PRNG + Box-Muller. Matches Python's *behaviour* (Gaussian blobs
// with a given mean and scale) but not its exact random sequence.
function mulberry32(seed) {
  return function () {
    let t = (seed += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussian(rng) {
  const u = 1 - rng();
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function clip(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function sampleBlob({ rng, cx, cy, scale, count, klass, lo = 0.02, hi = 0.98 }) {
  const X = [];
  const y = [];
  for (let i = 0; i < count; i++) {
    X.push([
      clip(cx + scale * gaussian(rng), lo, hi),
      clip(cy + scale * gaussian(rng), lo, hi),
    ]);
    y.push(klass);
  }
  return { X, y };
}

export const DEMOS = {
  two_blobs: () => {
    const rng = mulberry32(7);
    const a = sampleBlob({ rng, cx: 0.25, cy: 0.5, scale: 0.07, count: 15, klass: 0 });
    const b = sampleBlob({ rng, cx: 0.75, cy: 0.5, scale: 0.07, count: 15, klass: 1 });
    return {
      X: a.X.concat(b.X),
      y: a.y.concat(b.y),
      viewport: { xmin: 0, xmax: 1, ymin: 0, ymax: 1 },
      lambda0: 0.2,
      epsilon: 0.005,
    };
  },
  three_classes: () => {
    const rng = mulberry32(13);
    const a = sampleBlob({ rng, cx: 0.25, cy: 0.30, scale: 0.09, count: 12, klass: 0 });
    const b = sampleBlob({ rng, cx: 0.75, cy: 0.30, scale: 0.09, count: 12, klass: 1 });
    const c = sampleBlob({ rng, cx: 0.50, cy: 0.75, scale: 0.09, count: 12, klass: 2 });
    return {
      X: a.X.concat(b.X, c.X),
      y: a.y.concat(b.y, c.y),
      viewport: { xmin: 0, xmax: 1, ymin: 0, ymax: 1 },
      lambda0: 0.22,
      epsilon: 0.01,
    };
  },
  xor_like: () => {
    const rng = mulberry32(21);
    const tl = sampleBlob({ rng, cx: 0.25, cy: 0.75, scale: 0.06, count: 8, klass: 1 });
    const tr = sampleBlob({ rng, cx: 0.75, cy: 0.75, scale: 0.06, count: 8, klass: 0 });
    const bl = sampleBlob({ rng, cx: 0.25, cy: 0.25, scale: 0.06, count: 8, klass: 0 });
    const br = sampleBlob({ rng, cx: 0.75, cy: 0.25, scale: 0.06, count: 8, klass: 1 });
    return {
      X: tl.X.concat(tr.X, bl.X, br.X),
      y: tl.y.concat(tr.y, bl.y, br.y),
      viewport: { xmin: 0, xmax: 1, ymin: 0, ymax: 1 },
      lambda0: 0.22,
      epsilon: 0.005,
    };
  },
  iris_2d_worked_example: () => ({
    // Verbatim from explanation.md sec.6. With shuffle=False:
    //   sample 0 -> COMMIT, sample 1 -> noop, sample 2 -> SHRINK + COMMIT,
    //   samples 3-5 -> noop. Final radii [1.1707, 1.2207].
    X: [
      [5.1, 3.5],
      [5.0, 3.4],
      [6.1, 2.8],
      [6.2, 2.9],
      [5.5, 4.2],
      [6.5, 3.0],
    ],
    y: [0, 0, 1, 1, 0, 1],
    viewport: { xmin: 4.4, xmax: 7.0, ymin: 2.4, ymax: 4.6 },
    lambda0: 1.5,
    epsilon: 0.05,
  }),
};
