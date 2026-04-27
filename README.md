# RCE Classifier Demo

Interactive in-browser implementation of the **Restricted Coulomb Energy** (RCE)
classifier - a constructive, online neural network from
[Reilly, Cooper & Elbaum (1982)](https://doi.org/10.1007/BF00387211) and
[Hudak (1992)](https://www.tandfonline.com/doi/abs/10.1080/01969729208927489),
also known as a Region-of-Influence Evolutive model.

**Live demo (GitHub Pages):** _link will appear here once Pages finishes its
first build._

## What you can do in the live demo

- Click anywhere on the canvas to add training points (pick class A / B / C).
- **Step** through the algorithm one sample at a time and watch each
  COMMIT / SHRINK / noop, with the affected prototype highlighted.
- **Run all** to replay the full epoch trace with animation.
- Switch to **Test point** mode and click to see whether a new point lands in
  the *Identified*, *Uncertain*, or *Unknown* region.
- Tune lambda_0 and epsilon live - the trained model resets but your data
  stays.
- Load a predefined demo: two blobs, three overlapping classes, an XOR-like
  configuration, or the literal six-row Iris worked example from the
  presentation slides. Stepping through that last one produces exactly the
  trace `commit -> noop -> shrink+commit -> noop -> noop -> noop`, ending with
  radii `[1.1707, 1.2207]`.

## Repo layout

```
rce-classifier-demo/
├── docs/                    GitHub Pages serves this directory
│   ├── index.html
│   ├── app.js               UI / canvas rendering / event wiring
│   ├── rce.js               textbook RCE classifier (browser-only)
│   └── styles.css
└── python/                  reference implementation (not used by the live demo)
    ├── rce.py               same algorithm in Python with sklearn-style fit/predict
    ├── server.py            Flask backend that the original local demo used
    ├── iris_demo.py         end-to-end Iris training, metrics, 2-D visualisation
    ├── iris_decision.png    pre-baked output of iris_demo.py
    ├── test_rce.py          pytest for worked example, Iris accuracy, rejection
    ├── requirements.txt
    └── web/                 the original Flask-served frontend (kept for reference)
```

## Running locally

### Live demo (no dependencies)

The live demo is a static page. Open it via any local HTTP server (file://
won't work because of ES module loading rules):

```bash
cd docs
python -m http.server 8000
# then open http://localhost:8000
```

### Python reference implementation

```bash
cd python
python -m pip install -r requirements.txt
python -m pytest test_rce.py -v        # 3 tests: worked example, Iris >= 0.90, rejection
python iris_demo.py                    # 4-D Iris training + 2-D visualisation
python server.py                       # Flask backend; open http://127.0.0.1:5000
```

## Algorithm

The textbook variant - three rules per training sample (x, c):

1. **Already covered.** A same-class prototype `p_j` already fires
   (`||x - p_j|| < lambda_j`) -> noop.
2. **Wrong-class hit.** Every wrong-class prototype `p_w` that currently fires
   has its radius shrunk: `lambda_w := max(lambda_min, ||x - p_w|| - epsilon)`.
3. **Uncovered.** No same-class prototype covers x -> COMMIT a new prototype
   `p_new = x` with `lambda_new = min(lambda_0, min_w ||x - p_w||)`.

Repeat over epochs until one full pass produces zero COMMITs and zero SHRINKs.
Inference follows the same square-well rule: collect firing prototypes -> a
single class means *Identified*, multiple means *Uncertain*, none means
*Unknown*.

The JS and Python ports are faithful translations of the same procedure; the
worked example from the slides converges in two epochs to identical state in
both.
