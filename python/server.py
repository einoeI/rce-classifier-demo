"""Flask backend for the interactive RCE web UI.

Single in-memory session: one classifier, one dataset, one optional active
training generator (for the step-through UI). This is a local teaching tool;
no auth, no multi-user.
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_from_directory

from rce import RCEClassifier

WEB_DIR = Path(__file__).parent / "web"

app = Flask(__name__, static_folder=None)
_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
class Session:
    def __init__(self):
        self.lambda0 = 0.18
        self.epsilon = 0.005
        self.lambda_min = 1e-3
        self.max_epochs = 100
        self.random_state = 0
        self.viewport = {"xmin": 0.0, "xmax": 1.0, "ymin": 0.0, "ymax": 1.0}
        self.X: list[list[float]] = []
        self.y: list[int] = []
        self.classifier = self._fresh_classifier()
        self.iterator = None
        self.last_event = None

    def _fresh_classifier(self) -> RCEClassifier:
        return RCEClassifier(
            lambda0=self.lambda0,
            epsilon=self.epsilon,
            lambda_min=self.lambda_min,
            max_epochs=self.max_epochs,
            random_state=self.random_state,
        )

    def reset_classifier(self):
        self.classifier = self._fresh_classifier()
        self.iterator = None
        self.last_event = None

    def state(self) -> dict:
        return {
            "lambda0": self.lambda0,
            "epsilon": self.epsilon,
            "lambda_min": self.lambda_min,
            "max_epochs": self.max_epochs,
            "viewport": self.viewport,
            "X": self.X,
            "y": self.y,
            "prototypes": self.classifier.prototypes_.tolist(),
            "radii": self.classifier.radii_.tolist(),
            "classes": self.classifier.proto_classes_.tolist(),
            "n_epochs": self.classifier.n_epochs_,
            "n_commits": self.classifier.n_commits_,
            "n_shrinks": self.classifier.n_shrinks_,
            "stepping": self.iterator is not None,
            "last_event": self.last_event,
        }


SESSION = Session()


# ---------------------------------------------------------------------------
# Demo presets - each returns (X, y, viewport, lambda0, epsilon).
# ---------------------------------------------------------------------------
def _two_blobs():
    rng = np.random.default_rng(0)
    a = rng.normal(loc=[0.25, 0.5], scale=0.07, size=(15, 2)).clip(0.05, 0.95)
    b = rng.normal(loc=[0.75, 0.5], scale=0.07, size=(15, 2)).clip(0.05, 0.95)
    X = np.vstack([a, b]).tolist()
    y = [0] * 15 + [1] * 15
    return X, y, {"xmin": 0.0, "xmax": 1.0, "ymin": 0.0, "ymax": 1.0}, 0.20, 0.005


def _xor_like():
    rng = np.random.default_rng(1)
    centers = [(0.25, 0.25, 0), (0.75, 0.75, 0), (0.25, 0.75, 1), (0.75, 0.25, 1)]
    X, y = [], []
    for cx, cy, c in centers:
        pts = rng.normal(loc=[cx, cy], scale=0.06, size=(8, 2)).clip(0.02, 0.98)
        X.extend(pts.tolist())
        y.extend([c] * 8)
    return X, y, {"xmin": 0.0, "xmax": 1.0, "ymin": 0.0, "ymax": 1.0}, 0.22, 0.005


def _three_classes():
    rng = np.random.default_rng(2)
    centers = [(0.25, 0.30, 0), (0.75, 0.30, 1), (0.50, 0.75, 2)]
    X, y = [], []
    for cx, cy, c in centers:
        pts = rng.normal(loc=[cx, cy], scale=0.09, size=(12, 2)).clip(0.02, 0.98)
        X.extend(pts.tolist())
        y.extend([c] * 12)
    return X, y, {"xmin": 0.0, "xmax": 1.0, "ymin": 0.0, "ymax": 1.0}, 0.22, 0.010


def _iris_worked_example():
    """The literal six-row table from explanation.md sec.6.

    Stepped through with shuffle=False, lambda0=1.5 and epsilon=0.05 (the
    values quoted in the slides), produces:
      sample 0: COMMIT p0
      sample 1: noop        (covered by p0)
      sample 2: SHRINK p0 + COMMIT p1
      sample 3: noop        (covered by p1)
      sample 4: noop        (covered by p0)
      sample 5: noop        (covered by p1)
    Then a clean second epoch -> converged. Final radii: [1.1707, 1.2207].
    """
    X = [[5.1, 3.5], [5.0, 3.4], [6.1, 2.8], [6.2, 2.9], [5.5, 4.2], [6.5, 3.0]]
    y = [0, 0, 1, 1, 0, 1]
    return X, y, {"xmin": 4.4, "xmax": 7.0, "ymin": 2.4, "ymax": 4.6}, 1.5, 0.05


DEMOS = {
    "two_blobs": _two_blobs,
    "xor_like": _xor_like,
    "three_classes": _three_classes,
    "iris_2d_worked_example": _iris_worked_example,
}


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return send_from_directory(WEB_DIR, "index.html")


@app.route("/web/<path:fname>")
def web_static(fname):
    return send_from_directory(WEB_DIR, fname)


@app.get("/api/state")
def api_state():
    with _lock:
        return jsonify(SESSION.state())


@app.post("/api/config")
def api_config():
    body = request.get_json(silent=True) or {}
    type_map = {
        "lambda0": float,
        "epsilon": float,
        "lambda_min": float,
        "max_epochs": int,
        "random_state": int,
    }
    with _lock:
        for key, caster in type_map.items():
            if key in body and body[key] is not None:
                setattr(SESSION, key, caster(body[key]))
        if "viewport" in body and body["viewport"]:
            SESSION.viewport = body["viewport"]
        SESSION.reset_classifier()
        return jsonify(SESSION.state())


@app.post("/api/add_point")
def api_add_point():
    body = request.get_json(silent=True) or {}
    x = body.get("x")
    c = body.get("y")
    if x is None or c is None or len(x) != 2:
        return jsonify({"error": "x must be [x1,x2] and y must be present"}), 400
    with _lock:
        SESSION.X.append([float(x[0]), float(x[1])])
        SESSION.y.append(int(c))
        SESSION.reset_classifier()
        return jsonify(SESSION.state())


@app.post("/api/clear")
def api_clear():
    with _lock:
        SESSION.X = []
        SESSION.y = []
        SESSION.reset_classifier()
        return jsonify(SESSION.state())


@app.post("/api/load_demo")
def api_load_demo():
    body = request.get_json(silent=True) or {}
    name = body.get("name", "")
    if name not in DEMOS:
        return jsonify({"error": f"unknown demo: {name}"}), 400
    X, y, viewport, lambda0, epsilon = DEMOS[name]()
    with _lock:
        SESSION.X = X
        SESSION.y = y
        SESSION.viewport = viewport
        SESSION.lambda0 = lambda0
        SESSION.epsilon = epsilon
        SESSION.reset_classifier()
        return jsonify(SESSION.state())


@app.post("/api/run")
def api_run():
    """Train to convergence in one shot. Returns the full event trace."""
    with _lock:
        SESSION.reset_classifier()
        if not SESSION.X:
            return jsonify({"error": "no training data"}), 400
        events = list(
            SESSION.classifier.train_iter(
                np.array(SESSION.X), np.array(SESSION.y), shuffle=False
            )
        )
        SESSION.last_event = events[-1] if events else None
        SESSION.iterator = None
        return jsonify({"events": events, "state": SESSION.state()})


@app.post("/api/step_init")
def api_step_init():
    """Open a fresh step-through generator."""
    with _lock:
        SESSION.reset_classifier()
        if not SESSION.X:
            return jsonify({"error": "no training data"}), 400
        SESSION.iterator = SESSION.classifier.train_iter(
            np.array(SESSION.X), np.array(SESSION.y), shuffle=False
        )
        SESSION.last_event = None
        return jsonify(SESSION.state())


@app.post("/api/step")
def api_step():
    """Advance the generator by one event."""
    with _lock:
        if SESSION.iterator is None:
            return jsonify({"error": "no active step session - call /api/step_init first"}), 400
        try:
            event = next(SESSION.iterator)
        except StopIteration:
            SESSION.iterator = None
            return jsonify({"event": None, "state": SESSION.state(), "done": True})
        SESSION.last_event = event
        done = bool(event.get("converged")) or (
            event.get("actions", [{}])[0].get("action") == "max_epochs"
        )
        if done:
            SESSION.iterator = None
        return jsonify({"event": event, "state": SESSION.state(), "done": done})


@app.post("/api/predict")
def api_predict():
    body = request.get_json(silent=True) or {}
    x = body.get("x")
    if x is None or len(x) != 2:
        return jsonify({"error": "x must be [x1,x2]"}), 400
    with _lock:
        details = SESSION.classifier.predict_one_with_details(
            [float(x[0]), float(x[1])]
        )
        return jsonify(details)


@app.get("/api/demos")
def api_demos():
    return jsonify({"demos": list(DEMOS.keys())})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
