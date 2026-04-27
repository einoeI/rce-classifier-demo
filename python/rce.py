"""
Restricted Coulomb Energy (RCE) classifier - textbook variant.

Reference: Reilly, Cooper & Elbaum (1982); Hudak (1992) eq. (7);
explanation.md sec.5 in the parent presentation folder.

Three training rules per (x, c):
  Rule 1 (already covered): exists p_j of class c with ||x - p_j|| < lambda_j
                            -> noop.
  Rule 2 (wrong-class hit): for each p_w with class != c and ||x - p_w|| < lambda_w,
                            shrink lambda_w := max(lambda_min, ||x - p_w|| - epsilon).
  Rule 3 (uncovered)      : if no p_j of class c covers x, COMMIT new prototype
                            p_new = x with
                            lambda_new = min(lambda0, min_w ||x - p_w||).

Rule 2 and Rule 3 are not mutually exclusive: a sample can both shrink an
enemy and require a COMMIT in the same step.

Inference outcomes (explanation.md sec.4):
  Identified : firing prototypes all share one class -> that class.
  Uncertain  : firing prototypes span >= 2 classes -> uncertain_label.
  Unknown    : no prototype fires -> unknown_label.
"""

from __future__ import annotations

from typing import Iterator

import numpy as np


class RCEClassifier:
    """Online, constructive 1-NN-with-radii classifier."""

    def __init__(
        self,
        lambda0: float = 1.5,
        epsilon: float = 1e-3,
        lambda_min: float = 1e-3,
        max_epochs: int = 100,
        random_state: int | None = None,
        unknown_label: int = -1,
        uncertain_label: int = -2,
    ):
        self.lambda0 = float(lambda0)
        self.epsilon = float(epsilon)
        self.lambda_min = float(lambda_min)
        self.max_epochs = int(max_epochs)
        self.random_state = random_state
        self.unknown_label = unknown_label
        self.uncertain_label = uncertain_label

        # Trained state
        self.prototypes_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.radii_: np.ndarray = np.empty((0,), dtype=np.float64)
        self.proto_classes_: np.ndarray = np.empty((0,), dtype=np.int64)
        self.n_epochs_: int = 0
        self.n_commits_: int = 0
        self.n_shrinks_: int = 0

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _reset_state(self, n_features: int) -> None:
        self.prototypes_ = np.empty((0, n_features), dtype=np.float64)
        self.radii_ = np.empty((0,), dtype=np.float64)
        self.proto_classes_ = np.empty((0,), dtype=np.int64)
        self.n_epochs_ = 0
        self.n_commits_ = 0
        self.n_shrinks_ = 0

    def _state_snapshot(self) -> dict:
        return {
            "prototypes": self.prototypes_.tolist(),
            "radii": self.radii_.tolist(),
            "classes": self.proto_classes_.tolist(),
            "n_epochs": self.n_epochs_,
            "n_commits": self.n_commits_,
            "n_shrinks": self.n_shrinks_,
        }

    def _step(self, x: np.ndarray, c: int) -> list[dict]:
        """Apply the three rules to (x, c). Returns list of per-action dicts."""
        actions: list[dict] = []

        if self.prototypes_.shape[0] == 0:
            # Empty network -> Rule 3 with no enemies, radius = lambda0.
            self.prototypes_ = np.vstack([self.prototypes_, x.reshape(1, -1)])
            self.radii_ = np.append(self.radii_, self.lambda0)
            self.proto_classes_ = np.append(self.proto_classes_, c)
            self.n_commits_ += 1
            actions.append(
                {
                    "action": "commit",
                    "prototype_index": 0,
                    "new_radius": self.lambda0,
                    "old_radius": None,
                    "distance": None,
                }
            )
            return actions

        d = np.linalg.norm(self.prototypes_ - x, axis=1)
        firing = d < self.radii_
        same_class = self.proto_classes_ == c
        other_firing = firing & (~same_class)

        # Rule 2 - shrink any wrong-class prototype that currently fires.
        # If the proposed new radius is not strictly smaller than the current one
        # (e.g. the radius is already at lambda_min and a duplicate-coordinate
        # sample keeps "firing" it), skip the shrink so the algorithm converges.
        if other_firing.any():
            for j in np.where(other_firing)[0]:
                old_r = float(self.radii_[j])
                new_r = max(self.lambda_min, float(d[j]) - self.epsilon)
                if new_r >= old_r:
                    continue
                self.radii_[j] = new_r
                self.n_shrinks_ += 1
                actions.append(
                    {
                        "action": "shrink",
                        "prototype_index": int(j),
                        "old_radius": old_r,
                        "new_radius": new_r,
                        "distance": float(d[j]),
                    }
                )

        # Rule 1 - already covered by a same-class prototype.
        same_firing = firing & same_class  # other-class shrinks don't affect this
        if same_firing.any():
            return actions

        # Rule 3 - uncovered. COMMIT new prototype.
        other_class_mask = ~same_class
        if other_class_mask.any():
            d_nearest_other = float(d[other_class_mask].min())
            new_radius = min(self.lambda0, d_nearest_other)
        else:
            new_radius = self.lambda0
        new_radius = max(self.lambda_min, new_radius)
        new_idx = self.prototypes_.shape[0]
        self.prototypes_ = np.vstack([self.prototypes_, x.reshape(1, -1)])
        self.radii_ = np.append(self.radii_, new_radius)
        self.proto_classes_ = np.append(self.proto_classes_, c)
        self.n_commits_ += 1
        actions.append(
            {
                "action": "commit",
                "prototype_index": int(new_idx),
                "new_radius": float(new_radius),
                "old_radius": None,
                "distance": float(d.min()),
            }
        )
        return actions

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def train_iter(
        self,
        X: np.ndarray,
        y: np.ndarray,
        shuffle: bool = True,
    ) -> Iterator[dict]:
        """Yield one event per (epoch, sample). Drives both fit() and the web UI."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        if X.ndim != 2:
            raise ValueError("X must be 2-D (n_samples, n_features)")
        if y.shape[0] != X.shape[0]:
            raise ValueError("X and y must have the same number of samples")

        self._reset_state(X.shape[1])
        rng = np.random.default_rng(self.random_state)

        for epoch in range(1, self.max_epochs + 1):
            self.n_epochs_ = epoch
            order = (
                rng.permutation(X.shape[0])
                if shuffle
                else np.arange(X.shape[0])
            )
            epoch_changes = 0
            for sample_index in order:
                x = X[sample_index]
                c = int(y[sample_index])
                actions = self._step(x, c)
                non_noop = [a for a in actions if a["action"] != "noop"]
                epoch_changes += len(non_noop)
                yield {
                    "epoch": epoch,
                    "sample_index": int(sample_index),
                    "x": x.tolist(),
                    "y": c,
                    "actions": actions if actions else [{"action": "noop"}],
                    "converged": False,
                    **self._state_snapshot(),
                }
            if epoch_changes == 0:
                yield {
                    "epoch": epoch,
                    "sample_index": -1,
                    "x": None,
                    "y": None,
                    "actions": [{"action": "converged"}],
                    "converged": True,
                    **self._state_snapshot(),
                }
                return

        yield {
            "epoch": self.n_epochs_,
            "sample_index": -1,
            "x": None,
            "y": None,
            "actions": [{"action": "max_epochs"}],
            "converged": False,
            **self._state_snapshot(),
        }

    def fit(self, X: np.ndarray, y: np.ndarray, shuffle: bool = True) -> "RCEClassifier":
        for _ in self.train_iter(X, y, shuffle=shuffle):
            pass
        return self

    def predict_with_status(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        n = X.shape[0]
        labels = np.empty(n, dtype=np.int64)
        statuses = np.empty(n, dtype=object)

        if self.prototypes_.shape[0] == 0:
            labels[:] = self.unknown_label
            statuses[:] = "unknown"
            return labels, statuses

        d = np.linalg.norm(X[:, None, :] - self.prototypes_[None, :, :], axis=2)
        firing = d < self.radii_
        for i in range(n):
            f = firing[i]
            if not f.any():
                labels[i] = self.unknown_label
                statuses[i] = "unknown"
                continue
            classes = self.proto_classes_[f]
            unique = np.unique(classes)
            if unique.size == 1:
                labels[i] = int(unique[0])
                statuses[i] = "identified"
            else:
                labels[i] = self.uncertain_label
                statuses[i] = "uncertain"
        return labels, statuses

    def predict(self, X: np.ndarray):
        labels, _ = self.predict_with_status(X)
        return labels

    def predict_one_with_details(self, x: np.ndarray) -> dict:
        """Single-point predict that also returns firing prototypes - for the web UI."""
        x = np.asarray(x, dtype=np.float64).reshape(-1)
        out = {
            "label": self.unknown_label,
            "status": "unknown",
            "firing": [],
            "distances": [],
        }
        if self.prototypes_.shape[0] == 0:
            return out
        d = np.linalg.norm(self.prototypes_ - x, axis=1)
        firing = d < self.radii_
        out["distances"] = d.tolist()
        out["firing"] = np.where(firing)[0].astype(int).tolist()
        if not firing.any():
            return out
        classes = self.proto_classes_[firing]
        unique = np.unique(classes)
        if unique.size == 1:
            out["label"] = int(unique[0])
            out["status"] = "identified"
        else:
            out["label"] = self.uncertain_label
            out["status"] = "uncertain"
        return out

    def __repr__(self) -> str:
        return (
            f"RCEClassifier(lambda0={self.lambda0}, epsilon={self.epsilon}, "
            f"prototypes={self.prototypes_.shape[0]}, epochs={self.n_epochs_})"
        )
