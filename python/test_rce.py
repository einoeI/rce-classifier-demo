"""Sanity tests for the textbook RCE classifier."""
from __future__ import annotations

import numpy as np
import pytest
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from rce import RCEClassifier


def test_worked_example_from_explanation_md():
    """Replays explanation.md sec.6 verbatim. With shuffle=False the trace is
    deterministic: COMMIT, noop, SHRINK+COMMIT, noop, noop, noop, then convergence
    on the second epoch."""
    X = np.array(
        [
            [5.1, 3.5],  # A
            [5.0, 3.4],  # A
            [6.1, 2.8],  # B
            [6.2, 2.9],  # B
            [5.5, 4.2],  # A
            [6.5, 3.0],  # B
        ]
    )
    y = np.array([0, 0, 1, 1, 0, 1])

    clf = RCEClassifier(lambda0=1.5, epsilon=0.05, lambda_min=1e-3)
    clf.fit(X, y, shuffle=False)

    assert clf.prototypes_.shape == (2, 2)
    assert list(clf.proto_classes_) == [0, 1]
    # p0 was shrunk on sample 3: ||(6.1,2.8) - (5.1,3.5)|| - 0.05 ~ 1.17
    assert abs(clf.radii_[0] - 1.1707) < 0.02
    # p1 committed with cap = ||(6.1,2.8) - (5.1,3.5)|| ~ 1.22 (< lambda0=1.5)
    assert abs(clf.radii_[1] - 1.2207) < 0.02
    assert clf.n_epochs_ == 2  # epoch 1 had changes, epoch 2 was clean
    assert clf.n_commits_ == 2
    assert clf.n_shrinks_ == 1

    # Test point in the overlap region
    label, status = clf.predict_with_status(np.array([[5.8, 3.2]]))
    assert status[0] == "uncertain"
    assert label[0] == clf.uncertain_label

    detail = clf.predict_one_with_details([5.8, 3.2])
    assert detail["status"] == "uncertain"
    assert sorted(detail["firing"]) == [0, 1]


def test_iris_accuracy():
    X, y = load_iris(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=0
    )
    scaler = StandardScaler().fit(Xtr)
    Xtr = scaler.transform(Xtr)
    Xte = scaler.transform(Xte)

    clf = RCEClassifier(lambda0=1.5, epsilon=0.05, random_state=0)
    clf.fit(Xtr, ytr)

    pred = clf.predict(Xte)
    correct = (pred == yte).sum()
    accuracy = correct / len(yte)
    assert accuracy >= 0.90, f"Iris accuracy {accuracy:.3f} below 0.90"
    assert clf.n_epochs_ <= 10
    assert clf.prototypes_.shape[0] >= 3  # at least one prototype per class


def test_unknown_rejection():
    """Train on setosa+versicolor only; expect virginica points to be rejected."""
    X, y = load_iris(return_X_y=True)
    keep = y < 2  # setosa=0, versicolor=1
    Xtr, Xte = X[keep], X[~keep]
    ytr = y[keep]

    scaler = StandardScaler().fit(Xtr)
    Xtr = scaler.transform(Xtr)
    Xte = scaler.transform(Xte)

    clf = RCEClassifier(lambda0=1.0, epsilon=0.05, random_state=0)
    clf.fit(Xtr, ytr)

    _, statuses = clf.predict_with_status(Xte)
    rejected = (statuses == "unknown").sum()
    # Virginica is the "out-of-distribution" class. With a tight lambda0 most
    # virginica points should fall outside any sphere and be rejected.
    assert rejected / len(Xte) >= 0.40, (
        f"Only {rejected}/{len(Xte)} virginica points rejected"
    )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
