"""End-to-end Iris demo for the textbook RCE classifier.

Trains on the full 4-D Iris dataset, prints metrics, then re-trains on the two
"petal" features for a 2-D visualization with hyperspheres and decision regions.
"""
from __future__ import annotations

import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from rce import RCEClassifier


def run_full_4d():
    iris = load_iris()
    X, y = iris.data, iris.target
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=0
    )
    scaler = StandardScaler().fit(Xtr)
    Xtr_s = scaler.transform(Xtr)
    Xte_s = scaler.transform(Xte)

    clf = RCEClassifier(lambda0=1.5, epsilon=0.05, random_state=0)
    clf.fit(Xtr_s, ytr)

    labels, statuses = clf.predict_with_status(Xte_s)
    correct = (labels == yte).sum()
    accuracy = correct / len(yte)
    n_uncertain = (statuses == "uncertain").sum()
    n_unknown = (statuses == "unknown").sum()

    print("=" * 60)
    print("RCE on Iris (4-D, standardized)")
    print("=" * 60)
    print(f"Classifier      : {clf}")
    print(f"Train size      : {len(Xtr)}")
    print(f"Test size       : {len(Xte)}")
    print(f"Prototypes      : {clf.prototypes_.shape[0]} "
          f"({100 * clf.prototypes_.shape[0] / len(Xtr):.1f}% of train)")
    print(f"Epochs          : {clf.n_epochs_}")
    print(f"COMMITs         : {clf.n_commits_}")
    print(f"SHRINKs         : {clf.n_shrinks_}")
    print(f"Test accuracy   : {accuracy:.3f}")
    print(f"  identified    : {(statuses == 'identified').sum()} / {len(yte)}")
    print(f"  uncertain     : {n_uncertain}")
    print(f"  unknown       : {n_unknown}")
    print()
    print("Confusion matrix (rows = true, cols = predicted; "
          "extra cols are uncertain/unknown):")
    extended_pred = labels.copy()
    cm_labels = list(range(3)) + [clf.uncertain_label, clf.unknown_label]
    cm = confusion_matrix(yte, extended_pred, labels=cm_labels)
    header = ["setosa", "versicolor", "virginica", "uncertain", "unknown"]
    print("            " + "  ".join(f"{h:>10}" for h in header))
    for name, row in zip(header[:3], cm[:3]):
        print(f"{name:>10}  " + "  ".join(f"{v:>10}" for v in row))
    print()
    print("Per-class report (identified-only):")
    mask_id = statuses == "identified"
    if mask_id.any():
        print(classification_report(
            yte[mask_id], labels[mask_id],
            target_names=["setosa", "versicolor", "virginica"],
            zero_division=0,
        ))


def run_2d_visualization():
    """Re-train on petal_length, petal_width and draw the decision regions."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from matplotlib.colors import ListedColormap

    iris = load_iris()
    X = iris.data[:, [2, 3]]  # petal length, petal width
    y = iris.target
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=0
    )
    scaler = StandardScaler().fit(Xtr)
    Xtr_s = scaler.transform(Xtr)
    Xte_s = scaler.transform(Xte)

    clf = RCEClassifier(lambda0=1.0, epsilon=0.05, random_state=0)
    clf.fit(Xtr_s, ytr)
    labels, statuses = clf.predict_with_status(Xte_s)
    accuracy = (labels == yte).sum() / len(yte)

    # Decision-region grid
    x_min = Xtr_s[:, 0].min() - 1.0
    x_max = Xtr_s[:, 0].max() + 1.0
    y_min = Xtr_s[:, 1].min() - 1.0
    y_max = Xtr_s[:, 1].max() + 1.0
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 300),
        np.linspace(y_min, y_max, 300),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    grid_labels, grid_status = clf.predict_with_status(grid)
    # Encode regions: 0..2 = identified class, 3 = uncertain, 4 = unknown
    region = np.where(
        grid_status == "unknown", 4,
        np.where(grid_status == "uncertain", 3, grid_labels)
    ).reshape(xx.shape)

    region_cmap = ListedColormap(
        ["#ffe5e5", "#e5f6fb", "#e5fbeb", "#fff2cc", "#f0f0f0"]
    )
    point_colors = np.array(["#e63946", "#4cc9f0", "#80ed99"])

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5, 2.5, 3.5, 4.5],
                cmap=region_cmap, alpha=0.85)
    ax.scatter(Xtr_s[:, 0], Xtr_s[:, 1], c=point_colors[ytr],
               edgecolor="black", s=40, label="train")
    ax.scatter(Xte_s[:, 0], Xte_s[:, 1], c=point_colors[yte],
               marker="^", edgecolor="black", s=55, label="test")

    # Prototypes + radii
    for p, r, c in zip(clf.prototypes_, clf.radii_, clf.proto_classes_):
        ax.add_patch(Circle(p, r, fill=False,
                            edgecolor=point_colors[c], linewidth=1.4,
                            linestyle="--"))
        ax.plot(p[0], p[1], "+", color=point_colors[c],
                markersize=14, markeredgewidth=2)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("petal length (standardized)")
    ax.set_ylabel("petal width (standardized)")
    ax.set_title(
        f"RCE on Iris (2-D petal features) - "
        f"acc={accuracy:.3f}, prototypes={clf.prototypes_.shape[0]}, "
        f"epochs={clf.n_epochs_}"
    )
    ax.legend(loc="lower right")
    fig.tight_layout()
    out = "iris_decision.png"
    fig.savefig(out, dpi=140)
    print(f"Saved 2-D visualization: {out}")


if __name__ == "__main__":
    run_full_4d()
    print()
    run_2d_visualization()
