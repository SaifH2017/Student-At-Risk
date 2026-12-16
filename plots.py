"""
plots.py
Makes 3 simple charts and saves them as 300 DPI PNG files in artifacts/charts/.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")   # lets us save charts without opening a window
import matplotlib.pyplot as plt

CHART_DIR = "artifacts/charts"
BLUE = "#257de0"     # not at risk
ORANGE = "#f47230"   # at risk
AQUA = "#00b894"
YELLOW = "#f2a600"
GRAY = "#666666"


def _style(ax):
    # Simple clean look: no top/right borders, light grid
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)


def _save(fig, name):
    os.makedirs(CHART_DIR, exist_ok=True)
    path = os.path.join(CHART_DIR, name)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print("Chart saved:", path)


def plot_class_and_attendance(df):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left: how many students in each class
    counts = df["at_risk"].value_counts().sort_index()
    ax[0].bar(["Not at risk (0)", "At risk (1)"], counts.values, color=[BLUE, ORANGE], width=0.5)
    for i, v in enumerate(counts.values):
        ax[0].text(i, v + 8, f"{v} ({v / counts.sum() * 100:.0f}%)", ha="center", color="#191919")
    ax[0].set_title("Class balance")
    ax[0].set_ylabel("Number of students")
    _style(ax[0])

    # Right: attendance distribution for both groups
    bins = np.arange(20, 105, 5)
    ax[1].hist(df[df["at_risk"] == 0]["attendance_pct"], bins=bins, alpha=0.6, color=BLUE, label="Not at risk")
    ax[1].hist(df[df["at_risk"] == 1]["attendance_pct"], bins=bins, alpha=0.6, color=ORANGE, label="At risk")
    ax[1].axvline(75, color=GRAY, linestyle="--", linewidth=1.5)
    ax[1].text(74, ax[1].get_ylim()[1] * 0.6, "75% rule ", color=GRAY, ha="right")
    ax[1].set_title("Attendance by risk status")
    ax[1].set_xlabel("Attendance (%)")
    ax[1].set_ylabel("Number of students")
    ax[1].legend(frameon=False)
    _style(ax[1])

    _save(fig, "class_and_attendance.png")


def plot_model_comparison(cv_table):
    fig, ax = plt.subplots(figsize=(10, 5))
    metrics = ["Accuracy", "Precision", "Recall", "F1"]
    colors = [BLUE, ORANGE, AQUA, YELLOW]
    x = np.arange(len(cv_table))
    width = 0.2

    for i, metric in enumerate(metrics):
        ax.bar(x + (i - 1.5) * width, cv_table[metric], width=width * 0.9, label=metric, color=colors[i])

    ax.set_xticks(x)
    ax.set_xticklabels(cv_table["Model"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean score (5-fold CV)")
    ax.set_title("Model comparison on training data")
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    _style(ax)
    _save(fig, "model_comparison.png")


def plot_confusion_and_threshold(bundle):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left: confusion matrix on the test set
    cm = np.array(bundle["test_metrics"]["confusion_matrix"])
    ax[0].imshow(cm, cmap="Blues")
    labels = [["True Negative", "False Positive"], ["False Negative", "True Positive"]]
    for r in range(2):
        for c in range(2):
            text_color = "white" if cm[r, c] > cm.max() / 2 else "#191919"
            ax[0].text(c, r, f"{cm[r, c]}\n{labels[r][c]}", ha="center", va="center", color=text_color)
    ax[0].set_xticks([0, 1])
    ax[0].set_xticklabels(["Pred: Not at risk", "Pred: At risk"])
    ax[0].set_yticks([0, 1])
    ax[0].set_yticklabels(["Actual: Not at risk", "Actual: At risk"])
    ax[0].set_title(f"Test set ({bundle['model_name']}, threshold {bundle['threshold']})")

    # Right: how cost and recall change when threshold changes
    table = bundle["test_threshold_table"]
    ax[1].plot(table["Threshold"], table["Cost"], color=ORANGE, linewidth=2, marker="o", markersize=4)
    ax[1].axvline(bundle["threshold"], color=GRAY, linestyle="--", linewidth=1.2)
    ax[1].set_xlabel("Probability threshold")
    ax[1].set_ylabel(f"Cost (FN x {bundle['fn_cost']} + FP x {bundle['fp_cost']})")
    ax[1].set_title("Threshold vs cost")
    _style(ax[1])

    # Label only the chosen threshold, so the chart stays clean
    chosen = table[table["Threshold"] == bundle["threshold"]].iloc[0]
    ax[1].annotate(f"chosen: cost {chosen['Cost']}, recall {chosen['Recall']:.2f}",
                   (chosen["Threshold"], chosen["Cost"]), textcoords="offset points",
                   xytext=(10, 40), color="#191919", fontsize=9,
                   arrowprops=dict(arrowstyle="-", color=GRAY))

    _save(fig, "confusion_and_threshold.png")
