"""Small plotting helpers shared by the notebooks (same colours and conventions everywhere)."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from utils_figures import HRD_COLOURS, PALETTE

# Same colours as notebook 01 (utils_figures.py): HRD-negative teal, HRD-positive purple
COLOR_NEG = HRD_COLOURS["HRD-negative"]
COLOR_POS = HRD_COLOURS["HRD-positive"]


def significance_label(p_value):
    """Usual stars: ns (p >= 0.05), * (< 0.05), ** (< 0.01), *** (< 0.001)."""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return "ns"


def add_significance_bracket(ax, x1, x2, y, p_value):
    """Draw a bracket between two boxes at height y, with ns / * / ** / *** above it."""
    height = 0.02 * (ax.get_ylim()[1] - ax.get_ylim()[0])
    ax.plot([x1, x1, x2, x2], [y, y + height, y + height, y], color="black", linewidth=1)
    ax.text((x1 + x2) / 2, y + height, significance_label(p_value), ha="center", va="bottom")


def plot_density_per_patient(ax, log_expression, colors, bins=np.linspace(0, 16, 81)):
    """One density curve of log2(CPM + 1) per patient (rows of log_expression)."""
    centers = (bins[:-1] + bins[1:]) / 2
    values = np.asarray(log_expression)
    for i in range(values.shape[0]):
        density, _ = np.histogram(values[i], bins=bins, density=True)
        ax.plot(centers, density, color=colors[i], alpha=0.1, linewidth=0.8)
    ax.set_xlabel("log2(CPM + 1)")
    ax.set_ylabel("Density")


def draw_study_design(n_total, n_train, n_test, n_folds, path=None):
    """Schematic of the evaluation design: train / test split, then k-fold
    cross-validation in the training set (one row per round, as in the scikit-learn docs)."""
    fig, ax = plt.subplots(figsize=(9, 4))
    top = 2.2 + n_folds * 0.6          # height of the train / test bar
    caption_y = top - 1.5 - n_folds * 0.6
    ax.set_xlim(0, 10)
    ax.set_ylim(caption_y - 0.2, top + 1.1)
    ax.axis("off")

    # Top bar: the whole cohort split into train and test
    train_width = 8 * n_train / n_total
    ax.add_patch(Rectangle((1.5, top), train_width, 0.6, color=PALETTE["indigo"]["light"]))
    ax.add_patch(Rectangle((1.5 + train_width, top), 8 - train_width, 0.6, color=PALETTE["orange"]["light"]))
    ax.text(1.5 + train_width / 2, top + 0.3, f"Training set: {n_train} patients", ha="center", va="center")
    ax.text(1.5 + train_width + (8 - train_width) / 2, top + 0.3, f"Test set: {n_test}",
            ha="center", va="center", fontsize=9)
    ax.text(1.5, top + 0.8, f"{n_total} patients, split 80 / 20, stratified on HRD status", fontsize=9)

    # One row per cross-validation round: the validation fold moves along the row
    fold_width = train_width / n_folds
    for round_ in range(n_folds):
        y = top - 1.0 - round_ * 0.6
        ax.text(1.4, y + 0.25, f"Round {round_ + 1}", ha="right", va="center", fontsize=9)
        for fold in range(n_folds):
            is_val = fold == round_
            color = PALETTE["indigo"]["dark"] if is_val else PALETTE["indigo"]["light"]
            ax.add_patch(Rectangle((1.5 + fold * fold_width, y), fold_width - 0.05, 0.5, color=color))
            ax.text(1.5 + (fold + 0.5) * fold_width, y + 0.25, "validate" if is_val else "fit",
                    ha="center", va="center", fontsize=8, color="white" if is_val else "black")
        if round_ == 0:
            ax.text(1.5 + train_width + 0.1, y + 0.25, "test set not used\n(notebook 05 only)",
                    va="center", fontsize=8, color=PALETTE["orange"]["dark"])
    ax.text(1.5, caption_y, f"{n_folds}-fold cross-validation on the training set: each patient is used once for "
            f"validation,\nand the score is the mean over the {n_folds} rounds", fontsize=9)
    plt.tight_layout()
    if path is not None:
        plt.savefig(path, dpi=300)
    plt.show()
