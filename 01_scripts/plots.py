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


# ---------------------------------------------------------------------------
# Preprocessing and evaluation design (notebook 02)
# ---------------------------------------------------------------------------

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
            ax.text(1.5 + train_width + 0.1, y + 0.25, "test set not used\n(final evaluation only)",
                    va="center", fontsize=8, color=PALETTE["orange"]["dark"])
    ax.text(1.5, caption_y, f"{n_folds}-fold cross-validation on the training set: each patient is used once for "
            f"validation,\nand the score is the mean over the {n_folds} rounds", fontsize=9)
    plt.tight_layout()
    if path is not None:
        plt.savefig(path, dpi=300)
    plt.show()


# ---------------------------------------------------------------------------
# Unsupervised side: PCA, autoencoder and k-means (notebooks 05 and 06)
# ---------------------------------------------------------------------------

def plot_embedding(ax, Z, group, colours, x="PC1", y="PC2"):
    """Scatter plot of two components, one colour per value of group."""
    for value, colour in colours.items():
        is_value = group == value
        ax.scatter(Z.loc[is_value, x], Z.loc[is_value, y], s=12, alpha=0.7, color=colour,
                   label=f"{value} (n = {is_value.sum()})")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.legend()


def plot_component_by_group(ax, values, group, colours, p_value, random_state=42):
    """Boxplot + points of one component in each group, with ns / * bracket."""
    rng = np.random.default_rng(random_state)
    names = list(colours)
    for position, name in enumerate(names):
        v = values[group == name]
        ax.boxplot([v], positions=[position], widths=0.5, showfliers=False)
        ax.scatter(position + rng.uniform(-0.15, 0.15, len(v)), v, s=8, alpha=0.5,
                   color=colours[name])
    top = values.max()
    spread = values.max() - values.min()
    ax.set_ylim(values.min() - 0.05 * spread, top + 0.2 * spread)
    add_significance_bracket(ax, 0, 1, top + 0.05 * spread, p_value)
    ax.set_xticks(range(len(names)), [f"{n}\n(n = {(group == n).sum()})" for n in names])
    ax.set_ylabel(values.name)


def plot_cluster_composition(ax, table, colours):
    """Stacked bars: % of each reference value in each cluster (table from composition_test)."""
    percent = 100 * table.div(table.sum(axis=1), axis=0)
    bottom = np.zeros(len(percent))
    for value in percent.columns:
        ax.bar(range(len(percent)), percent[value], bottom=bottom, color=colours[value],
               label=value)
        bottom += percent[value].to_numpy()
    sizes = table.sum(axis=1)
    ax.set_xticks(range(len(percent)),
                  [f"Cluster {c}\n(n = {n})" for c, n in zip(percent.index, sizes)])
    ax.set_ylabel("Patients (%)")
    ax.set_ylim(0, 100)
    ax.legend(bbox_to_anchor=(1, 1), loc="upper left")



def plot_scree(ax, variance_percent, marked, colour):
    """Scree plot: bars = % of variance of each component (left axis),
    line = cumulative % (right axis), dashed line at 90 %, points at the sizes in marked.
    The components are shown up to a little beyond the largest size in marked."""
    cumulative = np.cumsum(variance_percent)
    n_shown = min(max(marked) + 20, len(variance_percent))
    positions = np.arange(1, n_shown + 1)
    ax.bar(positions, variance_percent[:n_shown], color=colour, width=0.8)
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Variance explained (%)")
    ax_cumulative = ax.twinx()
    ax_cumulative.plot(positions, cumulative[:n_shown], color="black", linewidth=1.5,
                       label="Cumulative variance")
    ax_cumulative.axhline(90, color="red", linestyle="--", linewidth=1, label="90 % of the variance")
    for d in marked:
        ax_cumulative.plot(d, cumulative[d - 1], marker="o", color="black")
        ax_cumulative.annotate(f"{d} PC: {cumulative[d - 1]:.0f} %", (d, cumulative[d - 1]),
                               textcoords="offset points", xytext=(6, -14), fontsize=9)
    ax_cumulative.set_ylim(0, 100)
    ax_cumulative.set_ylabel("Cumulative variance explained (%)")
    ax_cumulative.legend(loc="center right")


def plot_silhouette(ax, table, colour):
    """Silhouette vs k (table from choose_k), best k circled, 0.25 threshold
    of Kaufman & Rousseeuw (1990)."""
    k_best = table.loc[table["silhouette"].idxmax(), "k"]
    ax.plot(table["k"], table["silhouette"], marker="o", color=colour)
    ax.scatter(k_best, table["silhouette"].max(), s=120, facecolors="none", edgecolors="black",
               zorder=3)
    ax.axhline(0.25, color="grey", linestyle="--", linewidth=1,
               label="0.25: no substantial structure\n(Kaufman & Rousseeuw 1990)")
    ax.set_ylim(0, 0.45)
    ax.set_ylabel("Silhouette score")
    return k_best


def plot_inertia(ax, table, colour):
    """Inertia vs k (table from choose_k): the elbow method."""
    ax.plot(table["k"], table["inertia"], marker="o", color=colour)
    ax.set_xticks(table["k"])
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Inertia (elbow)")


def plot_ari(ax, scores, dims, colours, width=0.35):
    """Bars: ARI between the clusters and each reference, for each embedding size,
    with ns / * from the permutation test above each bar (scores of k = 2 only)."""
    for j, reference in enumerate(colours):
        rows = scores[scores["reference"] == reference]
        positions = np.arange(len(dims)) + (j - 0.5) * width
        ax.bar(positions, rows["ARI"], width=width, color=colours[reference], label=reference)
        for x, ari, p in zip(positions, rows["ARI"], rows["permutation_p"]):
            ax.text(x, max(ari, 0) + 0.003, significance_label(p), ha="center", va="bottom",
                    fontsize=9)
    ax.axhline(0, color="grey", linestyle="--", linewidth=1)
    ax.set_xticks(range(len(dims)), [f"{d} components" for d in dims])
    ax.set_ylabel("ARI")
    ax.legend()


# ---------------------------------------------------------------------------
# Supervised side: elastic net and SVM baselines (notebook 03)
# ---------------------------------------------------------------------------

def plot_auc_vs_genes(ax, per_k, option_names, option_colours, gene_grid, title):
    """Best cross-validated AUC (mean +/- SD) for each pre-filtering option and number of genes."""
    for option in option_colours:
        rows = per_k[per_k["option"] == option]
        ax.errorbar(rows["n_genes"], rows["auc_mean"], yerr=rows["auc_sd"], marker="o", capsize=3,
                    color=option_colours[option], label=option_names[option])
    ax.set_xscale("log")
    ax.set_xticks(gene_grid, [f"{k:,}" for k in gene_grid])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("Number of genes kept by the pre-filtering")
    ax.set_ylabel("Cross-validated ROC-AUC (mean ± SD)")
    ax.set_title(title)
    ax.legend(frameon=False)


def plot_tuning_curves(ax, table, parameter, title, n_folds=5):
    """Mean AUC of every setting tested with the chosen genes: C on the x-axis, one line per value of parameter."""
    chosen = table[table["chosen"]].iloc[0]
    best = table.sort_values("roc_auc_mean", ascending=False).iloc[0]
    # The SD of the table divides by n: dividing it by sqrt(n - 1) gives the usual standard error
    standard_error = best["roc_auc_sd"] / np.sqrt(n_folds - 1)
    ax.axhspan(best["roc_auc_mean"] - standard_error, best["roc_auc_mean"], color="#ececef", zorder=0,
               label="Within 1 SE of the best")

    same_genes = table[(table["score_func"] == chosen["score_func"]) & (table["k"] == chosen["k"])]
    c_values = sorted(same_genes["C"].unique())
    colours = [PALETTE[name]["dark"] for name in ("teal", "indigo", "orange", "grey")]
    for value, colour, marker in zip(sorted(same_genes[parameter].unique()), colours, "osD^"):
        rows = same_genes[same_genes[parameter] == value].sort_values("C")
        ax.plot(range(len(c_values)), rows["roc_auc_mean"], color=colour, marker=marker,
                label=f"{parameter} = {value:g}")

    x_chosen = c_values.index(chosen["C"])
    ax.plot(x_chosen, chosen["roc_auc_mean"], "o", markersize=15, markerfacecolor="none",
            markeredgecolor="#c62828", markeredgewidth=2)
    ax.annotate(f"Chosen: {chosen['roc_auc_mean']:.3f}", (x_chosen, chosen["roc_auc_mean"]), xytext=(0, 12),
                textcoords="offset points", ha="center", color="#c62828", weight="bold")
    ax.set_xticks(range(len(c_values)), [f"{c:g}" for c in c_values])
    ax.set_xlabel("C")
    ax.set_title(title)
    ax.legend(frameon=False, loc="lower right", fontsize=9)


def plot_top_coefficients(ax, coefs, n_top=20):
    """Largest elastic net coefficients, with the % of folds where each gene is kept."""
    top = coefs.head(n_top).iloc[::-1]
    colours = np.where(top["coefficient"] > 0, COLOR_POS, COLOR_NEG)
    ax.barh(top["gene"], top["coefficient"], color=colours)
    for i in range(len(top)):
        coefficient = top["coefficient"].iloc[i]
        frequency = top["selection_frequency"].iloc[i]
        ax.text(max(coefficient, 0), i, f"  {frequency:.0%}", va="center", ha="left",
                fontsize=7, color="grey")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Coefficient (log-odds per SD of expression)")
    ax.set_title(f"Elastic net: {n_top} largest coefficients\n"
                 "(purple: towards HRD-positive; grey: % of folds where kept)")


def plot_auc_boxplot(ax, auc, model_colours, p_value, random_state=42):
    """Box plot of the AUC of each model, one point per evaluation, with the test result."""
    rng = np.random.default_rng(random_state)
    for x, (model, colour) in enumerate(model_colours.items()):
        ax.boxplot(auc[model], positions=[x], widths=0.5, showfliers=False,
                   medianprops={"color": "black"}, boxprops={"color": colour},
                   whiskerprops={"color": colour}, capprops={"color": colour})
        ax.scatter(x + rng.uniform(-0.12, 0.12, len(auc)), auc[model], color=colour, alpha=0.6, s=18)
    add_significance_bracket(ax, 0, 1, auc.max().max() + 0.01, p_value)
    ax.set_xticks(range(len(model_colours)), list(model_colours))
    ax.set_xlim(-0.5, len(model_colours) - 0.5)
    ax.set_ylabel("ROC-AUC in the validation fold")
    ax.set_title("A. ROC-AUC")


def plot_metric_bars(ax, summary, metrics, model_colours, width=0.38):
    """Mean +/- SD of each metric for each model (summary: model, metric, mean, std)."""
    positions = np.arange(len(metrics))
    for i, model in enumerate(model_colours):
        rows = summary[summary["model"] == model].set_index("metric").loc[metrics]
        ax.bar(positions + (i - 0.5) * width, rows["mean"], width, yerr=rows["std"],
               capsize=3, color=model_colours[model], label=model)
    ax.axhline(0.5, color="black", linestyle=":", linewidth=1)
    ax.set_xticks(positions, [metric.replace(" ", "\n") for metric in metrics])
    ax.set_ylim(0.4, 1.05)
    ax.set_ylabel("Mean ± SD")
    ax.set_title("B. All metrics")
    ax.legend(frameon=False, loc="upper right", ncol=2)
