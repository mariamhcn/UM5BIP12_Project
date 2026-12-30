"""Small plotting helpers shared by the notebooks (same colours and conventions everywhere)."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from utils_figures import HRD_COLOURS, PALETTE, clean_set_name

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
# Cohort preparation and exploratory transcriptomics (notebook 01)
# ---------------------------------------------------------------------------

def _show_nb01(fig, name, directory):
    """Display an NB01 figure and optionally save a PNG."""
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
        fig.savefig(directory / f"{name}.png", dpi=300, bbox_inches="tight",
                    facecolor="white")
    plt.show()
    plt.close(fig)


def plot_expression_density(counts_primary, library_size, directory=None):
    """F01. Smooth each sample density separately to limit memory use."""
    bins = np.linspace(0, 15, 140)
    centres = (bins[:-1] + bins[1:]) / 2
    fig, ax = plt.subplots(figsize=(8, 4))
    for sample in counts_primary:
        counts = counts_primary[sample]
        values = np.log2(counts[counts > 0] / library_size.loc[sample] * 1e6 + 1)
        density, _ = np.histogram(values, bins=bins, density=True)
        smooth = np.convolve(density, np.ones(5) / 5, mode="same")
        ax.plot(centres, smooth, color=PALETTE["indigo"]["dark"], alpha=.07, lw=.7)
    ax.set(xlabel="log₂(CPM + 1), detected features only", ylabel="Density",
           title=f"RNA-seq expression distributions (n = {counts_primary.shape[1]})")
    fig.tight_layout()
    _show_nb01(fig, "F01_RNAseq_sample_expression_densities", directory)


def plot_sample_qc(qc, directory=None):
    assert len(qc) == 426 and qc["sample_id"].is_unique
    zeros = qc["pct_zero_genes"]
    q1, q3 = zeros.quantile([.25, .75])
    margin = 1.5 * (q3 - q1)
    low = zeros < q1 - margin
    high = zeros > q3 + margin
    size = qc["library_size"] / 1e6
    median = size.median()

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.7), sharey=True,
                               gridspec_kw={"width_ratios": [1, 3]}, layout="constrained")
    a.boxplot(zeros, widths=.5, patch_artist=True, showfliers=False,
              boxprops={"facecolor": PALETTE["indigo"]["light"]},
              medianprops={"color": PALETTE["indigo"]["dark"]})
    a.set(xticks=[1], xticklabels=["Primary tumours"],
          ylabel="Features with zero counts (%)", title="A   Distribution")
    b.set(xlabel="Library size (million counts)", title="B   Zero counts by library size")
    b.axvline(median, color="#555864", ls="--", lw=1)
    b.text(median, .97, f"  Median = {median:.1f} M",
           transform=b.get_xaxis_transform(), va="top", fontsize=9)
    normal = ~(high | low)
    b.scatter(size[normal], zeros[normal], color="#7279AC", s=15, alpha=.55)
    for mask, colour, label in [(high, "#C55716", "High zero fraction"),
                                (low, "#087D78", "Low zero fraction")]:
        a.scatter(np.ones(mask.sum()), zeros[mask], color=colour, s=35, zorder=3)
        b.scatter(size[mask], zeros[mask], color=colour, s=40, zorder=3,
                  label=f"{label} (n = {mask.sum()})")
    b.legend(loc="upper center", bbox_to_anchor=(.5, -.17), ncol=2, frameon=False)
    for ax in (a, b):
        ax.grid(axis="y", alpha=.2)
    b.margins(y=.13)
    _show_nb01(fig, "F02_sample_qc", directory)


def plot_gene_prevalence(prevalence_pct, directory=None):
    """F03. Percentage of samples with at least ten counts per feature."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(prevalence_pct, bins=50, range=(0, 100), linewidth=.5,
            color=PALETTE["indigo"]["light"], edgecolor=PALETTE["indigo"]["dark"])
    ax.axvline(20, color=PALETTE["orange"]["dark"], ls="--", label="20% threshold")
    ax.set(xlabel="Samples with ≥10 raw counts (%)", ylabel="Ensembl features",
           title="Gene expression prevalence")
    ax.legend(frameon=False)
    fig.tight_layout()
    _show_nb01(fig, "F03_gene_expression_prevalence", directory)


def plot_hrd_distribution(data, directory=None):
    """F04. Use the existing genomic labels and check the cutoff."""
    scores = data["HRD_score"]
    status = data["HRD_status"]
    assert scores.notna().all() and (scores.ge(42).astype(int) == status).all()
    counts = status.value_counts().reindex([0, 1], fill_value=0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    a.hist(scores, bins=25, color=PALETTE["indigo"]["light"],
           edgecolor=PALETTE["indigo"]["dark"])
    a.axvline(42, ls="--", color=PALETTE["orange"]["dark"], label="Threshold = 42")
    a.set(xlabel="Genomic HRD score", ylabel="Patients", title="HRD score distribution")
    a.legend(frameon=False)
    bars = b.bar(["HRD−", "HRD+"], counts, color=[COLOR_NEG, COLOR_POS])
    b.bar_label(bars, labels=[f"{v} ({v/len(data):.1%})" for v in counts], padding=3)
    b.set(ylim=(0, counts.max()*1.2), ylabel="Patients", title="HRD class balance")
    _show_nb01(fig, "F04_HRD_distribution", directory)


def plot_clinical(data, directory=None):
    assert data["patient_id"].is_unique and len(data) == 413
    status = data["HRD_status"].astype(int)
    assert status.value_counts().to_dict() == {0: 189, 1: 224}
    age = pd.to_numeric(data["age_years"], errors="coerce")
    stage = data["figo_stage"].fillna("Missing").str.replace(
        r"^Stage (IV|III|II|I)[ABC]?$", r"\1", regex=True)
    grade = data["grade"].fillna("Missing")
    labels = ["HRD−", "HRD+"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    ages = [age[status == i].dropna() for i in [0, 1]]
    bp = axes[0].boxplot(ages, patch_artist=True, widths=.5,
                         medianprops={"color": "black"})
    for box, colour in zip(bp["boxes"], [COLOR_NEG, COLOR_POS]):
        box.set_facecolor(colour)
        box.set_alpha(.65)
    axes[0].set_xticks([1, 2], [f"{lab}\nn = {len(x)}" for lab, x in zip(labels, ages)])
    axes[0].set(title="A   Age at diagnosis", ylabel="Age (years)")

    for ax, values, order, title in [
        (axes[1], stage, ["I", "II", "III", "IV", "Missing"], "B   FIGO stage"),
        (axes[2], grade, ["G2", "G3", "GB", "GX", "Missing"], "C   Grade")
    ]:
        assert values.isin(order).all(), values.unique()
        pct = pd.crosstab(values, status, normalize="columns") * 100
        pct = pct.reindex(order, fill_value=0).rename(columns={0: "HRD−", 1: "HRD+"})
        pct.plot.bar(ax=ax, color=[COLOR_NEG, COLOR_POS], rot=0, width=.8, legend=False)
        ax.set(title=title, xlabel="", ylabel="Patients within HRD group (%)", ylim=(0, 100))
    axes[1].legend(frameon=False, loc="upper left")
    _show_nb01(fig, "F04b_clinical", directory)

def plot_volcano(data, directory=None):
    d = data.dropna(subset=["padj", "log2FoldChange"]).copy()
    assert len(d) == 26743 and (d["padj"] < .05).sum() == 8127
    d["y"] = -np.log10(d["padj"].clip(lower=1e-300))
    x = d["log2FoldChange"]
    cut = np.log2(1.5)
    sig = d["padj"] < .05
    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    ax.scatter(x, d["y"], s=6, c="#D5DADB", alpha=.55, rasterized=True)
    ax.axhline(-np.log10(.05), ls="--", lw=.9, color="#687478")
    for sign, colour, label in [(-1, COLOR_NEG, "Higher in HRD−"),
                                (1, COLOR_POS, "Higher in HRD+")]:
        group = d.loc[sig & (sign * x >= cut)]
        ax.axvline(sign * cut, ls=":", lw=1, color="#687478")
        ax.scatter(group["log2FoldChange"], group["y"], color=colour,
                   s=11, alpha=.8, label=f"{label} (n = {len(group)})")
        top = group.sort_values(["padj", "pvalue", "gene_id"]).head(3)
        # Keep labels close to their points, facing inwards at the edges.
        for _, row in top.iterrows():
            name = row["gene_symbol"] if pd.notna(row["gene_symbol"]) else row["gene_id"]
            xpos, ypos = row["log2FoldChange"], row["y"]
            dx, dy = 8 * sign, 7
            if abs(xpos) > 2:
                dx = -8 * sign
            if name == "C8orf33":
                dx, dy = -8, 2
            ax.scatter(xpos, ypos, s=30, color=colour, zorder=4)
            ax.annotate(name, (xpos, ypos), xytext=(dx, dy),
                        textcoords="offset points", ha="left" if dx > 0 else "right",
                        va="bottom", color=colour, weight="bold", fontsize=9,
                        bbox=dict(fc="white", ec="none", alpha=.88, pad=.5),
                        arrowprops=dict(arrowstyle="-", color=colour, lw=.8),
                        zorder=5)
    ax.margins(y=.09)
    ax.set(xlabel="log₂ fold change (HRD+ vs HRD−)",
           ylabel="−log₁₀ adjusted p-value", title="Differential expression by genomic HRD status")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=2, frameon=False)
    _show_nb01(fig, "F05_volcano", directory)


def plot_hallmark_enrichment(data, directory=None):
    d = data.copy()
    for col in ["NES", "FDR q-val"]:
        d[col] = pd.to_numeric(d[col])
    d = d.loc[d["FDR q-val"] < .05].sort_values("NES")
    assert len(d) == 25 and d["NES"].gt(0).all()
    labels = d["Term"].map(clean_set_name)
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(10, 8.6), layout="constrained")
    bars = ax.barh(y, d["NES"], height=.68, color=COLOR_POS)
    ax.bar_label(bars, fmt="%.2f", padding=5, fontsize=9)
    ax.set_yticks(y, labels, fontsize=9)
    for tick in ax.get_yticklabels():
        if tick.get_text().upper() in {"DNA REPAIR", "E2F TARGETS", "G2M CHECKPOINT"}:
            tick.set_weight("bold")
    ax.set_xlim(0, d["NES"].max() * 1.13)
    ax.set_ylim(-.7, len(d) - .3)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    ax.set(xlabel="Normalised enrichment score (NES)",
           title="Hallmark gene sets enriched towards HRD+ (FDR q < 0.05)")
    _show_nb01(fig, "F06_hallmark", directory)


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
