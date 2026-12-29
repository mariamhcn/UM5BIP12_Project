"""Functions of notebook 07: final evaluation of the frozen models and interpretation.

Rule followed everywhere: the test patients are scored once, by pipelines fixed on
the training patients (notebooks 03 and 04). Nothing here refits a model on test
patients. Interpretation and sensitivity analyses use the training patients and
the saved cross-validation folds only.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             recall_score, roc_auc_score, roc_curve)
from statsmodels.stats.multitest import multipletests

from models import corrected_paired_ttest
from preprocessing import load_cohort, normalize_log2cpm
from utils_figures import HRD_COLOURS, MODEL_COLOURS, PALETTE

MODELS = ["Elastic net", "SVM (RBF)", "MLP"]

# Decision thresholds fixed before the test: probability 0.5 for the elastic net and
# the MLP, decision function 0 for the SVM (same rule as the error analysis of NB04).
THRESHOLDS = {"Elastic net": 0.5, "SVM (RBF)": 0.0, "MLP": 0.5}

METRICS = ["ROC-AUC", "Average precision", "Balanced accuracy", "F1", "Recall", "Specificity"]


# ---------------------------------------------------------------------------
# Loading and freezing
# ---------------------------------------------------------------------------

def load_test_data(h5ad_path, splits_dir):
    """log2 CPM, HRD status and metadata of the 81 test patients of notebook 02."""
    counts, metadata = load_cohort(h5ad_path)
    split = pd.read_csv(Path(splits_dir) / "train_test_split.csv")
    test = split[split["partition"] == "test"].set_index("patient_id")

    X_test = normalize_log2cpm(counts.loc[test.index])
    y_test = metadata.loc[test.index, "HRD_status"].astype(int)
    assert (y_test == test["HRD_status"]).all(), "Labels differ between the split and the cohort"
    return X_test, y_test, metadata.loc[test.index]


def fingerprint(path):
    """Short SHA-256 of a file: proves that a saved model did not change after freezing."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Scores and metrics
# ---------------------------------------------------------------------------

def continuous_score(model, X):
    """Probability of HRD-positive if the model gives one, otherwise its decision function."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def mlp_score(prep, mlp, X):
    """Probability of HRD-positive from the frozen preprocessing and Keras model."""
    return mlp.predict(prep.transform(X).astype("float32"), verbose=0).ravel()


def model_scores(X, elastic_net, svm, mlp_prep, mlp):
    """One column per model, one row per patient."""
    return pd.DataFrame({
        "Elastic net": continuous_score(elastic_net, X),
        "SVM (RBF)": continuous_score(svm, X),
        "MLP": mlp_score(mlp_prep, mlp, X),
    }, index=X.index)


def classification_metrics(y, score, threshold):
    """The 4 metrics of the decision log for one model, plus recall and specificity."""
    pred = (np.asarray(score) >= threshold).astype(int)
    return {
        "ROC-AUC": roc_auc_score(y, score),
        "Average precision": average_precision_score(y, score),
        "Balanced accuracy": balanced_accuracy_score(y, pred),
        "F1": f1_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "Specificity": recall_score(y, pred, pos_label=0, zero_division=0),
    }


def metrics_table(y, scores):
    """Point estimates on the test set: one row per model, one column per metric."""
    rows = {name: classification_metrics(y, scores[name], THRESHOLDS[name]) for name in MODELS}
    return pd.DataFrame(rows).T[METRICS]


def confusion_tables(y, scores):
    """Confusion matrix of each model at its fixed threshold."""
    tables = {}
    for name in MODELS:
        pred = (scores[name] >= THRESHOLDS[name]).astype(int)
        tables[name] = pd.DataFrame(confusion_matrix(y, pred, labels=[0, 1]),
                                    index=["True HRD-negative", "True HRD-positive"],
                                    columns=["Predicted HRD-negative", "Predicted HRD-positive"])
    return tables


# ---------------------------------------------------------------------------
# Uncertainty: bootstrap of the test patients
# ---------------------------------------------------------------------------

def bootstrap_metrics(y, scores, n_boot=2000, random_state=42):
    """Resample the test patients with replacement and recompute every metric.

    The same resampled patients are used for the three models in each replicate,
    so the differences between models are paired. Replicates with a single class
    are skipped (the AUC is not defined).
    """
    rng = np.random.default_rng(random_state)
    y = np.asarray(y)
    n = len(y)
    rows = []
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        for name in MODELS:
            values = classification_metrics(y[idx], scores[name].to_numpy()[idx], THRESHOLDS[name])
            rows += [{"replicate": b, "model": name, "metric": m, "score": v} for m, v in values.items()]
    return pd.DataFrame(rows)


def bootstrap_intervals(point, boot, level=0.95):
    """Point estimate and percentile confidence interval, one row per model and metric."""
    alpha = (1 - level) / 2
    ci = boot.groupby(["model", "metric"])["score"].quantile([alpha, 1 - alpha]).unstack()
    ci.columns = ["ci_low", "ci_high"]
    estimate = point.stack().rename("estimate")
    estimate.index.names = ["model", "metric"]
    return pd.concat([estimate, ci], axis=1).reset_index()


def delong_test(y, score_a, score_b):
    """DeLong test for two correlated ROC-AUCs measured on the same patients.

    Each patient gets a "placement value": the share of patients of the other class
    the patient is ranked correctly against. The covariance of these values between the two
    models gives the standard error of the AUC difference (DeLong et al., 1988).
    """
    y = np.asarray(y).astype(bool)
    auc, v_pos, v_neg = [], [], []
    for score in (np.asarray(score_a, dtype=float), np.asarray(score_b, dtype=float)):
        diff = score[y][:, None] - score[~y][None, :]
        wins = (diff > 0) + 0.5 * (diff == 0)
        auc.append(wins.mean())
        v_pos.append(wins.mean(axis=1))
        v_neg.append(wins.mean(axis=0))
    cov = np.cov(v_pos) / y.sum() + np.cov(v_neg) / (~y).sum()
    difference = auc[0] - auc[1]
    se = np.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    z = difference / se if se > 0 else 0.0
    return {"auc_diff": difference, "ci_low": difference - 1.96 * se,
            "ci_high": difference + 1.96 * se, "p_value": 2 * stats.norm.sf(abs(z))}


def auc_differences(y, scores, comparisons):
    """DeLong test of each pair of models (first minus second), Holm-corrected p-values."""
    rows = [{"comparison": f"{a} - {b}", **delong_test(y, scores[a], scores[b])} for a, b in comparisons]
    table = pd.DataFrame(rows)
    table["p_holm"] = multipletests(table["p_value"], method="holm")[1]
    return table


# ---------------------------------------------------------------------------
# Errors and the genomic cutoff
# ---------------------------------------------------------------------------

def error_audit(y, scores, hrd_score, cutoff=42):
    """Errors of the three models per patient, with the distance of the HRD score from the cutoff.

    Same content as the error table of notebook 04 (classification_errors in mlp.py):
    the distance stays continuous, it is not cut into classes. Also returns the set of
    misclassified patients of each model, for plot_distance().
    """
    errors = pd.DataFrame({name: (scores[name] >= THRESHOLDS[name]).astype(int) != y for name in MODELS})
    audit = pd.DataFrame({"patient_id": y.index, "HRD_status": y.to_numpy(),
                          "HRD_score": hrd_score.loc[y.index].to_numpy(),
                          "distance": (hrd_score.loc[y.index] - cutoff).abs().to_numpy(),
                          "n_errors": errors.sum(axis=1).to_numpy()})
    return audit, [set(errors.index[errors[name]]) for name in MODELS]


def score_correlations(scores, hrd_score):
    """Spearman correlation between each model's score and the continuous HRD score."""
    rows = []
    for name in MODELS:
        rho, p = stats.spearmanr(scores[name], hrd_score)
        rows.append({"model": name, "spearman_rho": rho, "p_value": p})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Interpretation and sensitivity (training patients, saved folds)
# ---------------------------------------------------------------------------

def classifier_score(classifier, Z):
    """Score of each patient from the z-scored genes (scikit-learn classifier or Keras MLP)."""
    if hasattr(classifier, "decision_function"):
        return classifier.decision_function(np.asarray(Z))
    return classifier(np.asarray(Z, dtype="float32"), training=False).numpy().ravel()


def permutation_importance_auc(classifier, Z, y, genes, n_repeats=5, random_state=42):
    """Drop in ROC-AUC when one gene is shuffled across patients.

    Z is the table of z-scored genes that enters the classifier. A large drop means
    that the model relies on this gene and cannot replace it with a correlated one.
    """
    rng = np.random.default_rng(random_state)
    reference = roc_auc_score(y, classifier_score(classifier, Z))
    shuffled = Z.to_numpy(copy=True)
    drops = {}
    for gene in genes:
        j = Z.columns.get_loc(gene)
        losses = []
        for _ in range(n_repeats):
            shuffled[:, j] = rng.permutation(Z[gene].to_numpy())
            losses.append(reference - roc_auc_score(y, classifier_score(classifier, shuffled)))
        shuffled[:, j] = Z[gene].to_numpy()
        drops[gene] = np.mean(losses)
    return pd.Series(drops, name="auc_drop").sort_values(ascending=False)


def svm_gradient(svm, Z):
    """Gradient of the SVM decision function for each patient (rows) and gene (columns).

    f(z) = sum_i a_i exp(-gamma |z - s_i|^2) + b, so
    df/dz = -2 gamma sum_i a_i K(z, s_i) (z - s_i), with s_i the support vectors.
    """
    Z = np.asarray(Z, dtype=float)
    support, weights = svm.svc_.support_vectors_, svm.svc_.dual_coef_.ravel()
    kernel = np.exp(-svm.gamma_ * cdist(Z, support, "sqeuclidean")) * weights
    return -2 * svm.gamma_ * (kernel.sum(axis=1, keepdims=True) * Z - kernel @ support)


def mlp_gradient(mlp, Z):
    """Gradient of the MLP log-odds for each patient (rows) and gene (columns)."""
    import tensorflow as tf
    inputs = tf.convert_to_tensor(np.asarray(Z, dtype="float32"))
    with tf.GradientTape() as tape:
        tape.watch(inputs)
        proba = mlp(inputs, training=False)
        log_odds = tf.math.log(proba) - tf.math.log1p(-proba)
    return tape.gradient(log_odds, inputs).numpy()


def summarize_gradients(gradients):
    """Mean gradient per gene and model over the folds, and stability of its sign.

    gradients : long table (model, fold, gene, gradient), one mean gradient per fold.
    n_folds counts the folds where the gene was selected; same_sign is the share of
    these folds that agree with the sign of the mean. A gene that is not selected in
    a fold has no effect there, so it counts as 0 in the mean. The rank is given by
    the absolute mean gradient within each model.
    """
    total_folds = gradients["fold"].nunique()
    table = gradients.groupby(["model", "gene"])["gradient"].agg(
        mean_gradient=lambda g: g.sum() / total_folds, n_folds="size",
        same_sign=lambda g: (np.sign(g) == np.sign(g.sum())).mean()).reset_index()
    table["rank"] = table.groupby("model")["mean_gradient"].transform(
        lambda g: g.abs().rank(ascending=False, method="first")).astype(int)
    return table.sort_values(["model", "rank"]).reset_index(drop=True)


def cv_auc_without_genes(name, fit_score, X, y, cv, genes):
    """ROC-AUC of each validation fold with all genes and without `genes`.

    fit_score(name, X_fit, y_fit, X_val) refits one model with its frozen hyperparameters
    and returns the scores of the validation patients. Both versions see the same
    folds, so the comparison is paired, and no test patient is used.
    """
    rows = []
    reduced = X.drop(columns=genes)
    for evaluation, (fit_idx, val_idx) in enumerate(cv):
        for label, table in [("all_genes", X), ("without_genes", reduced)]:
            score = fit_score(name, table.iloc[fit_idx], y.iloc[fit_idx], table.iloc[val_idx])
            rows.append({"evaluation": evaluation, "genes": label,
                         "ROC-AUC": roc_auc_score(y.iloc[val_idx], score), "model": name})
    return pd.DataFrame(rows)


def sensitivity_tests(sensitivity, n_fit, n_val):
    """Corrected paired t-test (without - with the genes) per model, Holm-corrected."""
    rows = []
    for name, table in sensitivity.groupby("model"):
        wide = table.pivot(index="evaluation", columns="genes", values="ROC-AUC")
        test = corrected_paired_ttest(wide["without_genes"] - wide["all_genes"], n_fit, n_val)
        rows.append({"model": name, "auc_all": wide["all_genes"].mean(),
                     "auc_without": wide["without_genes"].mean(), **test})
    tests = pd.DataFrame(rows)
    tests["p_holm"] = multipletests(tests["p_value"], method="holm")[1]
    return tests


# ---------------------------------------------------------------------------
# Pathways
# ---------------------------------------------------------------------------

def read_gmt(path):
    """MSigDB .gmt file -> {gene set name: set of gene symbols}."""
    gene_sets = {}
    for line in Path(path).read_text().splitlines():
        name, _, *genes = line.split("\t")      # name, link, then the genes
        gene_sets[name] = set(genes)
    return gene_sets


def over_representation(top_genes, background, gene_sets, min_size=5):
    """Hypergeometric over-representation test, with Benjamini-Hochberg FDR.

    background is the list of genes given to the model, not the whole genome: these
    genes were pre-selected for their difference between HRD groups, so against the
    genome almost any subset of them would look enriched. Sets with fewer than
    min_size genes in the background are not tested.
    """
    background = set(background)
    top = set(top_genes) & background
    rows = []
    for name, genes in gene_sets.items():
        in_background = genes & background
        if len(in_background) < min_size:
            continue
        overlap = top & in_background
        p = stats.hypergeom.sf(len(overlap) - 1, len(background), len(in_background), len(top))
        rows.append({"pathway": name, "set_in_background": len(in_background), "overlap": len(overlap),
                     "expected": len(top) * len(in_background) / len(background), "p_value": p,
                     "genes": ", ".join(sorted(overlap))})
    table = pd.DataFrame(rows, columns=["pathway", "set_in_background", "overlap", "expected",
                                        "p_value", "genes"])
    table["fdr"] = multipletests(table["p_value"], method="fdr_bh")[1] if len(table) else []
    return table.sort_values("p_value").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Sample composition: proliferation, immune infiltration, stroma, purity
# ---------------------------------------------------------------------------

PROGRAMMES = {
    "Proliferation": ["HALLMARK_E2F_TARGETS", "HALLMARK_G2M_CHECKPOINT"],
    "Immune": ["HALLMARK_INTERFERON_GAMMA_RESPONSE", "HALLMARK_INFLAMMATORY_RESPONSE"],
    "Stroma": ["HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION"],
}


class ProgrammeScores(TransformerMixin, BaseEstimator):
    """Mean z-score of the genes of each programme, one row per patient.

    fit() learns the genes to keep (1 CPM in at least 20 % of the patients, as in the
    preprocessing pipeline) and their mean and SD; transform() applies them. In a
    cross-validation, the validation patients are therefore never used for the
    standardization. The HRD label is not used.
    """

    def __init__(self, gene_sets):
        self.gene_sets = gene_sets

    def fit(self, X, y=None):
        X = X.loc[:, (X >= 1).mean() >= 0.2]
        self.mean_, self.sd_ = X.mean(), X.std()
        return self

    def transform(self, X):
        z = (X[self.mean_.index] - self.mean_) / self.sd_
        scores = {}
        for name, sets in PROGRAMMES.items():
            genes = [gene for gene in z.columns if any(gene in self.gene_sets[s] for s in sets)]
            scores[name] = z[genes].mean(axis=1)
        return pd.DataFrame(scores)


def read_purity(ddr_dir):
    """ABSOLUTE tumour purity of the TCGA-OV patients of the TCGA-DDR resource."""
    ddr_dir = Path(ddr_dir)
    samples = pd.read_csv(ddr_dir / "Samples.tsv", sep="\t", header=None, names=["sample", "cancer"])
    names = [line.strip() for line in (ddr_dir / "Scores.tsv").read_text().splitlines() if line.strip()]
    values = pd.read_csv(ddr_dir / "DDRscores.tsv", sep="\t", header=None, names=names)
    assert len(values) == len(samples), "DDRscores.tsv and Samples.tsv do not match"
    ovarian = samples["cancer"] == "OV"
    purity = pd.Series(values.loc[ovarian, "purity"].to_numpy(), name="purity",
                       index=samples.loc[ovarian, "sample"].str[:12].rename("patient_id"))
    return purity[~purity.index.duplicated()].dropna()


def adjusted_association(y, score, covariates):
    """Odds ratio per SD of a model score for HRD, before and after adjustment.

    Both logistic regressions use the same patients. log_or_change_pct is the relative
    change of the log odds ratio when the covariates are added: a value close to
    -100 % would mean that they explain the whole association.
    """
    data = pd.concat([y.rename("y"), score.rename("score"), covariates], axis=1).dropna()
    data["score"] = (data["score"] - data["score"].mean()) / data["score"].std()

    result = {"n": len(data)}
    log_or = {}
    for label, columns in [("crude", ["score"]), ("adjusted", ["score", *covariates.columns])]:
        fit = sm.Logit(data["y"], sm.add_constant(data[columns])).fit(disp=False)
        low, high = fit.conf_int().loc["score"]
        log_or[label] = fit.params["score"]
        result.update({f"or_{label}": np.exp(log_or[label]), f"ci_low_{label}": np.exp(low),
                       f"ci_high_{label}": np.exp(high), f"p_{label}": fit.pvalues["score"]})
    result["log_or_change_pct"] = 100 * (log_or["adjusted"] / log_or["crude"] - 1)
    return result


def major_stage(figo_stage):
    """'Stage IIIC' -> 3. Returns NaN when the stage is missing."""
    roman = {"I": 1, "II": 2, "III": 3, "IV": 4}
    text = figo_stage.str.replace("Stage ", "", regex=False).str.rstrip("ABC")
    return text.map(roman)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

# Mauve for the comparisons, teal and purple for HRD- and HRD+
CONFUSION_CMAP = LinearSegmentedColormap.from_list("mauve", ["#F7F4F9", "#79528E"])
HRD_CMAP = LinearSegmentedColormap.from_list(
    "hrd", [HRD_COLOURS["HRD-negative"], "white", HRD_COLOURS["HRD-positive"]])


def plot_roc_pr(ax_roc, ax_pr, y, scores, intervals):
    """ROC and precision-recall curves of the three models on the test set."""
    auc = intervals[intervals["metric"] == "ROC-AUC"].set_index("model")
    ap = intervals[intervals["metric"] == "Average precision"].set_index("model")
    for name in MODELS:
        fpr, tpr, _ = roc_curve(y, scores[name])
        precision, recall, _ = precision_recall_curve(y, scores[name])
        ax_roc.plot(fpr, tpr, color=MODEL_COLOURS[name],
                    label=f"{name}  {auc.loc[name, 'estimate']:.2f} "
                          f"[{auc.loc[name, 'ci_low']:.2f}-{auc.loc[name, 'ci_high']:.2f}]")
        ax_pr.plot(recall, precision, color=MODEL_COLOURS[name],
                   label=f"{name}  {ap.loc[name, 'estimate']:.2f}")
    ax_roc.plot([0, 1], [0, 1], "--", color=PALETTE["grey"]["dark"], linewidth=1)
    ax_pr.axhline(np.mean(y), linestyle="--", color=PALETTE["grey"]["dark"], linewidth=1)
    ax_roc.set(xlabel="False positive rate (1 - specificity)", ylabel="True positive rate (sensitivity)",
               title="ROC curves (AUC [95 % CI])")
    ax_pr.set(xlabel="Recall", ylabel="Precision", ylim=(0, 1.02), title="Precision-recall curves (AP)")
    ax_roc.legend(frameon=False, fontsize=9, loc="lower right")
    ax_pr.legend(frameon=False, fontsize=9, loc="lower left")


def plot_confusions(axes, tables):
    """One confusion matrix per model, counts written in the cells."""
    for ax, name in zip(axes, MODELS):
        table = tables[name].to_numpy()
        ax.imshow(table, cmap=CONFUSION_CMAP, vmin=0, vmax=table.sum())
        for (i, j), value in np.ndenumerate(table):
            ax.text(j, i, value, ha="center", va="center", fontsize=13,
                    color="white" if value > table.sum() / 2 else "black")
        ax.set_xticks([0, 1], ["HRD-", "HRD+"])
        ax.set_yticks([0, 1], ["HRD-", "HRD+"])
        ax.set(xlabel="Predicted", ylabel="True", title=name)
        ax.grid(False)


def plot_cv_vs_test(ax, cv_summary, intervals, metric="ROC-AUC"):
    """Repeated cross-validation (mean ± SD) next to the test estimate (95 % CI)."""
    test = intervals[intervals["metric"] == metric].set_index("model")
    for i, name in enumerate(MODELS):
        colour = MODEL_COLOURS[name]
        mean, sd = cv_summary.loc[name, "mean"], cv_summary.loc[name, "std"]
        ax.errorbar(i - 0.12, mean, yerr=sd, fmt="o", capsize=4, color=colour, mfc="white")
        row = test.loc[name]
        ax.errorbar(i + 0.12, row["estimate"],
                    yerr=[[row["estimate"] - row["ci_low"]], [row["ci_high"] - row["estimate"]]],
                    fmt="s", capsize=4, color=colour)
    ax.set_xticks(range(len(MODELS)), MODELS)
    ax.set(ylabel=metric, title=f"{metric}: repeated CV (open) vs test (filled)")


def plot_gene_heatmap(ax, gene_ranking, genes):
    """Mean gradient of a few genes in the three models, with their rank in the cells.

    The gradients are not on the same scale, so each model is divided by its largest
    absolute gradient (all genes included). Returns the image, for the colour bar.
    """
    table = gene_ranking.copy()
    largest = table["mean_gradient"].abs().groupby(table["model"]).transform("max")
    table["relative"] = table["mean_gradient"] / largest
    values = table.pivot(index="gene", columns="model", values="relative").loc[genes, MODELS]
    ranks = table.pivot(index="gene", columns="model", values="rank").loc[genes, MODELS]
    order = values.mean(axis=1).sort_values(ascending=False).index
    values = values.loc[order]
    ranks = ranks.loc[order]

    image = ax.imshow(values, cmap=HRD_CMAP, vmin=-1, vmax=1, aspect="auto")
    for (i, j), rank in np.ndenumerate(ranks.to_numpy()):
        ax.text(j, i, int(rank), ha="center", va="center", fontsize=9,
                color="white" if abs(values.iloc[i, j]) > 0.7 else "black")
    ax.set_xticks(range(len(MODELS)), MODELS)
    ax.set_yticks(range(len(order)), order)
    ax.set_title("Genes in the top 50 of the three models")
    return image


def plot_adjusted_forest(axes, composition):
    """Odds ratio per SD of each model score, before (open) and after (filled) adjustment."""
    for ax, (label, table) in zip(axes, composition.groupby("adjusted_for", sort=False)):
        table = table.set_index("model").loc[MODELS]
        for i, (name, row) in enumerate(table.iterrows()):
            y = len(MODELS) - 1 - i
            for version, shift, face in [("crude", 0.14, "white"), ("adjusted", -0.14, MODEL_COLOURS[name])]:
                value, low, high = row[f"or_{version}"], row[f"ci_low_{version}"], row[f"ci_high_{version}"]
                ax.errorbar(value, y + shift, xerr=[[value - low], [high - value]], fmt="o", capsize=4,
                            color=MODEL_COLOURS[name], mfc=face)
        ax.axvline(1, linestyle="--", color="grey")
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20"])
        ax.minorticks_off()
        ax.set_yticks(range(len(MODELS)), MODELS[::-1])
        ax.set(xlabel="Odds ratio per SD (95 % CI, log scale)", ylim=(-0.6, len(MODELS) - 0.4),
               title=f"{label} (n = {table['n'].iloc[0]})")
    axes[0].plot([], [], "o", color="grey", mfc="white", label="Before adjustment")
    axes[0].plot([], [], "o", color="grey", label="After adjustment")
    axes[0].legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0, -0.2), ncol=2)
