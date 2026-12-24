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
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             roc_auc_score, roc_curve)
from statsmodels.stats.multitest import multipletests

from preprocessing import load_cohort, normalize_log2cpm
from utils_figures import MODEL_COLOURS, PALETTE

MODELS = ["Elastic net", "SVM (RBF)", "MLP"]

# Decision thresholds fixed before the test: probability 0.5 for the elastic net and
# the MLP, decision function 0 for the SVM (same rule as the error analysis of NB04).
THRESHOLDS = {"Elastic net": 0.5, "SVM (RBF)": 0.0, "MLP": 0.5}

METRICS = ["ROC-AUC", "Average precision", "Balanced accuracy", "F1"]
DISTANCE_BINS = [0, 5, 10, 20, np.inf]
DISTANCE_LABELS = ["<5", "5 to <10", "10 to <20", "≥20"]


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
    """The 4 metrics of the decision log for one model."""
    pred = (np.asarray(score) >= threshold).astype(int)
    return {
        "ROC-AUC": roc_auc_score(y, score),
        "Average precision": average_precision_score(y, score),
        "Balanced accuracy": balanced_accuracy_score(y, pred),
        "F1": f1_score(y, pred, zero_division=0),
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


def paired_differences(boot, comparisons, metric="ROC-AUC"):
    """Bootstrap difference of a metric between two models (first minus second).

    The p-value is the two-sided bootstrap p-value (twice the smaller share of
    replicates on one side of 0), then corrected for the number of comparisons
    with Holm's method.
    """
    wide = boot[boot["metric"] == metric].pivot(index="replicate", columns="model", values="score")
    rows = []
    for a, b in comparisons:
        diff = wide[a] - wide[b]
        p = min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))
        rows.append({"comparison": f"{a} - {b}", "metric": metric, "mean_diff": diff.mean(),
                     "ci_low": diff.quantile(0.025), "ci_high": diff.quantile(0.975), "p_value": p})
    table = pd.DataFrame(rows)
    table["p_holm"] = multipletests(table["p_value"], method="holm")[1]
    return table


# ---------------------------------------------------------------------------
# Errors and the genomic cutoff
# ---------------------------------------------------------------------------

def errors_by_distance(y, scores, hrd_score, cutoff=42):
    """Share of misclassified patients (%) by distance of the HRD score from the cutoff."""
    distance = pd.cut((hrd_score - cutoff).abs(), DISTANCE_BINS, right=False, labels=DISTANCE_LABELS)
    table = pd.DataFrame({name: (scores[name] >= THRESHOLDS[name]).astype(int) != y for name in MODELS})
    rates = 100 * table.groupby(distance, observed=False).mean()
    rates["Patients"] = distance.value_counts().reindex(DISTANCE_LABELS)
    return rates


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

def permutation_importance_auc(score_fn, X, y, genes, n_repeats=5, random_state=42):
    """Drop in ROC-AUC when one gene is shuffled across patients.

    score_fn takes a log2 CPM table and returns one score per patient. Shuffling a
    gene before the pipeline is the same as shuffling it after the z-score, because
    the z-score works gene by gene. A large drop means the model relies on the gene.
    """
    rng = np.random.default_rng(random_state)
    reference = roc_auc_score(y, score_fn(X))
    drops = {}
    for gene in genes:
        shuffled = X.copy()
        losses = []
        for _ in range(n_repeats):
            shuffled[gene] = rng.permutation(X[gene].to_numpy())
            losses.append(reference - roc_auc_score(y, score_fn(shuffled)))
        drops[gene] = np.mean(losses)
    return pd.Series(drops, name="auc_drop").sort_values(ascending=False)


def cv_auc_without_genes(pipe, X, y, cv, genes):
    """ROC-AUC of each saved fold with all genes and without `genes`.

    The pipeline keeps its frozen hyperparameters and is refitted in each fold,
    so the comparison is paired and uses no test patient.
    """
    rows = []
    for fold, (fit_idx, val_idx) in enumerate(cv):
        for label, columns in [("All genes", X.columns), ("Without " + "/".join(genes), X.columns.drop(genes))]:
            model = clone(pipe).fit(X.iloc[fit_idx][columns], y.iloc[fit_idx])
            score = continuous_score(model, X.iloc[val_idx][columns])
            rows.append({"fold": fold, "genes": label, "ROC-AUC": roc_auc_score(y.iloc[val_idx], score)})
    return pd.DataFrame(rows)


def major_stage(figo_stage):
    """'Stage IIIC' -> 3. Returns NaN when the stage is missing."""
    roman = {"I": 1, "II": 2, "III": 3, "IV": 4}
    text = figo_stage.str.replace("Stage ", "", regex=False).str.rstrip("ABC")
    return text.map(roman)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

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
        ax.imshow(table, cmap="Greys", vmin=0, vmax=table.sum())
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
