"""Reusable functions for notebook 03 (baseline models: elastic net and SVM).

Every model is the preprocessing pipeline of notebook 02 with a classifier added
as the last step. Hyperparameters are tuned with ``GridSearchCV`` on the saved
5-fold cross-validation of the training patients, so that the expression filter,
the gene pre-filtering and the z-score are refitted inside each fold.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC

from preprocessing import build_preprocessing_pipeline

# Metrics computed in every validation fold. ROC-AUC is the main one (decision log):
# it is the one used to choose the hyperparameters.
SCORING = {
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "balanced_accuracy": "balanced_accuracy",
    "f1": "f1",
}
METRIC_NAMES = {
    "roc_auc": "ROC-AUC",
    "average_precision": "Average precision",
    "balanced_accuracy": "Balanced accuracy",
    "f1": "F1",
}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class ScaledRBFSVC(ClassifierMixin, BaseEstimator):
    """SVM with an RBF kernel whose ``gamma`` is given relative to the number of genes.

    With z-scored genes, scikit-learn's default ``gamma="scale"`` equals
    1 / n_genes. Here ``gamma = gamma_factor / n_genes``, so the same grid of
    ``gamma_factor`` values (e.g. 0.1, 1, 10) means the same thing whatever the
    number of genes kept by the pre-filtering.
    """

    def __init__(self, C=1.0, gamma_factor=1.0, random_state=None):
        self.C = C
        self.gamma_factor = gamma_factor
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X)
        self.gamma_ = self.gamma_factor / X.shape[1]
        self.svc_ = SVC(kernel="rbf", C=self.C, gamma=self.gamma_,
                        random_state=self.random_state).fit(X, y)
        self.classes_ = self.svc_.classes_
        self.n_features_in_ = X.shape[1]
        return self

    def decision_function(self, X):
        return self.svc_.decision_function(np.asarray(X))

    def predict(self, X):
        return self.svc_.predict(np.asarray(X))


def build_model_pipeline(model, option="B", n_genes=2000):
    """Preprocessing pipeline of notebook 02 + ``model`` as last step ("model")."""
    pipe = build_preprocessing_pipeline(option, n_genes)
    pipe.steps.append(("model", model))
    return pipe


def elastic_net(random_state=42):
    """Logistic regression with an elastic net penalty (mix of L1 and L2).

    ``l1_ratio`` sets the mix: 1 = pure L1 (lasso), 0 = pure L2 (ridge).
    ``tol=1e-3`` keeps the saga solver fast; a tighter tolerance changed the
    cross-validated AUC by less than 0.01 in our tests.
    """
    return LogisticRegression(solver="saga", l1_ratio=0.5, C=0.1, tol=1e-3,
                              max_iter=5000, random_state=random_state)


# ---------------------------------------------------------------------------
# Tuning
# ---------------------------------------------------------------------------

def one_se_rule(cv_results, metric="roc_auc", simpler=("param_model__C", "param_prefilter__k")):
    """Index of the simplest configuration whose mean score is within one standard
    error of the best one.

    Among the configurations that are statistically as good as the best, we keep
    the most regularized one (smallest C), then the one with the fewest genes.
    """
    mean = np.asarray(cv_results[f"mean_test_{metric}"])
    n_folds = sum(k.startswith("split") and k.endswith(f"_test_{metric}") for k in cv_results)
    per_fold = np.column_stack([cv_results[f"split{f}_test_{metric}"] for f in range(n_folds)])
    best = np.nanargmax(mean)
    # Standard error of the mean over folds. scikit-learn's ``std_test_*`` divides by
    # n (ddof=0); the standard error uses the sample SD (ddof=1).
    threshold = mean[best] - per_fold[best].std(ddof=1) / np.sqrt(n_folds)
    candidates = pd.DataFrame({key: np.asarray(cv_results[key], dtype=float) for key in simpler})
    candidates["mean"] = mean
    candidates = candidates[candidates["mean"] >= threshold]
    return int(candidates.sort_values(list(simpler) + ["mean"],
                                      ascending=[True] * len(simpler) + [False]).index[0])


def tune(pipe, param_grid, X, y, cv, n_jobs=-1):
    """Grid search on the saved folds, all metrics in ``SCORING``, refit with the 1-SE rule."""
    search = GridSearchCV(pipe, param_grid, scoring=SCORING, cv=cv, n_jobs=n_jobs,
                          refit=one_se_rule, return_train_score=False)
    return search.fit(X, y)


def results_table(search):
    """One row per configuration: hyperparameters and mean +/- SD of each metric."""
    res = pd.DataFrame(search.cv_results_)
    params = [c for c in res.columns if c.startswith("param_")]
    out = res[params].rename(columns=lambda c: c.replace("param_", "").split("__")[-1])
    for m in SCORING:
        out[f"{m}_mean"] = res[f"mean_test_{m}"]
        out[f"{m}_sd"] = res[f"std_test_{m}"]
    out["chosen"] = False
    out.loc[search.best_index_, "chosen"] = True
    return out.sort_values("roc_auc_mean", ascending=False)


def fold_scores(search, model_name):
    """Scores of the chosen configuration in each validation fold (long table)."""
    res = search.cv_results_
    i = search.best_index_
    n_folds = sum(k.startswith("split") and k.endswith("_test_roc_auc") for k in res)
    rows = [{"model": model_name, "fold": f, "metric": METRIC_NAMES[m],
             "score": res[f"split{f}_test_{m}"][i]}
            for f in range(n_folds) for m in SCORING]
    return pd.DataFrame(rows)


def corrected_paired_ttest(diff, n_train, n_val):
    """Paired t-test on cross-validation scores, corrected for the overlap of the
    training sets (Nadeau & Bengio, 2003; Bouckaert & Frank, 2004).

    In cross-validation the training sets of the different folds share most of
    their patients, so the scores are not independent and a naive paired t-test is
    far too optimistic. The corrected test inflates the variance of the mean
    difference by ``n_val / n_train``.

    diff : per-evaluation differences of score between two models, computed on the
        same folds (e.g. 5 folds x 5 repeats = 25 values)
    n_train, n_val : number of patients used to fit / to validate in one fold

    Returns the mean difference, its corrected 95 % confidence interval and the
    two-sided p-value.
    """
    from scipy import stats
    diff = np.asarray(diff, dtype=float)
    k = len(diff)
    var = diff.var(ddof=1) * (1 / k + n_val / n_train)
    t = diff.mean() / np.sqrt(var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    half = stats.t.ppf(0.975, df=k - 1) * np.sqrt(var)
    return {"mean_diff": diff.mean(), "ci_low": diff.mean() - half,
            "ci_high": diff.mean() + half, "t": t, "p_value": p}


def summarize(scores):
    """Mean +/- SD across folds, one row per model, one column per metric."""
    agg = scores.groupby(["model", "metric"])["score"].agg(["mean", "std"])
    text = agg.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}", axis=1).unstack()
    return text[[METRIC_NAMES[m] for m in SCORING]]


def best_auc_per_k(search):
    """Best mean AUC (over the other hyperparameters) for each option and k."""
    res = pd.DataFrame(search.cv_results_)
    res["option"] = res["param_prefilter__score_func"].map(lambda f: f.__name__)
    return (res.groupby(["option", "param_prefilter__k"])
               .apply(lambda g: g.loc[g["mean_test_roc_auc"].idxmax(),
                                      ["mean_test_roc_auc", "std_test_roc_auc"]])
               .reset_index()
               .rename(columns={"param_prefilter__k": "n_genes",
                                "mean_test_roc_auc": "auc_mean", "std_test_roc_auc": "auc_sd"}))


# ---------------------------------------------------------------------------
# Elastic net: genes kept by the model
# ---------------------------------------------------------------------------

def elastic_net_coefficients(pipe):
    """Non-zero coefficients of a fitted elastic net pipeline, largest first."""
    names = pipe[:-1].get_feature_names_out()
    coef = pipe.named_steps["model"].coef_.ravel()
    table = pd.DataFrame({"gene": names, "coefficient": coef})
    table = table[table["coefficient"] != 0]
    table["odds_ratio_per_sd"] = np.exp(table["coefficient"])
    return table.reindex(table["coefficient"].abs().sort_values(ascending=False).index)


def selection_frequency(pipe, X, y, cv):
    """In how many folds each gene gets a non-zero coefficient.

    The pipeline (preprocessing + model, same hyperparameters) is refitted on the
    training part of each fold; a gene kept in every fold is a stable choice of
    the model, not an accident of one particular subset of patients.
    """
    from sklearn.base import clone
    counts = pd.Series(dtype=float)
    for fit_idx, _ in cv:
        fitted = clone(pipe).fit(X.iloc[fit_idx], y.iloc[fit_idx])
        genes = elastic_net_coefficients(fitted)["gene"]
        counts = counts.add(pd.Series(1.0, index=genes), fill_value=0)
    return (counts / len(cv)).rename("selection_frequency")
