"""Functions shared by notebooks 02, 03 and 04: loading the cohort, normalization,
splitting the patients and the preprocessing pipeline.

Rule followed everywhere: a step that learns something from the data (which genes
to keep, the mean and SD of each gene) is fitted on training patients only.
"""

from pathlib import Path

import anndata
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectKBest, SelectorMixin, f_classif
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import validate_data


# ---------------------------------------------------------------------------
# Loading and normalization
# ---------------------------------------------------------------------------

def load_cohort(h5ad_path):
    """Read the AnnData file of notebook 01.

    Returns the raw counts (patients x genes) and the metadata (one row per patient).
    """
    adata = anndata.read_h5ad(h5ad_path)
    counts = adata.to_df()
    metadata = adata.obs.copy()
    # AnnData stores text columns as "category"; plain text is simpler to work with
    category_columns = metadata.select_dtypes("category").columns
    metadata[category_columns] = metadata[category_columns].astype(object)
    return counts, metadata


def normalize_log2cpm(counts):
    """Raw counts -> log2(CPM + 1), patient by patient.

    CPM = count / total number of reads of the patient x 1,000,000.
    """
    library_size = counts.sum(axis=1)
    cpm = counts.div(library_size, axis=0) * 1e6
    return np.log2(cpm + 1)


# ---------------------------------------------------------------------------
# Splitting the patients
# ---------------------------------------------------------------------------

def make_train_test_split(y, test_size=0.2, random_state=42):
    """Stratified train/test split of the patients (index of y).

    Returns a table with one row per patient: patient_id, partition, HRD_status.
    """
    train_ids, test_ids = train_test_split(
        y.index.to_numpy(), test_size=test_size, stratify=y, random_state=random_state)
    train = pd.DataFrame({"patient_id": train_ids, "partition": "train"})
    test = pd.DataFrame({"patient_id": test_ids, "partition": "test"})
    split = pd.concat([train, test], ignore_index=True)
    split["HRD_status"] = y.loc[split["patient_id"]].to_numpy()
    return split


def make_cv_folds(y_train, n_splits=5, random_state=42):
    """Stratified k-fold on the training patients.

    Returns a table with one row per training patient and the fold in which it is
    used for validation (0 to n_splits - 1).
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = pd.DataFrame({"patient_id": y_train.index, "HRD_status": y_train.to_numpy()})
    folds["fold"] = -1
    for fold, (_, val_idx) in enumerate(skf.split(folds, y_train)):
        folds.loc[val_idx, "fold"] = fold
    return folds


def folds_to_cv(folds):
    """Saved fold table -> list of (fit_idx, val_idx) pairs, usable as cv= in scikit-learn.

    The positions refer to the order of the patients in the fold table.
    """
    cv = []
    for fold in sorted(folds["fold"].unique()):
        is_val = (folds["fold"] == fold).to_numpy()
        cv.append((np.where(~is_val)[0], np.where(is_val)[0]))
    return cv


def load_training_data(h5ad_path, splits_dir):
    """For notebooks 03 and 04: log2 CPM and HRD status of the training patients,
    and the saved cross-validation folds. The test patients are not returned.
    """
    counts, metadata = load_cohort(h5ad_path)
    folds = pd.read_csv(Path(splits_dir) / "cv_folds.csv")
    split = pd.read_csv(Path(splits_dir) / "train_test_split.csv")

    train_ids = folds["patient_id"].to_numpy()
    expected = split.loc[split["partition"] == "train", "patient_id"]
    assert set(train_ids) == set(expected), "Folds and split do not contain the same patients"

    X_train = normalize_log2cpm(counts.loc[train_ids])
    y_train = metadata.loc[train_ids, "HRD_status"].astype(int)
    cv = folds_to_cv(folds)
    return X_train, y_train, cv, train_ids


# ---------------------------------------------------------------------------
# Preprocessing pipeline
# ---------------------------------------------------------------------------

class ExpressionFilter(SelectorMixin, BaseEstimator):
    """Keep the genes with CPM >= min_cpm in at least min_prop of the patients it is
    fitted on (the classic edgeR filter). Input: log2(CPM + 1). Does not use the label.

    Same structure as scikit-learn's VarianceThreshold: fit() decides which genes
    to keep, transform() keeps them.
    """

    def __init__(self, min_cpm=1.0, min_prop=0.2):
        self.min_cpm = min_cpm
        self.min_prop = min_prop

    def fit(self, X, y=None):
        X = validate_data(self, X)                      # also stores the gene names
        threshold = np.log2(self.min_cpm + 1)          # 1 CPM on the log2(CPM + 1) scale
        prop_expressed = (X >= threshold).mean(axis=0)
        self.keep_ = prop_expressed >= self.min_prop
        return self

    def _get_support_mask(self):
        return self.keep_


def gene_variance(X, y=None):
    """Score of option A: variance of each gene. The label y is not used."""
    return np.var(X, axis=0)


def build_preprocessing_pipeline(option="B", n_genes=2000, min_cpm=1.0, min_prop=0.2):
    """log2 CPM -> expression filter -> pre-filtering (option A or B) -> z-score.

    option "A": the n_genes most variable genes (no label).
    option "B": the n_genes most differential genes (F-test HRD+ vs HRD-, uses the label).
    A model can be added as last step: pipe.steps.append(("model", model)).
    """
    if option == "A":
        score = gene_variance
    else:
        score = f_classif
    return Pipeline([
        ("expression_filter", ExpressionFilter(min_cpm=min_cpm, min_prop=min_prop)),
        ("prefilter", SelectKBest(score_func=score, k=n_genes)),
        ("scaler", StandardScaler()),
    ])
