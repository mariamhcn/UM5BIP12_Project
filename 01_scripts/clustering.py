"""Clustering functions for the unsupervised side of the project: notebook 05 (baseline:
PCA + k-means) and notebook 06 (autoencoder + k-means). The figures are in plots.py.

Both notebooks use the same functions, so that PCA and the autoencoder are compared
in exactly the same way, on the same 403 patients:
    preprocessing without the label
    -> embedding (PCA or autoencoder; 2, 8 or 16 dimensions)
    -> k-means clusters -> comparison of the clusters with HRD status and tumour grade.

Rule followed everywhere: the label (HRD status, grade) is never used to build the
embedding or the clusters. It is only used afterwards, to describe them.
"""

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, false_discovery_control, mannwhitneyu
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, completeness_score, homogeneity_score,
                             silhouette_score, v_measure_score)
from sklearn.preprocessing import StandardScaler

from preprocessing import build_preprocessing_pipeline


# ---------------------------------------------------------------------------
# Preprocessing and embeddings
# ---------------------------------------------------------------------------

def build_unsupervised_preprocessing(n_genes=2000):
    """log2 CPM -> expression filter -> the n_genes most variable genes -> z-score.

    This is option A of notebook 02: the gene selection does not use the label,
    which is required for an unsupervised analysis.
    """
    return build_preprocessing_pipeline(option="A", n_genes=n_genes)


def fit_pca(X, n_components=16, random_state=42):
    """Fit a PCA on X (patients x genes, already z-scored).

    Returns the fitted PCA and the coordinates of the patients (PC1, PC2, ...).
    """
    pca = PCA(n_components=n_components, random_state=random_state)
    coordinates = pca.fit_transform(X)
    names = [f"PC{i + 1}" for i in range(n_components)]
    return pca, pd.DataFrame(coordinates, index=X.index, columns=names)


def pca_embedding(X, n_genes=2000, n_components=16, random_state=42):
    """Label-free preprocessing + PCA, fitted on all the patients of X.

    Returns the fitted preprocessing and PCA, and the coordinates of the patients
    (PC1, PC2, ...).
    """
    preprocessing = build_unsupervised_preprocessing(n_genes)
    scaled = preprocessing.fit_transform(X)          # no y: the label is not used
    pca = PCA(n_components=n_components, random_state=random_state).fit(scaled)
    names = [f"PC{i + 1}" for i in range(n_components)]
    Z = pd.DataFrame(pca.transform(scaled), index=X.index, columns=names)
    return preprocessing, pca, Z


# ---------------------------------------------------------------------------
# Which components follow a clinical variable?
# ---------------------------------------------------------------------------

def test_components_vs_group(Z, group):
    """Mann-Whitney test of each component between the two values of group
    (e.g. HRD-negative vs HRD-positive), with Benjamini-Hochberg correction.

    Z: patients x components (DataFrame). group: Series with two values, same patients.
    """
    values = sorted(group.dropna().unique())
    assert len(values) == 2, "group must have exactly two values"
    rows = []
    for component in Z.columns:
        a = Z.loc[group == values[0], component]
        b = Z.loc[group == values[1], component]
        rows.append({"component": component,
                     f"median {values[0]}": a.median(),
                     f"median {values[1]}": b.median(),
                     "p_value": mannwhitneyu(a, b).pvalue})
    table = pd.DataFrame(rows)
    table["p_adjusted"] = false_discovery_control(table["p_value"])   # Benjamini-Hochberg
    return table


# ---------------------------------------------------------------------------
# k-means clustering and comparison with HRD and grade
# ---------------------------------------------------------------------------

def scale_embedding(Z):
    """z-score each dimension of the embedding.

    Without this step, k-means would be driven by the dimensions with the largest spread
    (PC1 for PCA). Notebook 06 does the same on the autoencoder dimensions.
    """
    scaled = StandardScaler().fit_transform(Z)
    return pd.DataFrame(scaled, index=Z.index, columns=Z.columns)


def choose_k(Z, k_values=range(2, 7), random_state=28, n_init=50):
    """Silhouette score and inertia of k-means for each k.

    Silhouette (-1 to 1): how much closer each patient is to its own cluster than to
    the nearest other cluster. Higher = clusters better separated.
    Inertia: sum of squared distances of the patients to their cluster centre (elbow method).
    """
    rows = []
    for k in k_values:
        kmeans = KMeans(n_clusters=k, n_init=n_init, random_state=random_state).fit(Z)
        rows.append({"k": k,
                     "silhouette": silhouette_score(Z, kmeans.labels_),
                     "inertia": kmeans.inertia_})
    return pd.DataFrame(rows)


def run_kmeans(Z, k, random_state=28, n_init=50):
    """k-means with k clusters. Returns one cluster number per patient.

    n_init=50: k-means is run 50 times from different starting points and the best
    run is kept, because one run can end in a poor solution.
    """
    kmeans = KMeans(n_clusters=k, n_init=n_init, random_state=random_state).fit(Z)
    return pd.Series(kmeans.labels_, index=Z.index, name="cluster")


def ari_permutation_test(clusters, reference, n_permutations=1000, random_state=42):
    """Is the agreement between clusters and reference (ARI) higher than by chance?

    The reference labels are shuffled n_permutations times; the p-value is the
    proportion of shuffles that give an ARI at least as high as the observed one.
    """
    rng = np.random.default_rng(random_state)
    observed = adjusted_rand_score(reference, clusters)
    shuffled = [adjusted_rand_score(rng.permutation(reference), clusters)
                for _ in range(n_permutations)]
    p_value = (1 + np.sum(np.array(shuffled) >= observed)) / (1 + n_permutations)
    return observed, p_value


def compare_clusters(clusters, references, n_permutations=1000):
    """Agreement between the clusters and each reference variable (columns of references).

    ARI (adjusted Rand index): do the clusters match the reference, corrected for chance?
        1 = same partition, 0 = no better than random.
    Homogeneity: does each cluster contain only one class (e.g. only HRD-positive)?
    Completeness: are all patients of one class in the same cluster?
    V-measure: balance (harmonic mean) of homogeneity and completeness.
    The three last ones go from 0 to 1.
    """
    rows = []
    for column in references.columns:
        reference = references.loc[clusters.index, column].to_numpy()
        labels = clusters.to_numpy()
        ari, p_value = ari_permutation_test(labels, reference, n_permutations)
        rows.append({"reference": column, "ARI": ari, "permutation_p": p_value,
                     "homogeneity": homogeneity_score(reference, labels),
                     "completeness": completeness_score(reference, labels),
                     "V-measure": v_measure_score(reference, labels)})
    return pd.DataFrame(rows)


def cluster_and_compare(Z, references, k_values=range(2, 7), scale=True,
                        random_state=28, n_permutations=1000):
    """The whole clustering protocol for ONE embedding (PCA or autoencoder).

    1. z-score the embedding dimensions, if scale=True;
    2. find the k with the best silhouette (k_values);
    3. k-means for k = 2 and for this best k;
    4. silhouette, and ARI, homogeneity, completeness and V-measure against each reference.

    The references (HRD status, grade) are only used in step 4.
    Returns (scores, clusters): one row per k kept and per reference, and the
    cluster of each patient for each k kept.
    """
    if scale:
        Z = scale_embedding(Z)
    k_table = choose_k(Z, k_values, random_state=random_state)
    k_best = int(k_table.loc[k_table["silhouette"].idxmax(), "k"])

    scores = []
    clusters = {}
    for k_choice, k in [("k = 2", 2), ("best silhouette", k_best)]:
        labels = run_kmeans(Z, k, random_state=random_state)
        table = compare_clusters(labels, references, n_permutations)
        table.insert(0, "k_choice", k_choice)
        table.insert(1, "k", k)
        table.insert(2, "silhouette", silhouette_score(Z, labels))
        scores.append(table)
        clusters[k_choice] = labels
    return pd.concat(scores, ignore_index=True), pd.DataFrame(clusters)


def first_components(Z, dim):
    """The first dim columns of an embedding (PC1 ... PCdim, or the first latent dimensions)."""
    return Z[Z.columns[:dim]]


def choose_k_by_dim(Z, dims, k_values=range(2, 7), random_state=28):
    """choose_k for the first 2, 8, 16... dimensions of Z (each one z-scored first).
    One row per embedding size and k: dim, k, silhouette, inertia."""
    tables = []
    for dim in dims:
        table = choose_k(scale_embedding(first_components(Z, dim)), k_values, random_state)
        table.insert(0, "dim", dim)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def cluster_and_compare_by_dim(Z, dims, references, k_values=range(2, 7), scale=True,
                               random_state=28, n_permutations=1000):
    """cluster_and_compare for the first 2, 8, 16... dimensions of Z.
    Returns the scores (one row per embedding size, k and reference) and the clusters
    (one row per patient, one column per embedding size and k)."""
    scores = []
    clusters = []
    for dim in dims:
        table, labels = cluster_and_compare(first_components(Z, dim), references, k_values,
                                            scale, random_state, n_permutations)
        table.insert(0, "dim", dim)
        scores.append(table)
        labels.columns = [f"dim{dim}_k=2", f"dim{dim}_best_silhouette"]
        clusters.append(labels)
    return pd.concat(scores, ignore_index=True), pd.concat(clusters, axis=1)


def composition_test(clusters, reference):
    """Contingency table clusters x reference and chi-squared test of independence."""
    table = pd.crosstab(clusters, reference)
    p_value = chi2_contingency(table).pvalue
    return table, p_value
