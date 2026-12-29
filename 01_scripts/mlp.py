"""Supervised MLP: training, early stopping and cross-validation."""
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import keras
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, f1_score
from preprocessing import build_preprocessing_pipeline
import anndata as ad
from models import corrected_paired_ttest
from statsmodels.stats.multitest import multipletests

def build_mlp(n_features, hidden_units, dropout, l2, learning_rate, seed=28):
    """Build and compile a binary MLP with specified architecture and regularization"""
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    model = keras.Sequential([keras.Input(shape=(n_features,))], name="HRD_MLP")
    for units in hidden_units:
        model.add(keras.layers.Dense(units, activation="relu", kernel_initializer="he_normal",
                                     kernel_regularizer=keras.regularizers.l2(l2)))
        model.add(keras.layers.Dropout(dropout))
    model.add(keras.layers.Dense(1, activation="sigmoid"))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate), 
                  loss="binary_crossentropy", metrics=[keras.metrics.AUC(name="auc")])
    return model

def make_preprocessor(config):
    """Create shared gene selection and scaling pipeline"""
    return build_preprocessing_pipeline(option="B", n_genes=config["n_genes"], min_prop=.2)

def new_model(X, config, seed):
    """Initialize a fresh MLP model using the imput dimensions and trial configuration"""
    return build_mlp(X.shape[1], config["hidden_units"], config["dropout"], config["l2"], config["learning_rate"], seed)

def fit_final(X, y, config, epochs, seed=28):
    """Fit preprocessing and train a new fresh MLP for a fixed number of epochs"""
    prep = make_preprocessor(config)
    X_fit = prep.fit_transform(X, y).astype("float32")
    model = new_model(X_fit, config, seed)
    model.fit(X_fit, y.to_numpy(), epochs=int(epochs), batch_size=32, verbose=0)
    return prep, model

def find_best_epoch(X_fit, y_fit, config, seed=28):
    """Select the number of epochs using an internal validation set"""
    X_inner, X_stop, y_inner, y_stop = train_test_split(
        X_fit, y_fit, test_size=.2, stratify=y_fit, random_state=seed)
    prep = make_preprocessor(config)
    X_inner = prep.fit_transform(X_inner, y_inner).astype("float32")
    X_stop = prep.transform(X_stop).astype("float32")
    model = new_model(X_inner, config, seed)
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
    history = model.fit(X_inner, y_inner.to_numpy(),
                        validation_data=(X_stop, y_stop.to_numpy()),
                        epochs=150, batch_size=32, callbacks=[stop], verbose=0)
    history = pd.DataFrame(history.history)
    best_epoch = int(history["val_loss"].idxmin()) + 1
    history["epoch"] = np.arange(1, len(history) + 1)
    return best_epoch, history

def evaluate_fold(X, y, fit_idx, val_idx, config, seed=28):
    """Train and evaluate the MLP on one outer cross-validation fold"""
    X_fit, y_fit = X.iloc[fit_idx], y.iloc[fit_idx]
    X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]

    #Select the training duration without using the outer validation fold
    best_epoch, history = find_best_epoch(X_fit, y_fit, config, seed)
    prep, model = fit_final(X_fit, y_fit, config, best_epoch, seed)

    X_val = prep.transform(X_val).astype("float32")
    proba = model.predict(X_val, verbose=0).ravel()
    pred = (proba >= .5).astype(int)
    scores = {"ROC-AUC": roc_auc_score(y_val, proba),
              "Average precision": average_precision_score(y_val, proba),
              "Balanced accuracy": balanced_accuracy_score(y_val, pred),
              "F1": f1_score(y_val, pred, zero_division=0),}
    return scores, proba, best_epoch, model.count_params(), history

def cross_validate_mlp(X, y, cv, config, seed=28):
    """Run cross-validation and collect fold scores, predictions and learning histories"""
    scores, predictions, histories = [], [], []
    for fold, (fit_idx, val_idx) in enumerate(cv):
        metrics, proba, epoch, params, history = evaluate_fold(X, y, fit_idx, val_idx, config, seed+fold)
        scores.append(dict(trial=config["trial"], fold=fold, best_epoch=epoch, n_params=params, **metrics))
        predictions.append(pd.DataFrame(dict(trial=config["trial"], fold=fold,
                                             patient_id=X.index[val_idx], 
                                             HRD_status=y.iloc[val_idx].to_numpy(),
                                             mlp_proba=proba)))
        histories.append(history.assign(trial=config["trial"], fold=fold, best_epoch=epoch))
    return pd.DataFrame(scores), pd.concat(predictions, ignore_index=True), pd.concat(histories, ignore_index=True)

def nested_samples(indices, y, sizes, seed):
    """Draw nested stratified subsets from the training fold"""
    pool = np.array(indices)
    samples = {}

    for n in sorted(sizes, reverse=True):
        if n < len(pool):
            pool, _ = train_test_split(pool, train_size=n, random_state=seed,
                                       stratify=y.iloc[pool])
        samples[n] = np.sort(pool)

    return samples

def learning_curve(X, y, fold, config, sizes, seeds, epochs, path):
    """Vary either the training seed or the sampled patients"""
    fit_idx, val_idx = fold
    X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
    if min(sizes) <= 0 or max(sizes) > len(fit_idx):
        raise ValueError("Check sample sizes against the training fold.")

    # Resume completed fits from the same experiment
    rows = pd.read_csv(path).to_dict("records") if path.exists() else []
    done = {(r["sample_seed"], r["model_seed"], r["n"]) for r in rows}

    fixed = seeds[0]
    pairs = [(fixed, s) for s in seeds] + [(s, fixed) for s in seeds[1:]]

    for sample_seed, model_seed in pairs:
        samples = nested_samples(fit_idx, y, sizes, sample_seed)

        for n, idx in samples.items():
            if (sample_seed, model_seed, n) in done:
                continue

            X_sub, y_sub = X.iloc[idx], y.iloc[idx]
            prep, model = fit_final(X_sub, y_sub, config, epochs, model_seed)

            train = prep.transform(X_sub).astype("float32")
            val = prep.transform(X_val).astype("float32")
            train_p = model(train, training=False).numpy().ravel()
            val_p = model(val, training=False).numpy().ravel()

            rows.append(dict(n=n, sample_seed=sample_seed, model_seed=model_seed,
                             Training=roc_auc_score(y_sub, train_p),
                             Validation=roc_auc_score(y_val, val_p)))
            pd.DataFrame(rows).to_csv(path, index=False)

    return pd.DataFrame(rows)

def compare_auc(table, n_fit, n_val, models=("MLP",),
                references=("Elastic net", "SVM (RBF)")):
    """Apply one Holm correction to all comparisons in this call"""
    rows = []
    for model in models:
        for reference in references:
            delta = table[model] - table[reference]
            result = corrected_paired_ttest(delta, n_fit, n_val)
            result["comparison"] = f"{model} - {reference}"
            result["MLP wins"] = (delta > 0).sum()
            rows.append(result)

    tests = pd.DataFrame(rows)
    tests["p_holm"] = multipletests(tests["p_value"], method="holm")[1]
    return tests

def classification_errors(oof, baseline_oof, cohort_file):
    """Match one out-of-fold prediction per patient and model"""
    audit = oof.merge(baseline_oof, on=["patient_id", "HRD_status"],
                      validate="one_to_one")
    assert len(audit) == len(oof) == len(baseline_oof)
    assert audit.patient_id.is_unique

    cohort = ad.read_h5ad(cohort_file, backed="r")
    audit["HRD_score"] = cohort.obs.loc[audit.patient_id, "HRD_score"].to_numpy()
    cohort.file.close()

    cols = ["elasticnet_proba", "svm_score", "mlp_proba", "HRD_score", "HRD_status"]
    assert audit[cols].notna().all().all()

    errors = pd.DataFrame(index=audit.index)
    errors["Elastic net"] = (audit.elasticnet_proba >= 0.5) != audit.HRD_status
    errors["SVM (RBF)"] = (audit.svm_score >= 0) != audit.HRD_status
    errors["MLP"] = (audit.mlp_proba >= 0.5) != audit.HRD_status

    sets = [set(audit.loc[errors[name], "patient_id"]) for name in errors]
    audit["n_errors"] = errors.sum(axis=1)
    audit["distance"] = (audit.HRD_score - 42).abs()

    common = audit.loc[audit.n_errors == 3].sort_values("distance").copy()
    common["direction"] = np.where(common.HRD_status == 1, "False negative", "False positive")
    return audit, sets, common


def save_final_mlp(X, y, config, epochs, seed, directory):
    """Refit on the development cohort and export the NB07 files"""
    models = directory / "models"
    models.mkdir(parents=True, exist_ok=True)
    prep, model = fit_final(X, y, config, epochs, seed)
    model.save(models / "mlp_model.keras")
    joblib.dump(prep, models / "mlp_preprocessing.joblib")

    genes = pd.DataFrame({"gene": prep.get_feature_names_out()})
    genes.to_csv(directory / "mlp_selected_genes.csv", index=False)

    settings = dict(config, epochs=epochs, seed=seed, batch_size=32,
                    max_epochs=150, patience=15, inner_validation_fraction=0.2,
                    option="B", min_cpm=1.0, min_prop=0.2, threshold=0.5,
                    repeated_cv_seed=43, selection="one-SE", selection_metric="ROC-AUC")
    (directory / "mlp_best_config.json").write_text(json.dumps(settings, indent=2))



"""Figures for NB04, training and statistical tests remain in the notebook."""

from utils_figures import PALETTE, MODEL_COLOURS, save_figure

def plot_architecture(model, directory):
    """F01 - Display the reference network and save its diagram."""
    return keras.utils.plot_model(model,
                           to_file=str(directory / "NB04_F01_architecture.png"),
                           show_shapes=True,
                           show_layer_names=False,
                           show_layer_activations=True,
                           rankdir="LR",
                           dpi=300)


def plot_scores(ax, fold_auc, selected, trials, x, title):
    """Draw one panel of F02 with the five folds and their mean ± SE."""
    scores = fold_auc.loc[trials]
    means = scores.mean(axis=1)

    ax.plot(x, scores, ".", color="grey", alpha=.6)
    ax.errorbar(x, means, yerr=scores.sem(axis=1), fmt="o", capsize=4, color=PALETTE["indigo"]["dark"])

    if selected in trials:
        i = trials.index(selected)
        ax.plot(x[i], means.iloc[i], "*", color="#B42E72", markersize=14, zorder=5)

    ax.set_title(title, fontsize=11)
    ax.set_xticks(x, [f"{value}\n{trial}" for value, trial in zip(x, trials)])
    ax.tick_params(axis="x", labelsize=9)
    ax.margins(x=.15)


def plot_hyperparameters(grid_scores, selected, directory):
    """F02 - Compare the 16 configurations defined in the notebook."""
    fold_auc = grid_scores.pivot(index="trial", columns="fold", values="ROC-AUC")

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=True)
    architecture, dropout, l2, learning_rate, small, reference_ax = axes.flat

    plot_scores(architecture, fold_auc, selected,
                ["M02", "M03", "M01", "M04", "M05"], ["16", "32", "32–16", "64–32", "128–32"], "Architecture")
    plot_scores(dropout, fold_auc, selected,
                ["M06", "M01", "M07"], [0, .3, .5], "Dropout")

    #Logarithmic spacing above 0.0001, with room for zero
    l2.set_xscale("symlog", linthresh=.0001)
    plot_scores(l2, fold_auc, selected,
                ["M08", "M09", "M01", "M10", "M16"], [0, .0001, .001, .01, .03], "L2 regularization")

    plot_scores(learning_rate, fold_auc, selected,
                ["M11", "M01", "M12"], [.0003, .001, .003], "Learning rate")
    plot_scores(small, fold_auc, selected,
                ["M13", "M14"], [.3, .5], "Dropout at L2 = 0.01 · 16 units")
    plot_scores(reference_ax, fold_auc, selected,
                ["M10", "M15"], [.3, .5], "Dropout at L2 = 0.01 · 32–16 units")

    fig.supylabel("ROC-AUC")
    fig.suptitle(f"Grey points = five folds    ·    Blue points = mean ± SE    ·    Pink star = selected {selected}")
    save_figure(fig, "NB04_F02_hyperparameters", directory, width=13, height=7)
    plt.show()


def plot_selection(summary, chosen, threshold, n_folds, directory):
    """F03 - Display the one-SE threshold and selected model."""
    # F03 – Model selection
    ordered = summary.sort_values(["n_params", "trial"])
    labels = ordered["trial"] + "  ·  " + ordered["n_params"].astype(str)
    se = ordered["auc_sd"] / np.sqrt(n_folds)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.errorbar(ordered["auc_mean"], labels, xerr=se, fmt="o", capsize=3, label="Mean ± SE")
    ax.axvline(threshold, linestyle="--", color="grey", label="1-SE threshold")
    ax.plot(chosen.auc_mean, labels.loc[chosen.name], "*", color="#B42E72", markersize=14,
            label=f"Selected {chosen.trial}", zorder=5)

    ax.invert_yaxis()
    ax.set(xlabel="Five-fold ROC-AUC", ylabel="Trial · trainable parameters", title="Model selection")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.11), ncol=3, frameon=False)
    save_figure(fig, "NB04_F03_model_selection", directory, width=8, height=6)
    plt.show()


def plot_learning_curves(history, dropout, directory):
    """F04 - Track training and validation metrics for each fold."""
    #F-04 : Learning curves
    fig, axes = plt.subplots(2, 5, figsize=(15, 5), sharey="row")
    for fold, h in history.groupby("fold"):
        for row, metric in enumerate(["loss", "auc"]):
            ax = axes[row, fold]
            ax.plot(h.epoch, h[metric], marker=".", markersize=3, color=PALETTE["purple"]["dark"], label="Training")
            ax.plot(h.epoch, h["val_"+metric], marker=".", markersize=3, color=PALETTE["orange"]["dark"], label="Inner validation")
            ax.axvline(h.best_epoch.iloc[0], color="grey", linestyle="--")
            ax.set_xlabel("Epoch")
            if fold == 0:
                ax.set_ylabel(metric.upper())
            if row == 0:
                ax.set_title(f"Fold {fold+1}")
    axes[0,0].legend(fontsize=8)
    fig.suptitle(f"Training with dropout rate {dropout} during updates  ·  Validation with dropout off after each epoch")

    save_figure(fig, "NB04_F04_learning_curves", directory, width=15, height=5)
    plt.show()


def plot_gene_count(gene_auc, directory):
    """F04b - Compare gene counts using fold means and SDs."""
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.errorbar(gene_auc.index, gene_auc["mean"], yerr=gene_auc["std"],
                fmt="o-", capsize=4, color=MODEL_COLOURS["MLP"])
    ax.set_xscale("log")
    ax.set_xticks(gene_auc.index, labels=gene_auc.index.astype(str))
    ax.minorticks_off()
    ax.set(xlabel="Number of genes", ylabel="ROC-AUC",
           title="Input size and validation ROC-AUC (mean ± SD)")
    save_figure(fig, "NB04_F04b_genes", directory, width=6, height=3.5)
    plt.show()

def plot_gene_comparison(auc, gene_tests, input_tests, directory):
    """Display ROC-AUC distributions and corrected paired differences."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5))

    colours = [MODEL_COLOURS["Elastic net"], MODEL_COLOURS["SVM (RBF)"],
               PALETTE["green"]["dark"], PALETTE["teal"]["dark"],
               PALETTE["purple"]["dark"]]
    boxes = left.boxplot(auc.to_numpy(), patch_artist=True,
                         medianprops={"color": "black"})
    for box, colour in zip(boxes["boxes"], colours):
        box.set_facecolor(colour)
        box.set_alpha(0.45)

    left.set_xticks(range(1, 6), auc.columns, rotation=20)
    left.set(title="A. Repeated cross-validation", ylabel="ROC-AUC")

    tests = pd.concat([gene_tests, input_tests], ignore_index=True)
    positions = [6, 5, 4, 3, 1, 0]
    right.axvline(0, color="grey", linestyle="--")
    right.axhline(2, color="0.85")

    for y, row in zip(positions, tests.itertuples()):
        colour = "#79528E" if y > 2 else "#147B77"
        right.hlines(y, row.ci_low, row.ci_high, color=colour, linewidth=2)
        right.plot(row.mean_diff, y, "o", color=colour)
        right.text(1.03, y, f"{row.p_holm:.4f}",
                   transform=right.get_yaxis_transform(), va="center")

    right.text(1.03, 1.02, "Holm p", transform=right.transAxes)
    right.set_yticks(positions, tests.comparison, fontsize=9)
    right.set(title="B. Paired differences", ylim=(-0.6, 6.6),
              xlabel="Mean ΔROC-AUC and individual 95% CI")
    fig.suptitle("Holm adjustment was applied separately to the four baseline "
             "comparisons and the two comparisons with MLP 500.", ha="center", fontsize=9)

    save_figure(fig, "NB04_F08_gene_comparison", directory, width=14, height=5)
    plt.show()

def plot_design(design, directory):
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.axis("off")
    ax.set(xlim=(-0.5, 6), ylim=(-0.6, 4.7))

    for y, units in enumerate([(16,), (32,), (32, 16), (64, 32), (128, 32)]):
        trials = design.loc[design.hidden_units.apply(tuple).apply(
            lambda h: h == units), "trial"]
        label = ", ".join(trials)
        if units == (32, 16):
            label = "M01, M06–M12, M15, M16"
        ax.text(-0.4, y, label, va="center", fontsize=9)
        layers = ["500 genes"] + [str(n) for n in units] + ["1 sigmoid"]
        for j, layer in enumerate(layers):
            x = 2 + 1.1 * j
            if j:
                ax.annotate("", (x - .35, y), (x - .75, y),
                            arrowprops=dict(arrowstyle="->", color="#79528E"))
            ax.text(x, y, layer, ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=.4", fc="#E9E3EF", ec="none"))

    ax.set_title("MLP architectures • hidden layers use ReLU")
    save_figure(fig, "NB04_design", directory, width=11, height=4)
    plt.show()


def plot_sample_size(learning, directory):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    panels = [(learning.sample_seed == 10, "Fixed patients • varying training runs"),
              (learning.model_seed == 10, "Fixed training seed • varying patients")]

    for ax, (mask, title) in zip(axes, panels):
        data = learning.loc[mask].groupby("n")
        for metric, colour in zip(["Training", "Validation"], ["#79528E", "#B85C8E"]):
            mean = data[metric].mean()
            sd = data[metric].std()
            ax.plot(mean.index, mean, marker=".", color=colour, label=metric)
            ax.fill_between(mean.index, mean - sd, mean + sd, color=colour, alpha=.15)
        ax.set(title=title, xlabel="Training patients", xticks=sorted(learning.n.unique())[::2])
        ax.tick_params(axis="x", labelsize=8, rotation=45)
        ax.legend()

    axes[0].set_ylabel("ROC-AUC")
    save_figure(fig, "m14_learning_curves", directory, width=12, height=4)
    plt.show()


def plot_paired_auc(paired_auc, directory):
    names = ["Elastic net", "SVM (RBF)", "MLP"]
    paired = paired_auc[names]
    delta = paired[["Elastic net", "SVM (RBF)"]].rsub(paired.MLP, axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(range(3), paired.to_numpy().T, "o-", color="0.7",
                 alpha=.45, ms=3, lw=.8)
    axes[0].plot(range(3), paired.mean(), "o-", color="#79528E", label="Mean")
    axes[0].set_xticks(range(3), names)
    axes[0].set(title="Matched validation folds", ylabel="ROC-AUC")
    axes[0].legend()

    axes[1].boxplot(delta.to_numpy(), patch_artist=True,
                    boxprops=dict(facecolor="#DDD0E8"),
                    medianprops=dict(color="#45275F"))
    axes[1].axhline(0, color="grey", ls="--")
    axes[1].set_xticks([1, 2], ["MLP − Elastic net", "MLP − SVM"])
    axes[1].set(title="Paired differences", ylabel="ΔROC-AUC")
    save_figure(fig, "NB04_F05_baseline_comparison", directory, width=11, height=4)
    plt.show()


def plot_differences(tests, directory):
    fig, ax = plt.subplots(figsize=(8, 2.6))
    x = tests["mean_diff"]
    ax.errorbar(x, [1, 0], xerr=[x - tests.ci_low, tests.ci_high - x],
                fmt="o", capsize=4, color="#79528E")
    ax.axvline(0, ls="--", color="grey")
    labels = [f"{r.comparison}  (Holm p = {r.p_holm:.4f})"
              for r in tests.itertuples()]
    ax.set_yticks([1, 0], labels)
    ax.set(xlabel="Mean ΔROC-AUC and 95% CI", ylim=(-.6, 1.6))
    save_figure(fig, "NB04_F06_statistical_comparison", directory, width=9, height=3)
    plt.show()


def plot_venn(sets, models, directory):
    """Show exclusive counts using a fixed, non-proportional layout"""
    a, b, c = sets
    regions = [
        (-1.22, 0.62, a - b - c), (1.22, 0.62, b - a - c),
        (0, -1.35, c - a - b), (0, 0.90, (a & b) - c),
        (-0.75, -0.51, (a & c) - b), (0.75, -0.51, (b & c) - a),
        (0, 0.02, a & b & c)
    ]
    fig, ax = plt.subplots(figsize=(8, 6))
    centres = [(-0.74, 0.47), (0.74, 0.47), (0, -0.74)]
    labels = [(-1.36, 1.94), (1.36, 1.94), (0, -2.22)]
    colours = ["#775597", "#C05780", "#158478"]

    for i, centre in enumerate(centres):
        ax.add_patch(plt.Circle(centre, 1.2, color=colours[i], alpha=0.20))
        ax.add_patch(plt.Circle(centre, 1.2, fill=False, color=colours[i], lw=1.6))
        ax.text(*labels[i], f"{models[i]}  (n = {len(sets[i])})",
                ha="center", va="center", color=colours[i], weight="bold", fontsize=13)

    for x, y, patients in regions:
        ax.text(x, y, str(len(patients)), ha="center", va="center",
                fontsize=16, weight="bold", color="#302B38")

    ax.set(xlim=(-2.7, 2.7), ylim=(-2.45, 2.20), aspect="equal")
    ax.axis("off")
    ax.set_title(f"Patients misclassified by at least one model (n = {len(a | b | c)})", pad=12)
    save_figure(fig, "NB04_error_venn", directory, width=8, height=6)
    plt.show()


def plot_distance(audit, sets, directory, name="NB04_errors_continuous"):
    """Separate the eight error patterns and stack patients at equal distances"""
    names = ["Elastic net", "RBF-SVM", "MLP"]
    patterns = [(), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]
    errors = pd.DataFrame({i: audit.patient_id.isin(ids) for i, ids in enumerate(sets)})
    fig, ax = plt.subplots(figsize=(12, 7))
    labels = []

    for y, pattern in enumerate(patterns):
        mask = audit.n_errors == len(pattern)
        for i in pattern:
            mask = mask & errors[i]

        group = audit.loc[mask].sort_values("HRD_status")
        label = " + ".join(names[i] for i in pattern) or "All correct"
        labels.append(f"{len(pattern)}    {label}   ({len(group)})")

        counts = group.groupby("distance")
        rank = counts.cumcount()
        size = counts.distance.transform("size")
        offset = (rank - (size - 1) / 2) * np.minimum(0.13, 0.84 / size)
        colours = group.HRD_status.map({0: "#1b8a78", 1: "#8e3fb0"})
        ax.scatter(group.distance, y + offset, c=colours, s=22, edgecolors="none")

    for y in [0.5, 3.5, 6.5]:
        ax.axhline(y, color="#CBC6D4", lw=1)
    for label, colour in [("HRD−", "#1b8a78"), ("HRD+", "#8e3fb0")]:
        ax.scatter([], [], color=colour, label=label)

    ax.set_yticks(range(8), labels)
    ax.set(xlim=(-1, audit.distance.max() + 1), ylim=(-0.6, 7.6),
           xlabel="Absolute distance from the HRD cutoff |score − 42|")
    ax.set_title("Number and identity of models in error", loc="left", pad=18)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2, frameon=False)
    ax.grid(axis="x", alpha=0.2)
    save_figure(fig, name, directory, width=12, height=7)
    plt.show()

def learning_by_fold(X, y, cv, config, epochs=23):
    from sklearn.metrics import roc_auc_score

    sizes = [60, 100, 150, 200, 250]
    rows = []

    for fold, (train, valid) in enumerate(cv, start=1):
        for seed in [10, 20, 30]:
            samples = nested_samples(train, y, sizes, seed)

            for n, idx in samples.items():
                prep, model = fit_final(X.iloc[idx], y.iloc[idx], config,
                                        epochs=epochs, seed=10)
                X_valid = prep.transform(X.iloc[valid]).astype("float32")
                proba = model(X_valid, training=False).numpy().ravel()
                auc = roc_auc_score(y.iloc[valid], proba)
                rows.append(dict(fold=fold, n=n, sample_seed=seed, auc=auc))

    return pd.DataFrame(rows)


def plot_learning_by_fold(curves, directory):
    # Average the three patient draws within each fold first.
    means = curves.pivot_table(index="n", columns="fold", values="auc")
    fig, ax = plt.subplots(figsize=(8, 4.5))

    for fold in means:
        ax.plot(means.index, means[fold], color="#A799BE", alpha=0.65,
                marker=".", label="Individual folds" if fold == 1 else None)

    ax.plot(means.index, means.mean(axis=1), color="#923B68",
            marker="o", linewidth=2.5, label="Five-fold mean")
    ax.set(xlabel="Training patients", ylabel="Validation ROC-AUC",
           xticks=means.index, title="Learning curves across validation folds")
    ax.legend(frameon=False)
    save_figure(fig, "m14_learning_by_fold", directory, width=8, height=4.5)
    plt.show()
    plt.close(fig)