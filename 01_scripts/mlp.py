"""Supervised MLP: training, early stopping and cross-validation."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import keras
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, f1_score
from preprocessing import build_preprocessing_pipeline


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



"""Figures for NB04. Training and statistical tests remain in the notebook."""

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


def plot_sample_size(curves, directory):
    """F04c - Compare training and validation AUC by sample size."""
    fig, ax = plt.subplots(figsize=(6, 3.5))

    for label, colour in [("Training", "purple"), ("Validation", "orange")]:
        ax.errorbar(curves.index, curves[label]["mean"], yerr=curves[label]["std"],
                    fmt="o-", capsize=4, color=PALETTE[colour]["dark"], label=label)

    ax.set_xticks(curves.index)
    ax.set(xlabel="Number of training patients", ylabel="ROC-AUC",
           title="Learning curves by training size (mean ± SD)")
    ax.legend()
    save_figure(fig, "NB04_F04c_sample_size", directory, width=6, height=3.5)
    plt.show()


def plot_paired_auc(auc, directory):
    """F05 - Connect scores from the same validation fold."""
    names = ["Elastic net", "SVM (RBF)", "MLP"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5))

    # Each line connects the same validation fold across models
    left.plot(names, auc.T, "o-", color="grey", alpha=.32, markersize=4, linewidth=.9)

    left.plot(names, auc.mean(), "o-", color=PALETTE["purple"]["dark"],
                 linewidth=2.5, label="Mean")
    left.set(title="Matched validation folds", ylabel="ROC-AUC")
    left.legend(frameon=False)

    # Positive differences favour the MLP
    evaluation = np.arange(1, len(auc) + 1)
    right.axhline(0, color="grey", linestyle="--", linewidth=1)
    for name in names[:2]:
        difference = auc["MLP"] - auc[name]
        right.scatter(evaluation, difference, color=MODEL_COLOURS[name],
                        label=f"MLP − {name} ({difference.mean():+.3f})")

    right.set(title="Paired differences", xlabel="Evaluation", ylabel="Δ ROC-AUC")
    right.set_xticks([1, 5, 10, 15, 20, 25])
    right.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.16), fontsize=9)
    save_figure(fig, "NB04_F05_baseline_comparison", directory, width=11, height=5)
    plt.show()


def plot_differences(tests, margin_auc, directory):
    """F06 - Show corrected intervals and the exploratory equivalence margin."""
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.axvspan(-margin_auc, margin_auc, color="#F4D6E6", alpha=.8,
               label=f"Exploratory margin ±{margin_auc:.2f}")
    ax.axvline(0, color="grey", linestyle="--", linewidth=1)

    ax.errorbar(tests["mean_diff"], tests["comparison"],
                xerr=tests["ci_high"] - tests["mean_diff"], fmt="o", capsize=5,
                color=PALETTE["purple"]["dark"], label="Mean difference and 95% CI")

    limit = max(margin_auc, tests[["ci_low", "ci_high"]].abs().max().max())
    ax.set_xlim(-1.12 * limit, 1.12 * limit)
    ax.set_ylim(-.6, 1.6)
    ax.invert_yaxis()
    labels = [f"{name}\nHolm p = {p:.4f}" for name, p in zip(tests.comparison, tests.p_holm)]
    ax.set_yticks([0, 1], labels)
    ax.set_title("MLP versus baseline models")
    ax.set_xlabel("← Favours baseline                  Δ ROC-AUC                  Favours MLP →")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.22), ncol=2, frameon=False, fontsize=9)
    save_figure(fig, "NB04_F06_statistical_comparison", directory, width=9, height=3.6)
    plt.show()


def plot_errors(error_rates, directory):
    """F07 - Compare error rates by distance from the genomic cutoff."""
    names = ["Elastic net", "SVM (RBF)", "MLP"]
    fig, ax = plt.subplots(figsize=(8, 4))
    error_rates[names].plot.bar(ax=ax, color=[MODEL_COLOURS[name] for name in names], rot=0)
    ax.set(xlabel="Absolute distance from the HRD cutoff", ylabel="Misclassified patients (%)",
           title="Out-of-fold classification errors by genomic score")
    ax.legend(frameon=False)
    save_figure(fig, "NB04_F07_errors", directory, width=8, height=4)
    plt.show()


def plot_gene_comparison(comparison_auc, directory):
    """F08 - Repeated CV performance across input sizes."""

    fig, ax = plt.subplots(figsize=(8, 4))

    colours = [MODEL_COLOURS["Elastic net"],
               MODEL_COLOURS["SVM (RBF)"],
               PALETTE["green"]["dark"],
               PALETTE["teal"]["dark"],
               PALETTE["purple"]["dark"]]

    bp = ax.boxplot(comparison_auc, 
                    tick_labels=comparison_auc.columns,
                    patch_artist=True,
                    medianprops={"color": "black"})

    for box, colour in zip(bp["boxes"], colours):
        box.set_facecolor(colour)
        box.set_alpha(.4)

    ax.set_ylabel("ROC-AUC")
    ax.set_title("Repeated cross-validation across input sizes")
    ax.grid(axis="y", alpha=.2)

    save_figure(fig, "NB04_F08_gene_comparison", directory, width=8, height=4)
    plt.show()