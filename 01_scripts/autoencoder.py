"""Dense autoencoders, training and reconstruction diagnostics for NB06."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from utils_figures import save_figure
import keras

from keras import layers, regularizers

# The default architecture reproduces the original network.
def build_autoencoder(input_dim, latent_dim, noise_std, learning_rate=1e-3, l2_strength=1e-4,
                      hidden_units=(128, 64)):
    penalty = regularizers.l2(l2_strength)
    inputs = keras.Input(shape=(input_dim,), name="expression")
    x = layers.GaussianNoise(noise_std, name="input_noise")(inputs)
    for units in hidden_units:
        x = layers.Dense(units, activation="relu", kernel_regularizer=penalty)(x)

    latent = layers.Dense(latent_dim, activation="linear", name="latent")(x)
    x = latent
    for units in reversed(hidden_units):
        x = layers.Dense(units, activation="relu", kernel_regularizer=penalty)(x)

    outputs = layers.Dense(input_dim, activation="linear", name="reconstruction")(x)

    autoencoder = keras.Model(inputs, outputs, name="autoencoder")
    encoder = keras.Model(inputs, latent, name="encoder")
    autoencoder.compile(optimizer = keras.optimizers.Adam(learning_rate=learning_rate),
                        loss = keras.losses.MeanSquaredError(),
                        metrics = [keras.metrics.MeanSquaredError(name="mse")])
    return autoencoder, encoder


#Reconstruct clean inputs as Gaussian noise is only active during training
def fit_autoencoder(model, X_train, X_val, epochs=200, batch_size=32, patience=15):
    early_stopping = keras.callbacks.EarlyStopping(monitor="val_mse",
                                                   mode="min",
                                                   patience=patience,
                                                   restore_best_weights=True)
    return model.fit(X_train, X_train, 
                     validation_data=(X_val, X_val),
                     epochs=epochs,
                     batch_size=batch_size,
                     callbacks=[early_stopping],
                     shuffle=True,
                     verbose=0)


#Save trained models, learning history and latent representations
def save_autoencoder_run(autoencoder, encoder, history, run_dir, X_train, X_val, train_ids, val_ids):
    run_dir.mkdir(parents=True, exist_ok=True)
    autoencoder.save(run_dir / "autoencoder.keras")
    encoder.save(run_dir / "encoder.keras")
    pd.DataFrame(history.history).to_csv(run_dir / "history.csv", index=False)

    #Extract latent representations
    for name, X, ids in [("train", X_train, train_ids), ("val", X_val, val_ids)]:
        Z = encoder(X, training=False).numpy()
        pd.DataFrame(Z, index=ids, columns=[f"z{i+1}" for i in range(Z.shape[1])]).to_csv(run_dir / f"latent_{name}.csv")


def run_autoencoder(X_train, X_val, train_ids, val_ids, directory, architecture,
                    hidden_units, dim, noise_std, seed, epochs, batch_size, patience):
    """Reuse a completed run or train and save it once."""
    name = f"{architecture}_z{dim}_noise{noise_std}_seed{seed}"
    folder = directory / name
    result = folder / "result.csv"
    if result.exists():
        return pd.read_csv(result).iloc[0].to_dict()

    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    model, encoder = build_autoencoder(X_train.shape[1], dim, noise_std,
                                       hidden_units=hidden_units)
    fit = fit_autoencoder(model, X_train, X_val, epochs, batch_size, patience)
    save_autoencoder_run(model, encoder, fit, folder, X_train, X_val, train_ids, val_ids)

    history = pd.DataFrame(fit.history)
    clean = model(X_val, training=False).numpy()
    clean_mse = float(np.mean((clean - X_val)**2))

    row = dict(run=name, architecture=architecture, latent_dim=dim,
               noise_std=noise_std, seed=seed, n_params=model.count_params(),
               epochs=len(history), best_epoch=int(history.val_mse.idxmin()) + 1,
               first_val_mse=history.val_mse.iloc[0], clean_val_mse=clean_mse)
    pd.DataFrame([row]).to_csv(result, index=False)
    return row


def plot_history(history, name, directory):
    epochs = np.arange(1, len(history) + 1)
    best = int(history["val_mse"].argmin()) + 1
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, metric, title in zip(axes, ["loss", "mse"],
                                 ["Loss including L2", "Reconstruction MSE"]):
        ax.plot(epochs, history[metric], label="Training", color="#79528E")
        ax.plot(epochs, history["val_" + metric], label="Validation", color="#B85C8E")
        ax.axvline(best, color="grey", ls="--", label="Best validation MSE")
        ax.set(xlabel="Epoch", ylabel=title)
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=8)
    fig.suptitle(name)
    save_figure(fig, name + "_history", directory, width=11, height=4)
    plt.show()
    plt.close(fig)



def plot_architectures(architectures, directory):
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.axis("off")
    ax.set(xlim=(-2.2, 11), ylim=(-.7, 2.9))
    for y, (name, widths) in enumerate(architectures.items()):
        labels = ["2000", *widths, "z", *reversed(widths), "2000"]
        xs = np.linspace(0, 10, len(labels))
        ax.text(-2.1, y, name, va="center")
        for j, (x, label) in enumerate(zip(xs, labels)):
            if j:
                ax.annotate("", (x-.24, y), (xs[j-1]+.24, y),
                            arrowprops=dict(arrowstyle="->", color="#79528E"))
            colour = "#E8AFC6" if label == "z" else "#E9E3EF"
            ax.text(x, y, str(label), ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=.35", fc=colour, ec="none"))
    ax.set_title("Input → ReLU encoder → linear latent space → ReLU decoder → linear reconstruction")
    save_figure(fig, "architecture_comparison", directory, width=13, height=4)
    plt.show()


# NB06 figures
import seaborn as sns

NOISE_COLOURS = {0.: "#493253", .1: "#147D78", .2: "#CA5A7D",
                 .5: "#506EC1", 1.: "#BA681D"}


def plot_mse_summary(table, reference_mse, directory, by="architecture"):
    """Keep the original scale and add a magnified view of the same estimates."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    if by == "architecture":
        colours = {"original": "#933E69", "deeper": "#187C78", "wide_deep": "#5764AC"}
        xlabel = "Latent dimension"
        name = "mse_architectures"
    else:
        colours = dict(zip([2, 4, 8, 16, 24, 32],
                           ["#693D72", "#B24C72", "#BB6928", "#168077", "#5068AE", "#374253"]))
        xlabel = "Training noise SD"
        name = "ae_clean_validation"

    for ax in axes:
        for i, (key, colour) in enumerate(colours.items()):
            group = table.loc[key].sort_index()
            label = str(key).replace("_", " ").capitalize() if by == "architecture" else f"z = {key}"
            ax.errorbar(group.index, group["mean"], yerr=group["std"], color=colour,
                        marker="os^DvP"[i], capsize=3, lw=1.6, ms=5, label=label)
        ax.set(xlabel=xlabel, xticks=group.index, ylabel="Clean validation MSE")
        ax.grid(axis="y", alpha=.2)
        sns.despine(ax=ax)

    axes[0].axhline(reference_mse, color="#807581", ls="--", lw=1.3)
    axes[0].set_ylim(bottom=0)
    axes[0].set_title(f"Full scale  ·  dashed reference = {reference_mse:.3f}")
    axes[1].set_title("Detail  ·  mean ± SD across three seeds")
    axes[1].legend(bbox_to_anchor=(1, 1), loc="upper left", frameon=False)
    save_figure(fig, name, directory, width=12, height=4.6)
    plt.show()
    plt.close(fig)


def plot_capacity(screen, reference_mse, directory):
    table = screen.groupby(["architecture", "latent_dim"]).clean_val_mse.agg(["mean", "std"])
    plot_mse_summary(table, reference_mse, directory)


def plot_noise_grid(data, metric, ylabel, directory):
    """Use a shared y-axis for changes and local scales for absolute MSE."""
    change = metric == "noise_penalty"
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, sharey=change)
    for i, (dim, group) in enumerate(data.groupby("latent_dim")):
        ax = axes.flat[i]
        sns.lineplot(data=group, x="eval_noise", y=metric, hue="noise_std",
                     style="noise_std", palette=NOISE_COLOURS, markers=True,
                     dashes=False, errorbar="sd", err_style="band",
                     err_kws={"alpha": .09}, legend="full" if i == 2 else False, ax=ax)
        ax.set(title=f"z = {dim}", ylabel=ylabel if i % 3 == 0 else "",
               xlabel="Evaluation noise SD", xticks=sorted(group.eval_noise.unique()))
        ax.grid(axis="y", alpha=.2)
        if change:
            ax.axhline(0, color="#786B79", ls="--", lw=1)
        else:
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        sns.despine(ax=ax)

    axes[0, 2].legend(title="Training noise SD", bbox_to_anchor=(1, 1),
                      loc="upper left", frameon=False)
    if not change:
        fig.suptitle("Validation MSE  ·  enlarged view with a separate y-scale per panel")
    save_figure(fig, "ae_" + metric, directory, width=14, height=7)
    plt.show()
    plt.close(fig)


def plot_pca_silhouette(quality, pca_scores, directory):
    data = quality.query('k_choice == "k = 2"')
    baseline = pca_scores.query('k_choice == "k = 2"').drop_duplicates("dim").sort_values("dim")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.lineplot(data=data, x="dim", y="silhouette", hue="noise_std", style="noise_std",
                 palette=NOISE_COLOURS, markers=True, dashes=False, errorbar="sd",
                 err_style="bars", err_kws={"capsize": 3}, legend="full", ax=ax)
    ax.plot(baseline.dim, baseline.silhouette, "k--o", label="PCA")
    ax.set(title="Cluster separation at k = 2", xlabel="Latent dimension",
           ylabel="Silhouette score", xticks=sorted(data.dim.unique()))
    ax.legend(title="Training noise SD", bbox_to_anchor=(1, 1), loc="upper left", frameon=False)
    sns.despine(ax=ax)
    save_figure(fig, "pca_ae_silhouette", directory, width=9, height=4.8)
    plt.show()
    plt.close(fig)


def plot_pca_agreement(scores, pca_scores, directory):
    tables = {}
    for ref in ["HRD status", "Grade"]:
        data = scores.query('k_choice == "k = 2" and reference == @ref')
        baseline = pca_scores.query('k_choice == "k = 2" and reference == @ref')
        table = data.pivot_table(index="noise_std", columns="dim", values="ARI")
        table.index = [f"σ = {s:g}" for s in table.index]
        table.loc["PCA"] = baseline.set_index("dim")["ARI"]
        tables[ref] = table

    limit = max(.001, max(t.abs().max().max() for t in tables.values()))
    cmap = sns.diverging_palette(175, 340, as_cmap=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, (ref, table) in zip(axes, tables.items()):
        sns.heatmap(table, ax=ax, annot=True, fmt=".3f", cmap=cmap, center=0,
                    vmin=-limit, vmax=limit, linewidths=1, cbar=ref == "Grade",
                    cbar_kws={"label": "Adjusted Rand index"})
        ax.set(title=ref, xlabel="Latent dimension", ylabel="")
        ax.tick_params(axis="y", rotation=0)
    save_figure(fig, "pca_ae_biological_agreement", directory, width=12, height=4.6)
    plt.show()
    plt.close(fig)

def plot_noise_penalty(robustness, directory):
    # Average the within-model change in MSE across training seeds.
    data = robustness.loc[robustness["eval_noise"] > 0]
    means = data.groupby(["latent_dim", "noise_std", "eval_noise"])["noise_penalty"].mean()
    changes = 1000 * means.unstack("eval_noise")
    limit = max(abs(changes.min().min()), abs(changes.max().max()))

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    cmap = sns.diverging_palette(185, 345, s=75, l=42, as_cmap=True)

    for ax, dim in zip(axes.flat, sorted(data["latent_dim"].unique())):
        sns.heatmap(changes.loc[dim], ax=ax, cmap=cmap, center=0,
                    vmin=-limit, vmax=limit, annot=True, fmt=".1f",
                    linewidths=1, linecolor="white", cbar=False)
        ax.set(title=f"z = {dim}", xlabel="Evaluation noise SD",
               ylabel="Training noise SD")
        ax.tick_params(axis="y", rotation=0)

    fig.suptitle("Change in validation MSE (× 1,000) relative to clean input")
    save_figure(fig, "noise_penalty_heatmaps", directory, width=13, height=7)
    plt.show()
    plt.close(fig)


def plot_latent_groups(Z, references, labels, directory):
    from plots import plot_embedding
    from utils_figures import HRD_COLOURS

    # Keep the project colours for observed HRD groups only.
    hrd = references.loc[Z.index, "HRD status"]
    hrd_colours = {name: HRD_COLOURS[name] for name in hrd.unique()}
    grade_colours = {"G2": "#B86634", "G3": "#667B9D"}
    cluster_colours = {"Cluster 0": "#414E78", "Cluster 1": "#C45B7C"}

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), sharex=True, sharey=True)
    plot_embedding(axes[0], Z, hrd, hrd_colours, x="z1", y="z2")
    plot_embedding(axes[1], Z, references.loc[Z.index, "Grade"], grade_colours,
                   x="z1", y="z2")
    plot_embedding(axes[2], Z, labels.loc[Z.index], cluster_colours, x="z1", y="z2")

    for ax, title in zip(axes, ["HRD status", "Tumour grade", "K-means clusters"]):
        ax.set_title(title)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  frameon=False, fontsize=9, ncol=1, markerscale=1.4)

    save_figure(fig, "latent_annotations", directory, width=14, height=4.8)
    plt.show()
    plt.close(fig)


def plot_latent_score(Z, metadata, directory):
    fig, ax = plt.subplots(figsize=(6, 5))
    points = ax.scatter(Z["z1"], Z["z2"], c=metadata.loc[Z.index, "HRD_score"],
                        cmap="magma", s=24, alpha=0.85, linewidths=0)
    fig.colorbar(points, ax=ax, label="Genomic HRD score")
    ax.set(xlabel="z1", ylabel="z2", title="Genomic HRD score in the latent space")
    save_figure(fig, "latent_hrd_score", directory, width=6, height=5)
    plt.show()
    plt.close(fig)

def plot_reconstruction_comparison(reconstruction, directory):
    table = reconstruction.pivot(index="noise_std", columns="latent_dim",
                                 values="delta_mse")
    limit = table.abs().max().max()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.heatmap(table, annot=True, fmt=".4f", center=0,
                cmap=sns.diverging_palette(175, 340, as_cmap=True),
                vmin=-limit, vmax=limit, linewidths=1,
                cbar_kws={"label": "ΔMSE (AE/DAE − PCA)"}, ax=ax)
    ax.set(title="Clean reconstruction relative to PCA",
           xlabel="Latent dimension", ylabel="Training noise SD")
    save_figure(fig, "ae_pca_reconstruction", directory, width=9, height=4.5)
    plt.show()
    plt.close(fig)

def evaluate_perturbations(results, X_val, levels, directory):
    from sklearn.metrics import mean_squared_error

    noises = {}
    for seed in range(28, 38):
        rng = np.random.default_rng(seed)
        noises[seed] = rng.normal(size=X_val.shape).astype("float32")

    rows = []
    for row in results.itertuples():
        keras.backend.clear_session()
        path = directory / row.run / "autoencoder.keras"
        model = keras.models.load_model(path, compile=False)
        clean = mean_squared_error(X_val, model(X_val, training=False).numpy())

        for seed, noise in noises.items():
            for sigma in levels:
                if sigma == 0:
                    continue
                inputs = X_val + sigma * noise
                prediction = model(inputs, training=False).numpy()
                mse = mean_squared_error(X_val, prediction)
                rows.append(dict(latent_dim=row.latent_dim, noise_std=row.noise_std,
                                 seed=row.seed, noise_seed=seed, eval_noise=sigma,
                                 clean_mse=clean, mse=mse, noise_penalty=mse-clean))
    return pd.DataFrame(rows)


def plot_noise_changes(robustness, directory):

    # Compute relative MSE increase for each trained model
    data = robustness.query("eval_noise > 0").copy()
    clean_mse = data["mse"] - data["noise_penalty"]
    data["relative_change"] = 100 * data["noise_penalty"] / clean_mse

    # Average across training seeds
    table = data.pivot_table(index=["latent_dim", "noise_std"], columns="eval_noise", values="relative_change")

    # Shared colour scale across latent dimensions
    cmap = sns.light_palette("#A64D79", as_cmap=True)
    vmax = table.max().max()

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))

    for ax, dim in zip(axes.flat, sorted(data["latent_dim"].unique())):

        sns.heatmap(
            table.loc[dim],
            annot=True,
            fmt=".2f",
            cmap=cmap,
            vmin=0,
            vmax=vmax,
            linewidths=1,
            linecolor="white",
            cbar=False,
            ax=ax
        )

        ax.set(
            title=f"z = {dim}",
            xlabel="Evaluation noise SD",
            ylabel="Training noise SD"
        )

        ax.tick_params(axis="y", rotation=0)

    fig.suptitle("Relative increase in reconstruction MSE (%)")

    save_figure(fig, "noise_penalty_heatmaps", directory,
                width=13, height=7)

    plt.show()
    plt.close(fig)

def variation_permutation_test(X, groups, n_perm=999, seed=28):
    X = np.asarray(X, dtype=float)
    centered = X - X.mean(axis=0)
    total = np.sum(centered ** 2)
    values = np.unique(groups)
    if len(values) != 2 or total == 0:
        raise ValueError("Two groups and non-constant profiles are required.")

    mask = np.asarray(groups) == values[0]
    n1 = mask.sum()
    n2 = len(mask) - n1

    def group_variation(selected):
        group_sum = centered[selected].sum(axis=0)
        between = np.sum(group_sum ** 2) * (1 / n1 + 1 / n2)
        return between / total

    observed = group_variation(mask)
    rng = np.random.default_rng(seed)
    null = np.array([group_variation(rng.permutation(mask)) for _ in range(n_perm)])
    p_value = (1 + np.sum(null >= observed)) / (n_perm + 1)
    return observed, null.mean(), p_value

def resample_clusters(X, settings, epochs, widths):
    from clustering import build_unsupervised_preprocessing, run_kmeans
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import adjusted_rand_score
    from itertools import combinations

    partitions = []
    for draw in range(10):
        subset = X.sample(n=322, random_state=100 + draw).sort_index()
        prep = build_unsupervised_preprocessing(settings["n_genes"])
        values = prep.fit_transform(subset).astype("float32")

        keras.backend.clear_session()
        keras.utils.set_random_seed(28)
        model, encoder = build_autoencoder(values.shape[1], 2, 0.2, hidden_units=widths)
        model.fit(values, values, epochs=int(epochs), batch_size=32, verbose=0)
        latent = encoder(values, training=False).numpy()
        if settings["scale_latent"]:
            latent = StandardScaler().fit_transform(latent)
        coords = pd.DataFrame(latent, index=subset.index)
        partitions.append(run_kmeans(coords, 2, random_state=settings["kmeans_seed"]))

    rows = []
    for i, j in combinations(range(10), 2):
        a, b = partitions[i], partitions[j]
        common = a.index.intersection(b.index)
        ari = adjusted_rand_score(a.loc[common], b.loc[common])
        rows.append(dict(draw1=i, draw2=j, shared=len(common), ARI=ari))
    return pd.DataFrame(rows)

def plot_reconstruction_comparison(reconstruction, directory):
    table = reconstruction.pivot(index="noise_std", columns="latent_dim",
                                 values="delta_mse")
    limit = table.abs().max().max()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.heatmap(table, annot=True, fmt=".4f", center=0,
                cmap=sns.diverging_palette(175, 340, as_cmap=True),
                vmin=-limit, vmax=limit, linewidths=1,
                cbar_kws={"label": "ΔMSE (AE/DAE − PCA)"}, ax=ax)
    ax.set(title="Clean reconstruction relative to PCA",
           xlabel="Latent dimension", ylabel="Training noise SD")
    save_figure(fig, "ae_pca_reconstruction", directory, width=9, height=4.5)
    plt.show()
    plt.close(fig)