from pathlib import Path
import re
import matplotlib.pyplot as plt
from cycler import cycler

PALETTE = {
    "indigo": {"light": "#cfd6f8", "dark": "#3849a2"},
    "teal":   {"light": "#a8e6dc", "dark": "#1b8a78"},
    "purple": {"light": "#e2a8f0", "dark": "#8e3fb0"},
    "orange": {"light": "#ffcf9e", "dark": "#d46a00"},
    "green":  {"light": "#7ed957", "dark": "#2f7d12"},
    "yellow": {"light": "#fbe38c", "dark": "#a88600"},
    "grey":   {"light": "#e3e3e3", "dark": "#666666"},
}

HRD_COLOURS = {
    "HRD-positive": PALETTE["purple"]["dark"],
    "HRD-negative": PALETTE["teal"]["dark"],
    "Not significant": "#c4c6cc",
}
HRD_LIGHT_COLOURS = {
    "HRD-positive": PALETTE["purple"]["light"],
    "HRD-negative": PALETTE["teal"]["light"],
    "Not significant": PALETTE["grey"]["light"],
}

FIGURE_COLOURS = [PALETTE[name]["dark"] for name in (
    "indigo", "orange", "green", "purple", "teal", "yellow", "grey"
)]

MODEL_COLOURS = {
    "Elastic net": PALETTE["indigo"]["dark"],
    "SVM (RBF)": PALETTE["orange"]["dark"],
    "MLP": PALETTE["green"]["dark"],
    "PCA": PALETTE["grey"]["dark"],
    "Autoencoder": PALETTE["yellow"]["dark"],
}

PROJECT_COLOURS = {
    **PALETTE,
    "preprocessing": PALETTE["indigo"],
    "Q1": PALETTE["teal"],
    "Q2": PALETTE["orange"],
    "Q3": PALETTE["purple"],
    "Q4": PALETTE["green"],
    "Q5": PALETTE["yellow"],
}


def theme_project(base_size=11):
    """Apply the shared style and automatic colour cycle to new figures."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": base_size,
        "axes.titlesize": base_size + 2,
        "axes.titleweight": "bold",
        "axes.titlecolor": PALETTE["indigo"]["dark"],
        "axes.titlepad": 12,
        "axes.labelsize": base_size,
        "axes.labelcolor": "#292929",
        "axes.edgecolor": "#777777",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": cycler(color=FIGURE_COLOURS),
        "axes.grid": False,
        "axes.axisbelow": True,
        "grid.color": "#d9dce5",
        "grid.linewidth": 0.6,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
        "legend.frameon": False,
        "legend.fontsize": base_size - 1,
        "xtick.labelsize": base_size - 1,
        "ytick.labelsize": base_size - 1,
        "xtick.color": "#444444",
        "ytick.color": "#444444",
        "lines.linewidth": 1.8,
        "patch.facecolor": PALETTE["indigo"]["dark"],
        "boxplot.boxprops.color": PALETTE["indigo"]["dark"],
        "boxplot.medianprops.color": PALETTE["indigo"]["dark"],
        "boxplot.flierprops.markerfacecolor": PALETTE["orange"]["light"],
        "boxplot.flierprops.markeredgecolor": PALETTE["orange"]["dark"],
    })


def save_figure(fig, name, directory, width=10, height=6, dpi=300):
    """Save a figure as a 300 dpi PNG on a white background."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    fig.set_size_inches(width, height)
    fig.tight_layout()
    path = folder / f"{name}.png"
    fig.savefig(path, dpi=dpi, facecolor="white", bbox_inches="tight")
    return path


_ACRONYMS = (
    "TNFA", "NFKB", "MTORC1", "MTOR", "KRAS", "IL6", "IL2", "JAK",
    "STAT3", "STAT5", "DNA", "RNA", "ATP", "TCA", "G2M", "E2F", "MYC",
    "UV", "P53", "TGF", "PI3K", "AKT", "WNT", "NMDA", "AMPA", "GABA",
    "ROS", "UPR", "MHC", "ECM", "GPCR", "ERK", "MAPK", "CREB"
)


def clean_set_name(label, max_char=60):
    """Make an MSigDB-style pathway name readable, retaining common acronyms.

    Example: HALLMARK_DNA_REPAIR -> DNA repair
    """
    text = str(label)
    if re.fullmatch(r"[A-Z0-9_]+", text):
        text = re.sub(r"^(HALLMARK|GOBP|GOCC|GOMF|REACTOME|KEGG|SYNGO|WP)_", "", text)
        text = text.replace("_", " ").lower()
        for acronym in _ACRONYMS:
            text = re.sub(rf"\b{re.escape(acronym.lower())}\b", acronym, text)
        text = text[0].upper() + text[1:] if text else text
    if len(text) > max_char:
        text = text[: max_char - 3] + "..."
    return text


def clean_result_names(table, column="Term", max_char=60):
    """Python/pandas counterpart of clean_result_names() for enrichment tables."""
    cleaned = table.copy()
    if column in cleaned.columns:
        cleaned[column] = cleaned[column].map(lambda x: clean_set_name(x, max_char))
    return cleaned
