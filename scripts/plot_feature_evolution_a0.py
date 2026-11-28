from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix, accuracy_score

ROOT = Path("results/dnn_feature_evolution")
OUT = Path("results/poster_plots/a0")
OUT.mkdir(parents=True, exist_ok=True)

MODELS = [
    ("Baseline_8", "Baseline DNN", "8 event-level features"),
    ("Reference_allpairs", "All-pairs DNN", "20 features"),
    ("Pair_JABDT", "JABDT-enhanced DNN", "23 features")
]

LABELS = ["ttHH", "HH", "ttbar"]
NAVY = "#163B5C"

CMAP = LinearSegmentedColormap.from_list(
    "poster_teal_navy",
    ["#F0F6F8", "#B3D9D6", "#278A91", NAVY]
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 17,
    "axes.titlesize": 21,
    "axes.labelsize": 18,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
    "svg.fonttype": "none"
})


# Restore original poster font
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["font.weight"] = "normal"
plt.rcParams["mathtext.fontset"] = "dejavusans"

# Preserve text appearance in exported SVG
plt.rcParams["svg.fonttype"] = "path"

fig, axes = plt.subplots(
    1, 3, figsize=(19, 6.5),
    constrained_layout=True
)

reference_truth = None

for ax, (filename, title, description) in zip(axes, MODELS):
    path = ROOT / f"{filename}_test_predictions.npz"

    with np.load(path) as data:
        truth = data["truth"].copy()
        pred = data["prediction"].copy()

    if reference_truth is None:
        reference_truth = truth
    elif not np.array_equal(reference_truth, truth):
        raise RuntimeError("Test event ordering mismatch")

    cm = confusion_matrix(truth, pred, labels=[0, 1, 2])
    pct = cm / cm.sum(axis=1, keepdims=True) * 100
    accuracy = accuracy_score(truth, pred)

    image = ax.imshow(
        pct,
        cmap=CMAP,
        vmin=0,
        vmax=100,
        interpolation="nearest"
    )

    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)

    ax.set_xlabel("Predicted process", labelpad=10)
    ax.set_ylabel("True process", labelpad=10)

    ax.set_title(
        f"{title}\nAccuracy: {accuracy:.2%}",
        fontweight="bold",
        pad=20
    )

    for i in range(3):
        for j in range(3):
            value = pct[i, j]
            ax.text(
                j, i,
                f"{value:.1f}%",
                ha="center",
                va="center",
                fontsize=21,
                fontweight="bold" if i == j else "normal",
                color="white" if value >= 55 else NAVY
            )

    ax.tick_params(length=0)

    print(
        f"{title}: Accuracy={accuracy:.4%}",
        flush=True
    )

colorbar = fig.colorbar(
    image,
    ax=axes,
    shrink=0.74,
    pad=0.02
)
colorbar.set_label(
    "Row-normalized events (%)",
    fontsize=17
)

fig.savefig(
    OUT / "feature_evolution_confusion.png",
    dpi=900,
    facecolor="white"
)
fig.savefig(
    OUT / "feature_evolution_confusion.pdf",
    facecolor="white"
)
fig.savefig(
    OUT / "feature_evolution_confusion.svg",
    format="svg",
    facecolor="white"
)
plt.close(fig)

print("SUCCESS: Poster confusion matrices generated")
print("Output:", OUT)
