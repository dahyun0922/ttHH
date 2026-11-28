from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score

ROOT = Path("results/dnn_jabdt_comparison")
BDT = Path("results/event_bdt")
OUT = Path("results/poster_plots/a0")
OUT.mkdir(parents=True, exist_ok=True)

LABELS = ["ttHH", "HH", "ttbar"]

COLORS = [
    "#F0F6F8",
    "#B3D9D6",
    "#278A91",
    "#163B5C"
]

cmap = LinearSegmentedColormap.from_list(
    "poster_teal_navy", COLORS
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 16,
    "axes.titlesize": 22,
    "axes.labelsize": 18,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 600,
    "savefig.facecolor": "white"
})

def load(path):
    with np.load(path) as d:
        return d["truth"], d["prediction"]

def draw(ax, truth, pred, title):
    cm = confusion_matrix(
        truth, pred, labels=[0, 1, 2]
    )
    pct = cm / cm.sum(axis=1, keepdims=True) * 100
    acc = accuracy_score(truth, pred)

    image = ax.imshow(
        pct, cmap=cmap,
        vmin=0, vmax=100,
        interpolation="nearest"
    )

    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("Predicted process", labelpad=12)
    ax.set_ylabel("True process", labelpad=12)
    ax.set_title(
        f"{title}\nAccuracy: {acc:.2%}",
        pad=20,
        fontweight="bold"
    )

    for i in range(3):
        for j in range(3):
            value = pct[i, j]
            ax.text(
                j, i, f"{value:.1f}%",
                ha="center",
                va="center",
                fontsize=20,
                fontweight="bold" if i == j else "normal",
                color="#FFFFFF" if value >= 55 else "#163B5C"
            )

    ax.tick_params(length=0)
    return image

models = [
    ("Reference_allpairs", "Baseline DNN"),
    ("Pair_closest_mass", "Closest-mass DNN"),
    ("Pair_JABDT", "JABDT-enhanced DNN")
]

# Three DNN matrices aligned side by side
fig, axes = plt.subplots(
    1, 3,
    figsize=(19, 6.8),
    constrained_layout=True
)

for ax, (filename, title) in zip(axes, models):
    truth, pred = load(
        ROOT / f"{filename}_test_predictions.npz"
    )
    image = draw(ax, truth, pred, title)

colorbar = fig.colorbar(
    image,
    ax=axes,
    shrink=0.72,
    pad=0.02
)
colorbar.set_label(
    "Row-normalized events (%)",
    fontsize=17
)

fig.savefig(
    OUT / "dnn_evolution_a0.png",
    dpi=600,
    facecolor="white"
)
fig.savefig(
    OUT / "dnn_evolution_a0.pdf",
    facecolor="white"
)
plt.close(fig)

# Event Classification BDT, separate comparison
with np.load(BDT / "test_predictions.npz") as data:
    truth = data["truth"]
    pred = data["pred"]

fig, ax = plt.subplots(
    figsize=(7.5, 6.7),
    constrained_layout=True
)
image = draw(ax, truth, pred, "Event Classification BDT")
cb = fig.colorbar(image, ax=ax, shrink=0.76)
cb.set_label("Row-normalized events (%)")

fig.savefig(
    OUT / "event_bdt_a0.png",
    dpi=600,
    facecolor="white"
)
fig.savefig(
    OUT / "event_bdt_a0.pdf",
    facecolor="white"
)
plt.close(fig)

print("SUCCESS: A0 poster figures generated")
print("Output:", OUT)
