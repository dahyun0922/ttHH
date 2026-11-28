from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score

D = Path("results/dnn_jabdt_comparison")
B = Path("results/event_bdt")
OUT = Path("results/poster_plots")
OUT.mkdir(parents=True, exist_ok=True)

labels = ["ttHH", "HH", "ttbar"]

models = [
    ("Reference_allpairs", "Baseline DNN"),
    ("Pair_closest_mass", "Closest-mass DNN"),
    ("Pair_JABDT", "JABDT-enhanced DNN")
]

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})

def load_predictions(path):
    with np.load(path) as d:
        y = d["truth"].copy()
        p = d["prediction"].copy()
    return y, p

def draw_cm(ax, truth, pred, title):
    cm = confusion_matrix(
        truth, pred, labels=[0, 1, 2]
    )
    pct = cm / cm.sum(axis=1, keepdims=True) * 100

    image = ax.imshow(
        pct, cmap="Blues", vmin=0, vmax=100
    )

    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    ax.set_xlabel("Predicted process")
    ax.set_ylabel("True process")

    acc = accuracy_score(truth, pred)
    ax.set_title(f"{title}\nAccuracy = {acc:.2%}")

    for i in range(3):
        for j in range(3):
            ax.text(
                j, i, f"{pct[i,j]:.1f}%",
                ha="center", va="center",
                fontsize=13,
                fontweight="bold" if i == j else "normal",
                color="white" if pct[i,j] > 50 else "black"
            )

    return image

fig, axes = plt.subplots(
    1, 3, figsize=(15, 5.1),
    constrained_layout=True
)

for ax, (filename, title) in zip(axes, models):
    truth, pred = load_predictions(
        D / f"{filename}_test_predictions.npz"
    )
    image = draw_cm(ax, truth, pred, title)

fig.colorbar(
    image, ax=axes, shrink=0.78,
    label="Row-normalized events (%)"
)

fig.savefig(
    OUT / "dnn_evolution_confusion.png", dpi=350
)
fig.savefig(
    OUT / "dnn_evolution_confusion.pdf"
)
plt.close(fig)

# Event-classification BDT: supplementary comparison
with np.load(B / "test_predictions.npz") as d:
    truth = d["truth"].copy()
    pred = d["pred"].copy()

fig, ax = plt.subplots(figsize=(6, 5.4))
image = draw_cm(ax, truth, pred, "Event Classification BDT")
fig.colorbar(
    image, ax=ax,
    label="Row-normalized events (%)"
)
fig.tight_layout()
fig.savefig(
    OUT / "event_bdt_confusion.png", dpi=350
)
fig.savefig(
    OUT / "event_bdt_confusion.pdf"
)
plt.close(fig)

print("SUCCESS: Poster confusion matrices generated")
print("Output:", OUT)
