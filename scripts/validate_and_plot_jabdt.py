import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, roc_auc_score
from scipy.stats import binomtest

ROOT = Path("results/dnn_jabdt_comparison")
JROOT = Path("results/jabdt/full220_results")
OUT = Path("results/poster_plots")
OUT.mkdir(parents=True, exist_ok=True)

NAMES = [
    "Reference_allpairs",
    "Pair_closest_mass",
    "Pair_JABDT"
]
LABELS = ["ttHH", "HH", "ttbar"]
DISPLAY = ["All-pairs DNN", "Closest-mass DNN", "JABDT + DNN"]

with open(ROOT / "comparison.json") as f:
    summary = json.load(f)

predictions = {}
for name in NAMES:
    path = ROOT / f"{name}_test_predictions.npz"
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path) as d:
        predictions[name] = {
            "truth": d["truth"].copy(),
            "pred": d["prediction"].copy(),
            "prob": d["probability"].copy()
        }

ref = predictions[NAMES[0]]
mass = predictions[NAMES[1]]
jabdt = predictions[NAMES[2]]

for item in (mass, jabdt):
    assert np.array_equal(ref["truth"], item["truth"])

truth = ref["truth"]
assert len(truth) == 60000

# --------------------------------------------------
# 1. Paired classification validation
# --------------------------------------------------

ref_ok = ref["pred"] == truth
jabdt_ok = jabdt["pred"] == truth

ref_only = int(np.sum(ref_ok & ~jabdt_ok))
jabdt_only = int(np.sum(~ref_ok & jabdt_ok))

delta = jabdt_ok.mean() - ref_ok.mean()

pvalue = binomtest(
    min(ref_only, jabdt_only),
    n=ref_only + jabdt_only,
    p=0.5
).pvalue if ref_only + jabdt_only else 1.0

rng = np.random.default_rng(20261127)
differences = (
    jabdt_ok.astype(np.int8)
    - ref_ok.astype(np.int8)
)

boot = np.empty(3000, dtype=np.float64)
for i in range(len(boot)):
    indices = rng.integers(
        0, len(differences), len(differences)
    )
    boot[i] = differences[indices].mean()

lo, hi = np.percentile(boot, [2.5, 97.5])

print("=== PAIRED CLASSIFICATION VALIDATION ===")
print("Test events:", len(truth))
print("Reference accuracy:", f"{ref_ok.mean():.4%}")
print("JABDT accuracy:", f"{jabdt_ok.mean():.4%}")
print("Difference:", f"{delta:+.4%}")
print("95% bootstrap CI:", f"[{lo:+.4%}, {hi:+.4%}]")
print("Reference only correct:", ref_only)
print("JABDT only correct:", jabdt_only)
print("Exact McNemar p-value:", f"{pvalue:.6g}")

validation = {
    "n_test": int(len(truth)),
    "reference_accuracy": float(ref_ok.mean()),
    "jabdt_accuracy": float(jabdt_ok.mean()),
    "delta_accuracy": float(delta),
    "bootstrap_ci_95": [float(lo), float(hi)],
    "reference_only_correct": ref_only,
    "jabdt_only_correct": jabdt_only,
    "mcnemar_exact_p": float(pvalue)
}
(OUT / "validation.json").write_text(
    json.dumps(validation, indent=2)
)

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "savefig.dpi": 300
})

# --------------------------------------------------
# Plot 1: JABDT pairing accuracy
# --------------------------------------------------

with open(JROOT / "comparison.json") as f:
    pairing = json.load(f)

p_methods = [
    "Closest mass",
    "Minimum deltaR",
    "Maximum pair pT",
    "JABDT"
]
p_display = [
    "Closest mass",
    "Minimum Delta R",
    "Maximum pair pT",
    "JABDT"
]
p_values = [
    100 * pairing["methods"][name]["test_accuracy"]
    for name in p_methods
]

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(
    p_display,
    p_values,
    color=["#9DAAB5", "#9DAAB5", "#9DAAB5", "#216B9A"]
)
ax.set_ylim(0, 80)
ax.set_ylabel("Correct Higgs pair selection (%)")
ax.set_title("Higgs Candidate Reconstruction")
ax.tick_params(axis="x", labelrotation=15)

for bar, value in zip(bars, p_values):
    ax.text(
        bar.get_x() + bar.get_width()/2,
        value + 1,
        f"{value:.2f}%",
        ha="center", va="bottom"
    )

fig.tight_layout()
fig.savefig(OUT / "01_pairing_accuracy.png")
fig.savefig(OUT / "01_pairing_accuracy.pdf")
plt.close(fig)

# --------------------------------------------------
# Plot 2: Event classification metrics
# --------------------------------------------------

metrics = [
    "accuracy",
    "ttHH_recall",
    "ttHH_auc"
]
metric_labels = [
    "Accuracy (%)",
    "ttHH Recall (%)",
    "ttHH ROC-AUC"
]

fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))

for ax, metric, label in zip(
    axes, metrics, metric_labels
):
    values = [
        summary["models"][name][metric]
        for name in NAMES
    ]

    if metric != "ttHH_auc":
        values = [100*v for v in values]

    bars = ax.bar(
        DISPLAY,
        values,
        color=["#9DAAB5", "#79A3BB", "#216B9A"]
    )
    ax.set_title(label)
    ax.tick_params(axis="x", labelrotation=25)

    # Use absolute scales to avoid exaggerating differences.
    if metric == "ttHH_auc":
        ax.set_ylim(0, 1)
        fmt = "{:.5f}"
    else:
        ax.set_ylim(0, 100)
        fmt = "{:.2f}"

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width()/2,
            value + (0.012 if metric == "ttHH_auc" else 1),
            fmt.format(value),
            ha="center",
            fontsize=9
        )

fig.suptitle("Event Classification Performance")
fig.tight_layout()
fig.savefig(OUT / "02_dnn_metrics.png")
fig.savefig(OUT / "02_dnn_metrics.pdf")
plt.close(fig)

# --------------------------------------------------
# Plot 3: JABDT + DNN confusion matrix
# --------------------------------------------------

cm = confusion_matrix(
    truth, jabdt["pred"], labels=[0, 1, 2]
)
cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100

fig, ax = plt.subplots(figsize=(6.5, 5.5))
image = ax.imshow(
    cm_pct, cmap="Blues", vmin=0, vmax=100
)
ax.set_xticks(range(3), LABELS)
ax.set_yticks(range(3), LABELS)
ax.set_xlabel("Predicted process")
ax.set_ylabel("True process")
ax.set_title("JABDT-enhanced DNN")

for i in range(3):
    for j in range(3):
        ax.text(
            j, i,
            f"{cm_pct[i,j]:.1f}%\n({cm[i,j]:,})",
            ha="center", va="center",
            color="white" if cm_pct[i,j] > 50 else "black",
            fontsize=11
        )

fig.colorbar(
    image, ax=ax, label="Row-normalized (%)"
)
fig.tight_layout()
fig.savefig(OUT / "03_jabdt_dnn_confusion.png")
fig.savefig(OUT / "03_jabdt_dnn_confusion.pdf")
plt.close(fig)

# --------------------------------------------------
# Plot 4: Bootstrap delta accuracy
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(7.5, 4.8))
ax.hist(
    boot * 100,
    bins=45,
    color="#79A3BB",
    edgecolor="white"
)
ax.axvline(0, color="#B64C4C", linestyle="--", linewidth=2)
ax.axvline(
    delta * 100,
    color="#216B9A",
    linewidth=2,
    label=f"Observed: {delta*100:+.3f} pp"
)
ax.axvspan(
    lo*100, hi*100,
    color="#216B9A",
    alpha=0.15,
    label=f"95% CI: [{lo*100:+.3f}, {hi*100:+.3f}] pp"
)
ax.set_xlabel(
    "Accuracy difference (JABDT DNN - All-pairs DNN), pp"
)
ax.set_ylabel("Bootstrap samples")
ax.set_title("Paired Accuracy Improvement")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "04_accuracy_bootstrap.png")
fig.savefig(OUT / "04_accuracy_bootstrap.pdf")
plt.close(fig)

print("\nSUCCESS: Poster plots generated")
print("Output directory:", OUT)
