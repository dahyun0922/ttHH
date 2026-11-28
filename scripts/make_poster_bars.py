from pathlib import Path
import json

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results/poster_plots")
OUT.mkdir(parents=True, exist_ok=True)

# Load actual saved results
with open("results/jabdt/full220_results/comparison.json") as f:
    pair = json.load(f)

with open("results/dnn_jabdt_comparison/comparison.json") as f:
    dnn = json.load(f)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "font.size": 18,
    "axes.titlesize": 24,
    "axes.labelsize": 21,
    "xtick.labelsize": 17,
    "ytick.labelsize": 17,
    "pdf.fonttype": 42,
    "savefig.facecolor": "white"
})

NAVY = "#163B5C"
TEAL = "#147D78"
GRAY = "#BFC9D1"
BLUE = "#7099B1"

def save(fig, filename):
    fig.savefig(
        OUT / (filename + ".png"),
        dpi=600,
        bbox_inches="tight",
        facecolor="white"
    )
    fig.savefig(
        OUT / (filename + ".pdf"),
        bbox_inches="tight",
        facecolor="white"
    )
    plt.close(fig)

def style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)

# Figure 1: Higgs pairing
keys = [
    "Closest mass",
    "Minimum deltaR",
    "Maximum pair pT",
    "JABDT"
]
names = [
    "Closest\nmass",
    "Minimum\n" + r"$\Delta R$",
    "Maximum\npair " + r"$p_T$",
    "JABDT"
]
values = [
    100 * pair["methods"][key]["test_accuracy"]
    for key in keys
]

fig, ax = plt.subplots(figsize=(11, 7))
bars = ax.bar(
    names, values,
    color=[GRAY, GRAY, GRAY, TEAL],
    edgecolor=NAVY,
    linewidth=0.8,
    width=0.65
)

ax.set_title("Higgs Candidate Pair Selection", pad=18)
ax.set_ylabel("Pair-selection accuracy (%)")
ax.set_ylim(0, 80)
style(ax)

for bar, value in zip(bars, values):
    ax.text(
        bar.get_x() + bar.get_width()/2,
        value + 1.0,
        f"{value:.2f}%",
        ha="center",
        fontsize=18,
        fontweight="bold"
    )

fig.tight_layout()
save(fig, "fig_pairing_accuracy")

# Figure 2: Classification accuracy
keys = [
    "Reference_allpairs",
    "Pair_closest_mass",
    "Pair_JABDT"
]
names = [
    "Reference\nall-pairs",
    "Closest-mass\npair features",
    "JABDT\npair features"
]
acc = [
    100 * dnn["models"][key]["accuracy"]
    for key in keys
]
auc = [
    dnn["models"][key]["ttHH_auc"]
    for key in keys
]

fig, ax = plt.subplots(figsize=(11, 7))
bars = ax.bar(
    names, acc,
    color=[NAVY, BLUE, TEAL],
    edgecolor=NAVY,
    linewidth=0.8,
    width=0.65
)

ax.set_title("Event Classification Performance", pad=18)
ax.set_ylabel("Classification accuracy (%)")
ax.set_ylim(77.8, 78.5)
style(ax)

for bar, accuracy, area in zip(bars, acc, auc):
    ax.text(
        bar.get_x() + bar.get_width()/2,
        accuracy + 0.018,
        f"{accuracy:.3f}%\nAUC {area:.5f}",
        ha="center",
        fontsize=16
    )

fig.text(
    0.5, 0.015,
    "Note: The vertical axis is truncated to show small differences.",
    ha="center",
    fontsize=12,
    color="#555555"
)

fig.tight_layout(rect=[0, 0.04, 1, 1])
save(fig, "fig_classification_accuracy")

print("SUCCESS: Poster plots generated")
print("Saved in:", OUT.resolve())
