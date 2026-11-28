from pathlib import Path
import json
import csv
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures" / "v2"
OUT.mkdir(parents=True, exist_ok=True)

# ── Common paper style ─────────────────────────────
BLUE = "#245B83"
CORAL = "#C95846"
GREEN = "#398B79"
GRAY = "#A6B1BE"
DARK = "#253442"

plt.rcParams.update({
    "font.family": "Nimbus Roman",
    "mathtext.fontset": "stix",
    "font.size": 15,
    "axes.labelsize": 18,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "legend.fontsize": 13,
    "axes.linewidth": 1.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

def finish(fig, ax, name):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", length=5, width=1.1)
    fig.tight_layout(pad=1.4)
    fig.savefig(OUT / f"{name}.png", dpi=600,
                bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf",
                bbox_inches="tight")
    plt.close(fig)
    print("Saved:", name)


# ===================================================
# Fig. 1 — Connected dot plot
# ===================================================
with open(ROOT / "results/dnn_allpairs/comparison.json") as f:
    models = json.load(f)["models"]

keys = ["A_basic", "B_bb_pairs", "C_all_pairs"]
labels = ["Baseline\n(8 features)",
          "+ b-jet pairs\n(14 features)",
          "All-pairs\n(20 features)"]
auc = np.array([models[k]["ttHH_auc"] for k in keys])
x = np.arange(3)

fig, ax = plt.subplots(figsize=(7.2, 4.4))

ax.plot(x, auc, color=GRAY, linewidth=2.5, zorder=2)

for i, (xx, yy) in enumerate(zip(x, auc)):
    color = CORAL if i == 2 else BLUE
    ax.scatter(xx, yy, s=180, color=color,
               edgecolor="white", linewidth=1.8, zorder=4)
    ax.annotate(f"{yy:.4f}", (xx, yy),
                xytext=(0, 17), textcoords="offset points",
                ha="center", fontsize=17, color=DARK)

# Show incremental AUC improvements
for i in [1, 2]:
    delta = auc[i] - auc[i - 1]
    xm = (x[i - 1] + x[i]) / 2
    ym = (auc[i - 1] + auc[i]) / 2

    ax.annotate(
        rf"$\Delta$AUC = +{delta:.4f}",
        (xm, ym),
        xytext=(0, -22),
        textcoords="offset points",
        ha="center",
        fontsize=12,
        color=DARK,
    )

ax.set_xticks(x, labels)
ax.set_xlim(-0.15, 2.15)
ax.set_ylim(0.942, 0.957)
ax.set_ylabel("ttHH one-vs-rest ROC-AUC")
ax.grid(axis="y", alpha=0.17)
ax.set_axisbelow(True)

finish(fig, ax, "Fig1_feature_comparison")


# ===================================================
# Fig. 2 — Horizontal dumbbell plot
# ===================================================
with open(ROOT / "results/dnn_multiplicity/multiplicity_auc.csv",
          newline="") as f:
    rows = list(csv.DictReader(f))

categories = [
    "nB=2,nNonB=2",
    "nB=2,nNonB=3",
    "nB=2,nNonB=4",
    "nB=3,nNonB=2",
]

selected = []
for category in categories:
    matches = [
        r for r in rows
        if r["selection"] == category
        and r["background"] == "HH+ttbar"
    ]
    if len(matches) != 1:
        raise ValueError(f"Missing category: {category}")
    selected.append(matches[0])

basic = np.array([float(r["auc_basic"]) for r in selected])
allpairs = np.array([float(r["auc_allpairs"]) for r in selected])
y = np.arange(len(categories))

fig, ax = plt.subplots(figsize=(7.2, 4.4))

for i in range(len(y)):
    ax.plot([basic[i], allpairs[i]], [y[i], y[i]],
            color=GRAY, linewidth=3, zorder=1)

ax.scatter(basic, y, s=130, color=BLUE,
           edgecolor="white", linewidth=1.2,
           label="Baseline (8 features)", zorder=3)
ax.scatter(allpairs, y, s=130, color=CORAL,
           edgecolor="white", linewidth=1.2,
           label="All-pairs (20 features)", zorder=3)

for i in range(len(y)):
    ax.annotate(f"{basic[i]:.3f}",
                (basic[i], y[i]), xytext=(-10, -16),
                textcoords="offset points",
                ha="right", fontsize=12, color=BLUE)
    ax.annotate(f"{allpairs[i]:.3f}",
                (allpairs[i], y[i]), xytext=(10, 9),
                textcoords="offset points",
                ha="left", fontsize=12, color=CORAL)

# Show AUC improvement for each jet category
for i in range(len(y)):
    delta = allpairs[i] - basic[i]
    midpoint = (basic[i] + allpairs[i]) / 2

    ax.annotate(
        f"+{delta:.3f}",
        (midpoint, y[i]),
        xytext=(0, 11),
        textcoords="offset points",
        ha="center",
        fontsize=12,
        color=DARK,
    )

ax.set_yticks(y, ["(2, 2)", "(2, 3)", "(2, 4)", "(3, 2)"])
ax.invert_yaxis()
ax.set_xlim(0.795, 0.915)
ax.set_ylim(3.45, -0.45)
ax.set_xlabel("ttHH one-vs-rest ROC-AUC")
ax.set_ylabel(r"$(N_{\mathrm{b}},\,N_{\mathrm{non-b}})$")
ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=11)
ax.grid(axis="x", alpha=0.17)
ax.set_axisbelow(True)

finish(fig, ax, "Fig2_fixed_multiplicity")


# ===================================================
# Fig. 3 — Refined efficiency curves
# ===================================================
with open(
    ROOT / "results/dnn_weighted_efficiency/fullmc_efficiency.csv",
    newline=""
) as f:
    rows = list(csv.DictReader(f))

fig, ax = plt.subplots(figsize=(7.2, 4.4))

for sample, color in [
    ("ttHH", BLUE),
    ("HH", CORAL),
    ("ttbar", GREEN),
]:
    data = sorted(
        [r for r in rows if r["sample"] == sample],
        key=lambda r: float(r["threshold"])
    )
    xx = np.array([float(r["threshold"]) for r in data])
    yy = np.array([100 * float(r["weighted_eff"]) for r in data])

    ax.plot(xx, yy, "-o", color=color,
            linewidth=2.6, markersize=8,
            markeredgecolor="white", markeredgewidth=1,
            label=sample, zorder=3)

ax.axvline(0.561638, color=GRAY, linewidth=1.6,
           linestyle="--", zorder=1)

ax.annotate(
    "Test-set 80% target\n"
    "ttHH: 80.43%\n"
    "HH: 3.50%\n"
    "ttbar: 6.55%",
    xy=(0.561638, 80.4277),
    xytext=(0.64, 25),
    textcoords="data",
    fontsize=11,
    color=DARK,
    ha="left",
    va="center",
    arrowprops=dict(
        arrowstyle="-",
        color=GRAY,
        linewidth=1.3,
    ),
)

ax.set_yscale("log")
ax.set_xlim(0.22, 0.98)
ax.set_ylim(0.20, 115)
ax.set_xlabel("ttHH DNN score threshold")
ax.set_ylabel("Generator-weighted passing efficiency (%)")
ax.grid(axis="y", which="major", alpha=0.20)
ax.legend(frameon=False, loc="lower left")

finish(fig, ax, "Fig3_weighted_efficiency")

print("\nAll figures saved in:", OUT)
