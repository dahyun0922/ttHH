import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

input_file = "results/dnn_multiplicity/multiplicity_auc.csv"
output_dir = Path("figures")
output_dir.mkdir(exist_ok=True)

categories = [
    "nB=2,nNonB=2",
    "nB=2,nNonB=3",
    "nB=2,nNonB=4",
    "nB=3,nNonB=2",
]

with open(input_file, newline="") as f:
    rows = list(csv.DictReader(f))

selected = []
for category in categories:
    matches = [
        row for row in rows
        if row["selection"] == category
        and row["background"] == "HH+ttbar"
    ]
    if len(matches) != 1:
        raise ValueError(f"Missing or ambiguous category: {category}")
    selected.append(matches[0])

basic = [float(row["auc_basic"]) for row in selected]
allpairs = [float(row["auc_allpairs"]) for row in selected]

x = np.arange(len(categories))
width = 0.36

fig, ax = plt.subplots(figsize=(7.0, 4.5))

bars1 = ax.bar(
    x - width / 2, basic, width,
    label="Baseline (8 features)",
    edgecolor="black", linewidth=0.6
)
bars2 = ax.bar(
    x + width / 2, allpairs, width,
    label="All-pairs (20 features)",
    edgecolor="black", linewidth=0.6
)

ax.set_xticks(
    x,
    ["(2, 2)", "(2, 3)", "(2, 4)", "(3, 2)"]
)
ax.set_xlabel("(Number of b-jets, number of non-b-jets)")
ax.set_ylabel("ttHH one-vs-rest ROC-AUC")
ax.set_ylim(0.75, 0.95)

ax.legend(frameon=False, loc="upper left")

for bars in (bars1, bars2):
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.004,
            f"{bar.get_height():.3f}",
            ha="center", fontsize=8
        )

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

fig.tight_layout()

fig.savefig(output_dir / "Fig2_fixed_multiplicity.png", dpi=300)
fig.savefig(output_dir / "Fig2_fixed_multiplicity.pdf")
plt.close(fig)

print("Figure 2 saved in figures/")
