import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

with open("results/dnn_allpairs/comparison.json") as f:
    data = json.load(f)["models"]

models = [
    ("A_basic", "Baseline\n(8 features)"),
    ("B_bb_pairs", "+ b-jet pairs\n(14 features)"),
    ("C_all_pairs", "All-pairs\n(20 features)")
]

labels = [label for _, label in models]
aucs = [data[key]["ttHH_auc"] for key, _ in models]

fig, ax = plt.subplots(figsize=(6.5, 4.5))

x = np.arange(len(models))
bars = ax.bar(x, aucs, width=0.6, edgecolor="black", linewidth=0.8)

ax.set_xticks(x, labels)
ax.set_ylabel("ttHH one-vs-rest ROC-AUC")
ax.set_ylim(0.90, 0.97)
ax.set_title("Classification performance by feature set")

for bar, auc in zip(bars, aucs):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        auc + 0.002,
        f"{auc:.4f}",
        ha="center",
        fontsize=10
    )

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

fig.tight_layout()

fig.savefig("figures/Fig1_feature_comparison.png", dpi=300)
fig.savefig("figures/Fig1_feature_comparison.pdf")
plt.close(fig)

print("Saved: figures/Fig1_feature_comparison.png")
print("Saved: figures/Fig1_feature_comparison.pdf")
