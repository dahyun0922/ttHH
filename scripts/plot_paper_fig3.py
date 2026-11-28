import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

input_file = "results/dnn_weighted_efficiency/fullmc_efficiency.csv"
output_dir = Path("figures")
output_dir.mkdir(exist_ok=True)

with open(input_file, newline="") as f:
    rows = list(csv.DictReader(f))

fig, ax = plt.subplots(figsize=(7.0, 4.5))

for sample, label in [
    ("ttHH", "ttHH"),
    ("HH", "HH"),
    ("ttbar", "ttbar"),
]:
    data = sorted(
        [r for r in rows if r["sample"] == sample],
        key=lambda r: float(r["threshold"])
    )

    thresholds = np.array(
        [float(r["threshold"]) for r in data]
    )
    efficiencies = np.array(
        [100 * float(r["weighted_eff"]) for r in data]
    )

    ax.plot(
        thresholds,
        efficiencies,
        marker="o",
        linewidth=2,
        markersize=6,
        label=label
    )

ax.axvline(
    0.561638,
    color="gray",
    linestyle="--",
    linewidth=1,
    label="80% target cut"
)

ax.set_xlabel("ttHH DNN score threshold")
ax.set_ylabel("Generator-weighted passing efficiency (%)")
ax.set_yscale("log")
ax.set_xlim(0.2, 1.0)
ax.set_ylim(0.1, 110)

ax.legend(frameon=False)
ax.grid(alpha=0.25, which="both")

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.tight_layout()

fig.savefig(output_dir / "Fig3_weighted_efficiency.png", dpi=300)
fig.savefig(output_dir / "Fig3_weighted_efficiency.pdf")
plt.close(fig)

print("Figure 3 saved in figures/")
