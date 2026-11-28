import csv
import json
from pathlib import Path

import joblib
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path("results/jabdt")
BASE = ROOT / "official_splits"
OUT = ROOT / "full220_results"
OUT.mkdir(parents=True, exist_ok=True)

manifest = json.loads(
    (BASE / "dataset_manifest.json").read_text()
)

METHODS = [
    "Closest mass",
    "Minimum deltaR",
    "Maximum pair pT",
    "JABDT"
]

FEATURES = [
    "pair_mass",
    "pair_deltaR",
    "pair_pt",
    "min_btag",
    "max_btag",
    "min_jet_pt",
    "max_jet_pt"
]

def load_split(split):
    xs, ys, gs = [], [], []
    offset = 0

    for item in manifest[split]:
        path = Path(item["pairs"])
        if not path.exists():
            raise RuntimeError(f"Missing file: {path}")

        with np.load(path) as d:
            x = d["X"].copy()
            y = d["y"].copy()
            local = d["event_id"].copy()

        if x.ndim != 2 or x.shape[1] != 7:
            raise RuntimeError(f"Invalid features: {path}")
        if len(x) != len(y) or len(y) != len(local):
            raise RuntimeError(f"Length mismatch: {path}")
        if not np.isfinite(x).all():
            raise RuntimeError(f"Nonfinite values: {path}")
        if len(x) == 0:
            raise RuntimeError(f"Empty dataset: {path}")

        _, inv = np.unique(local, return_inverse=True)
        g = inv.astype(np.int64) + offset
        offset += int(inv.max()) + 1

        xs.append(x)
        ys.append(y)
        gs.append(g)

    X = np.concatenate(xs)
    Y = np.concatenate(ys)
    G = np.concatenate(gs)

    if np.any(G[1:] < G[:-1]):
        raise RuntimeError("Event groups not consecutive")

    positives = np.bincount(
        G, weights=Y, minlength=offset
    )
    if not np.all(positives == 1):
        raise RuntimeError("Each event must have one truth pair")

    print(
        f"{split}: events={offset:,}, "
        f"pairs={len(Y):,}",
        flush=True
    )
    return X, Y, G

train = load_split("train")
val = load_split("val")
test = load_split("test")

Xtr, Ytr, Gtr = train

counts = np.bincount(Gtr)
neg_counts = counts - 1

weights = np.empty(len(Ytr), dtype=np.float64)
positive = Ytr == 1

weights[positive] = np.where(
    neg_counts[Gtr[positive]] > 0, 0.5, 1.0
)
weights[~positive] = (
    0.5 / neg_counts[Gtr[~positive]]
)
weights *= len(weights) / weights.sum()

print("Training JABDT...", flush=True)

model = HistGradientBoostingClassifier(
    max_iter=200,
    max_leaf_nodes=15,
    learning_rate=0.05,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=42
)
model.fit(Xtr, Ytr, sample_weight=weights)
joblib.dump(model, OUT / "jabdt.joblib")

def evaluate(data):
    X, Y, G = data
    score = model.predict_proba(X)[:, 1]

    starts = np.flatnonzero(
        np.r_[True, G[1:] != G[:-1]]
    )
    ends = np.r_[starts[1:], len(G)]

    correct = np.zeros((len(starts), 4), dtype=np.int8)

    for i, (a, b) in enumerate(zip(starts, ends)):
        selected = [
            a + np.argmin(abs(X[a:b, 0] - 125.0)),
            a + np.argmin(X[a:b, 1]),
            a + np.argmax(X[a:b, 2]),
            a + np.argmax(score[a:b])
        ]
        correct[i] = Y[selected]

    return correct

V = evaluate(val)
T = evaluate(test)

print("\n=== FULL 220-FILE JABDT ===")
print("Method                  Validation       Test")

results = {}
for i, name in enumerate(METHODS):
    va = float(V[:, i].mean())
    te = float(T[:, i].mean())
    results[name] = {
        "validation_accuracy": va,
        "test_accuracy": te
    }
    print(f"{name:<22} {va:>10.2%} {te:>10.2%}")

# Paired event-level accuracy difference
diff = (
    T[:, 3].astype(np.int16)
    - T[:, 0].astype(np.int16)
)
rng = np.random.default_rng(20261127)
boot = np.empty(2000)

for i in range(len(boot)):
    idx = rng.integers(0, len(diff), size=len(diff))
    boot[i] = diff[idx].mean()

ci = np.percentile(boot, [2.5, 97.5])
delta = float(diff.mean())

print("\nJABDT minus Closest mass:", f"{delta:+.4%}")
print("Paired bootstrap 95% CI:", ci)
print("Test events:", len(diff))
print(
    "JABDT only correct:",
    int(np.sum((T[:, 3] == 1) & (T[:, 0] == 0)))
)
print(
    "Mass only correct:",
    int(np.sum((T[:, 3] == 0) & (T[:, 0] == 1)))
)

report = {
    "processed_files": {
        split: len(manifest[split])
        for split in ("train", "val", "test")
    },
    "train_events": int(len(np.unique(Gtr))),
    "validation_events": int(len(V)),
    "test_events": int(len(T)),
    "methods": results,
    "paired_delta": delta,
    "paired_ci_95": ci.tolist(),
    "max_events_per_file": 10000,
    "scope": (
        "Conditional pairing accuracy for ttHH events "
        "with exactly one truth-matched Higgs candidate. "
        "File-disjoint splits; maximum 10000 events/file."
    )
}

(OUT / "comparison.json").write_text(
    json.dumps(report, indent=2)
)

with (OUT / "comparison.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "method", "validation_accuracy", "test_accuracy"
    ])
    for name in METHODS:
        writer.writerow([
            name,
            results[name]["validation_accuracy"],
            results[name]["test_accuracy"]
        ])

np.savez_compressed(
    OUT / "test_correctness.npz",
    correctness=T
)

fig, ax = plt.subplots(figsize=(9, 5))
values = [100 * results[n]["test_accuracy"] for n in METHODS]
bars = ax.bar(METHODS, values)
ax.set_ylim(0, 100)
ax.set_ylabel("Correct Higgs pair selection (%)")
ax.set_title("JABDT — 220-file split comparison")

for bar, value in zip(bars, values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 1,
        f"{value:.2f}%",
        ha="center"
    )

fig.tight_layout()
fig.savefig(OUT / "pairing_comparison.png", dpi=300)
fig.savefig(OUT / "pairing_comparison.pdf")
plt.close(fig)

print("\nSUCCESS: FULL JABDT TRAINING COMPLETE", flush=True)
