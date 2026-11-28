import json
import csv
from pathlib import Path

import numpy as np
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path("results/jabdt")
BASE = ROOT / "official_splits"
OUT = ROOT / "official_results"
OUT.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "pair_mass", "pair_deltaR", "pair_pt",
    "min_btag", "max_btag", "min_jet_pt", "max_jet_pt"
]

METHODS = [
    "Closest mass",
    "Minimum deltaR",
    "Maximum pair pT",
    "JABDT"
]

manifest = json.loads(
    (BASE / "dataset_manifest.json").read_text()
)

def load_split(split):
    xs, ys, gs = [], [], []
    group_offset = 0

    for file_info in manifest[split]:
        path = Path(file_info["pairs"])

        with np.load(path) as d:
            x = d["X"].copy()
            y = d["y"].copy()
            local_groups = d["event_id"].copy()

        if x.ndim != 2 or x.shape[1] != 7:
            raise RuntimeError(f"Invalid features: {path}")
        if not (len(x) == len(y) == len(local_groups)):
            raise RuntimeError(f"Length mismatch: {path}")
        if not np.isfinite(x).all():
            raise RuntimeError(f"Nonfinite features: {path}")

        # Reindex event IDs separately in every file.
        _, inverse = np.unique(
            local_groups, return_inverse=True
        )
        groups = inverse.astype(np.int64) + group_offset
        group_offset += len(np.unique(local_groups))

        xs.append(x)
        ys.append(y)
        gs.append(groups)

    X = np.concatenate(xs)
    Y = np.concatenate(ys)
    G = np.concatenate(gs)

    for eid in np.unique(G):
        indices = np.flatnonzero(G == eid)
        if np.sum(Y[indices]) != 1:
            raise RuntimeError(
                f"{split}: event {eid} has invalid truth labels"
            )

    print(
        f"{split}: events={len(np.unique(G)):,}, "
        f"pairs={len(Y):,}, positive={int(Y.sum()):,}",
        flush=True
    )

    return X, Y, G

train = load_split("train")
val = load_split("val")
test = load_split("test")

Xtr, Ytr, Gtr = train

# Equal total weight for each event.
# For events with negative candidates, give equal
# weight to the positive and negative classes.
weights = np.zeros(len(Ytr), dtype=float)

for event_id in np.unique(Gtr):
    ids = np.flatnonzero(Gtr == event_id)
    pos = ids[Ytr[ids] == 1]
    neg = ids[Ytr[ids] == 0]

    if len(neg):
        weights[pos] = 0.5 / len(pos)
        weights[neg] = 0.5 / len(neg)
    else:
        weights[pos] = 1.0

# Normalize weight scale for the BDT regularization.
weights *= len(weights) / weights.sum()

print("\nTraining JABDT...", flush=True)

model = HistGradientBoostingClassifier(
    max_iter=200,
    max_leaf_nodes=15,
    learning_rate=0.05,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=42
)

model.fit(
    Xtr, Ytr, sample_weight=weights
)

joblib.dump(model, OUT / "jabdt.joblib")

def evaluate(data):
    X, Y, G = data
    score = model.predict_proba(X)[:, 1]

    results = {name: [] for name in METHODS}

    # One entry per EVENT, not per pair.
    for eid in np.unique(G):
        ids = np.flatnonzero(G == eid)
        truth = Y[ids]

        selected = [
            np.argmin(np.abs(X[ids, 0] - 125.0)),
            np.argmin(X[ids, 1]),
            np.argmax(X[ids, 2]),
            np.argmax(score[ids])
        ]

        for name, idx in zip(METHODS, selected):
            results[name].append(int(truth[idx] == 1))

    return {
        name: np.asarray(values, dtype=np.int32)
        for name, values in results.items()
    }

val_correct = evaluate(val)
test_correct = evaluate(test)

print("\n=== JABDT COMPARISON ===", flush=True)
print(f"{'Method':<22} {'Validation':>12} {'Test':>12}")
print("-" * 48)

summary = {}

for name in METHODS:
    va = val_correct[name].mean()
    te = test_correct[name].mean()

    summary[name] = {
        "validation_accuracy": float(va),
        "test_accuracy": float(te)
    }

    print(
        f"{name:<22} {va:>11.2%} {te:>11.2%}",
        flush=True
    )

# Paired bootstrap: identical test events for both methods.
reference = test_correct["Closest mass"]
jabdt = test_correct["JABDT"]
difference = jabdt - reference

rng = np.random.default_rng(20261127)

boot = np.empty(3000, dtype=float)
for i in range(len(boot)):
    indices = rng.integers(
        0, len(difference), size=len(difference)
    )
    boot[i] = difference[indices].mean()

ci_low, ci_high = np.percentile(boot, [2.5, 97.5])
observed = difference.mean()

print("\n=== PAIRED COMPARISON ===", flush=True)
print(f"Test events: {len(difference):,}")
print(f"JABDT - Closest mass: {observed:+.4%}")
print(f"Bootstrap 95% CI: [{ci_low:+.4%}, {ci_high:+.4%}]")
print(
    "JABDT only correct:",
    int(np.sum((jabdt == 1) & (reference == 0)))
)
print(
    "Closest mass only correct:",
    int(np.sum((jabdt == 0) & (reference == 1)))
)

report = {
    "features": FEATURES,
    "train_events": int(len(np.unique(train[2]))),
    "validation_events": int(len(val_correct["JABDT"])),
    "test_events": int(len(test_correct["JABDT"])),
    "methods": summary,
    "paired_comparison": {
        "difference": float(observed),
        "bootstrap_ci_95": [float(ci_low), float(ci_high)]
    },
    "scope": (
        "Only ttHH events with exactly one truth-matched "
        "Higgs pair among selected b-tagged jet candidates. "
        "File-disjoint train/validation/test."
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
            summary[name]["validation_accuracy"],
            summary[name]["test_accuracy"]
        ])

np.savez_compressed(
    OUT / "test_event_correctness.npz",
    **{
        f"method_{i}": test_correct[name]
        for i, name in enumerate(METHODS)
    }
)

fig, ax = plt.subplots(figsize=(9, 5))
values = [
    100 * summary[name]["test_accuracy"]
    for name in METHODS
]

bars = ax.bar(METHODS, values)
ax.set_ylim(0, 100)
ax.set_ylabel("Correct Higgs pair selection (%)")
ax.set_title("JABDT: Independent-file Test Comparison")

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

print("\nSUCCESS: Official JABDT training completed", flush=True)
