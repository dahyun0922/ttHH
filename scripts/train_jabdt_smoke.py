import json
from pathlib import Path

import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split

ROOT = Path("results/jabdt")
data = np.load(ROOT / "smoke_pairs.npz")

X = data["X"]
y = data["y"]
groups = data["event_id"]

assert X.shape[1] == 7
assert np.isfinite(X).all()

# Split by EVENT, never by individual jet pair.
events = np.unique(groups)

train_ids, temp_ids = train_test_split(
    events, test_size=0.30, random_state=42
)
val_ids, test_ids = train_test_split(
    temp_ids, test_size=0.50, random_state=42
)

train_mask = np.isin(groups, train_ids)
val_mask = np.isin(groups, val_ids)
test_mask = np.isin(groups, test_ids)

# Each event contributes equal total training weight.
# Positive and negative pairs receive equal weight per event.
weights = np.zeros(len(y), dtype=float)
for event_id in train_ids:
    ids = np.flatnonzero(
        train_mask & (groups == event_id)
    )
    pos = ids[y[ids] == 1]
    neg = ids[y[ids] == 0]
    if len(pos) and len(neg):
        weights[pos] = 0.5 / len(pos)
        weights[neg] = 0.5 / len(neg)
    else:
        weights[ids] = 1.0 / len(ids)

model = HistGradientBoostingClassifier(
    max_iter=150,
    max_leaf_nodes=15,
    learning_rate=0.05,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=42
)

model.fit(
    X[train_mask], y[train_mask],
    sample_weight=weights[train_mask]
)

joblib.dump(model, ROOT / "jabdt_smoke.joblib")

def evaluate(mask):
    xx, yy, gg = X[mask], y[mask], groups[mask]
    scores = model.predict_proba(xx)[:, 1]

    correct = {
        "Closest mass": 0,
        "Minimum deltaR": 0,
        "Maximum pair pT": 0,
        "JABDT": 0
    }
    n_events = 0

    for event_id in np.unique(gg):
        ids = np.flatnonzero(gg == event_id)
        truth = yy[ids]

        if truth.sum() != 1:
            raise RuntimeError(
                f"Invalid truth labels: {event_id}"
            )

        selected = {
            "Closest mass": np.argmin(
                abs(xx[ids, 0] - 125.0)
            ),
            "Minimum deltaR": np.argmin(
                xx[ids, 1]
            ),
            "Maximum pair pT": np.argmax(
                xx[ids, 2]
            ),
            "JABDT": np.argmax(scores[ids])
        }

        for name, index in selected.items():
            correct[name] += int(truth[index] == 1)

        n_events += 1

    return {
        name: correct[name] / n_events
        for name in correct
    }, n_events

val_results, n_val = evaluate(val_mask)
test_results, n_test = evaluate(test_mask)

print("\n=== JABDT SMOKE TEST ===")
print("Training events:", len(train_ids))
print("Validation events:", n_val)
print("Test events:", n_test)

print("\nMethod                 Validation    Test")
print("-" * 46)

for name in test_results:
    print(
        f"{name:<22} "
        f"{val_results[name]:9.2%} "
        f"{test_results[name]:9.2%}"
    )

result = {
    "training_events": len(train_ids),
    "validation_events": n_val,
    "test_events": n_test,
    "validation": val_results,
    "test": test_results,
    "note": (
        "Single ROOT file smoke test. "
        "Event-disjoint splits within that file. "
        "Only events with a true candidate pair included."
    )
}

(ROOT / "smoke_comparison.json").write_text(
    json.dumps(result, indent=2)
)

names = list(test_results)
values = [100 * test_results[n] for n in names]

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.bar(names, values)
ax.set_ylabel("Correct Higgs pair assignment [%]")
ax.set_ylim(0, 100)
ax.set_title("Higgs Pair Selection - Smoke Test")

for i, v in enumerate(values):
    ax.text(i, v + 1, f"{v:.1f}%", ha="center")

fig.tight_layout()
fig.savefig(
    ROOT / "smoke_pairing_comparison.png",
    dpi=300
)
fig.savefig(ROOT / "smoke_pairing_comparison.pdf")
plt.close(fig)

print("\nSUCCESS: JABDT smoke training complete")
