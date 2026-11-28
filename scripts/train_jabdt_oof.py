import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path("results/jabdt")
DATA = ROOT / "official_splits"
OUT = ROOT / "oof_models"
OUT.mkdir(parents=True, exist_ok=True)

manifest = json.loads(
    (DATA / "dataset_manifest.json").read_text()
)

files = manifest["train"]
assert len(files) == 154, len(files)

N_FOLDS = 5

def load_training(excluded_fold):
    xs = []
    ys = []
    gs = []
    offset = 0

    for file_index, item in enumerate(files):
        if file_index % N_FOLDS == excluded_fold:
            continue

        with np.load(item["pairs"]) as d:
            x = d["X"].copy()
            y = d["y"].copy()
            local = d["event_id"].copy()

        if x.ndim != 2 or x.shape[1] != 7:
            raise RuntimeError("Invalid pair features")

        if len(x) != len(y) or len(y) != len(local):
            raise RuntimeError("Length mismatch")

        if not np.isfinite(x).all():
            raise RuntimeError("Nonfinite pair features")

        _, inverse = np.unique(
            local, return_inverse=True
        )

        groups = inverse.astype(np.int64) + offset
        offset += len(np.unique(local))

        xs.append(x)
        ys.append(y)
        gs.append(groups)

    X = np.concatenate(xs)
    Y = np.concatenate(ys)
    G = np.concatenate(gs)

    counts = np.bincount(G)
    positive_counts = np.bincount(G, weights=Y)

    if not np.all(positive_counts == 1):
        raise RuntimeError("Invalid truth labels")

    neg_counts = counts - 1

    weights = np.empty(len(Y), dtype=np.float64)
    pos = Y == 1

    weights[pos] = np.where(
        neg_counts[G[pos]] > 0, 0.5, 1.0
    )

    weights[~pos] = (
        0.5 / neg_counts[G[~pos]]
    )

    weights *= len(weights) / weights.sum()

    return X, Y, weights, offset

for fold in range(N_FOLDS):
    destination = OUT / f"jabdt_fold{fold}.joblib"

    print(f"\n=== Fold {fold}/{N_FOLDS - 1} ===",
          flush=True)

    X, y, weights, events = load_training(fold)

    print(
        f"Training events={events:,}, "
        f"pairs={len(y):,}",
        flush=True
    )

    model = HistGradientBoostingClassifier(
        max_iter=200,
        max_leaf_nodes=15,
        learning_rate=0.05,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=42
    )

    model.fit(X, y, sample_weight=weights)

    joblib.dump(model, destination)

    print("Saved:", destination, flush=True)

print("\nSUCCESS: All five JABDT OOF models trained",
      flush=True)
