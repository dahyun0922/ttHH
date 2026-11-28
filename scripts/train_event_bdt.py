#!/usr/bin/env python3
import ast
import json
from pathlib import Path

import numpy as np
import awkward as ak
import uproot
import joblib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, roc_auc_score,
    confusion_matrix, classification_report
)

SOURCE = Path("scripts/train_pairing_comparison.py")
OUT = Path("results/event_bdt")
OUT.mkdir(parents=True, exist_ok=True)

SAMPLES = ["ttHH", "HH", "ttbar"]
SEED = 42
rng = np.random.default_rng(SEED)

QUOTAS = {
    "train": 80000,
    "val": 20000,
    "test": 20000
}

BASE = [
    "nSelectedJet", "nBJets", "HT", "ST",
    "PuppiMET_pt", "leading_jet_pt",
    "subleading_jet_pt", "leading_lepton_pt"
]

STATS = [
    "min_mass", "mean_mass", "max_mass",
    "min_deltaR", "mean_deltaR", "max_deltaR"
]

BPAIR = ["bb_" + s for s in STATS]
JPAIR = ["jj_" + s for s in STATS]

FEATURES = BASE + BPAIR + JPAIR

OBJECT = [
    "Jet_pt", "Jet_eta", "Jet_phi", "Jet_mass",
    "Jet_btagUParTAK4B",
    "Muon_pt", "Muon_eta", "Muon_phi",
    "Muon_mediumId", "Muon_pfRelIso04_all",
    "Electron_pt", "Electron_eta", "Electron_phi",
    "Electron_cutBased"
]

with open("results/dnn_baseline/file_splits.json") as f:
    splits = json.load(f)

# Reuse the established jet selection and feature functions.
tree = ast.parse(SOURCE.read_text())

required = {
    "delta_r",
    "selected_jets",
    "pair_stats",
    "candidate_features",
    "sample_one"
}

nodes = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in required
]

if {node.name for node in nodes} != required:
    raise RuntimeError("Missing required physics functions")

scope = dict(globals())
exec(
    compile(
        ast.Module(body=nodes, type_ignores=[]),
        str(SOURCE), "exec"
    ),
    scope
)

sample_one = scope["sample_one"]

X, Y = {}, {}

for split, quota in QUOTAS.items():
    parts = []
    labels = []

    for i, sample in enumerate(SAMPLES):
        x = sample_one(sample, split, quota)

        parts.append(x[:, :len(FEATURES)])
        labels.append(
            np.full(len(x), i, dtype=np.int32)
        )

        print(
            f"{split}/{sample}: {len(x):,}",
            flush=True
        )

    x = np.concatenate(parts)
    y = np.concatenate(labels)

    perm = rng.permutation(len(y))

    X[split] = x[perm]
    Y[split] = y[perm]

print("\nTraining event-classification BDT", flush=True)

model = HistGradientBoostingClassifier(
    max_iter=200,
    learning_rate=0.06,
    max_leaf_nodes=31,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=SEED
)

model.fit(X["train"], Y["train"])

print("Evaluating", flush=True)

results = {}

for split in ("val", "test"):
    prob = model.predict_proba(X[split])
    pred = np.argmax(prob, axis=1)
    truth = Y[split]

    cm = confusion_matrix(
        truth, pred, labels=[0, 1, 2]
    )

    accuracy = accuracy_score(truth, pred)
    auc = roc_auc_score(
        (truth == 0).astype(int), prob[:, 0]
    )

    results[split] = {
        "accuracy": float(accuracy),
        "ttHH_auc": float(auc),
        "confusion_matrix": cm.tolist()
    }

    print(
        f"{split}: Accuracy={accuracy:.5f} "
        f"ttHH_AUC={auc:.5f}",
        flush=True
    )

    if split != "test":
        continue

    print("\nTest confusion matrix:")
    print(cm)

    print(classification_report(
        truth, pred, target_names=SAMPLES
    ))

    cm_pct = cm / cm.sum(
        axis=1, keepdims=True
    ) * 100

    np.savetxt(
        OUT / "confusion_counts.csv",
        cm, fmt="%d", delimiter=","
    )

    np.savetxt(
        OUT / "confusion_percent.csv",
        cm_pct, fmt="%.4f", delimiter=","
    )

    np.savez_compressed(
        OUT / "test_predictions.npz",
        truth=truth,
        pred=pred,
        prob=prob
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    im = ax.imshow(
        cm_pct, cmap="Blues",
        vmin=0, vmax=100
    )

    ax.set_xticks(range(3), SAMPLES)
    ax.set_yticks(range(3), SAMPLES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Event Classification BDT")

    for i in range(3):
        for j in range(3):
            value = cm_pct[i, j]
            ax.text(
                j, i, f"{value:.1f}%",
                ha="center", va="center",
                fontsize=13,
                color="white" if value > 50 else "black"
            )

    fig.colorbar(
        im, ax=ax, label="Row percentage (%)"
    )

    fig.tight_layout()
    fig.savefig(
        OUT / "confusion_matrix.png", dpi=300
    )
    fig.savefig(OUT / "confusion_matrix.pdf")
    plt.close(fig)

joblib.dump(model, OUT / "event_bdt.joblib")

(OUT / "summary.json").write_text(
    json.dumps({
        "features": FEATURES,
        "seed": SEED,
        "quotas": QUOTAS,
        "results": results,
        "note": (
            "Unweighted, balanced MC. "
            "Held-out test files."
        )
    }, indent=2)
)

print("\nSUCCESS: Event BDT completed", flush=True)
