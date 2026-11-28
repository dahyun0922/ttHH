#!/usr/bin/env python3
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import ast
import csv
import json
from pathlib import Path

import awkward as ak
import uproot
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score, confusion_matrix, roc_auc_score
)

SOURCE = Path("scripts/train_pairing_comparison.py")
MODEL_DIR = Path("results/dnn_pairing_comparison")
OUT = Path("results/dnn_pairing_large_test")
OUT.mkdir(parents=True, exist_ok=True)

SAMPLES = ["ttHH", "HH", "ttbar"]
N_PER_CLASS = 50000
SEED = 20261124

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
PAIR_NAMES = {
    "mass": ["mass_bb", "mass_dr", "mass_pt"],
    "dr": ["dr_bb", "dr_dr", "dr_pt"],
    "pt": ["pt_bb", "pt_dr", "pt_pt"]
}
ALL = BASE + BPAIR + JPAIR + sum(PAIR_NAMES.values(), [])
REFERENCE = BASE + BPAIR + JPAIR

CONFIG = {
    "Reference_allpairs": REFERENCE,
    "Pair_closest_mass": REFERENCE + PAIR_NAMES["mass"],
    "Pair_min_deltaR": REFERENCE + PAIR_NAMES["dr"],
    "Pair_max_pt": REFERENCE + PAIR_NAMES["pt"]
}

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

rng = np.random.default_rng(SEED)

# Reuse the exact feature construction and sampling
# functions from the existing training implementation.
source_text = SOURCE.read_text()
needle = "remaining, 5000, len(candidates)"
if source_text.count(needle) != 1:
    raise RuntimeError("Sampling limit code not found")

source_text = source_text.replace(
    needle, "remaining, len(candidates)", 1
)
tree = ast.parse(source_text)
required = {
    "delta_r", "selected_jets", "pair_stats",
    "candidate_features", "sample_one"
}
nodes = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in required
]

found = {node.name for node in nodes}
if found != required:
    raise RuntimeError(f"Missing functions: {required - found}")

scope = dict(globals())
exec(
    compile(
        ast.Module(body=nodes, type_ignores=[]),
        str(SOURCE), "exec"
    ),
    scope
)
sample_one = scope["sample_one"]

# Read held-out test files once.
Xparts = []
Yparts = []

for label, sample in enumerate(SAMPLES):
    x = sample_one(sample, "test", N_PER_CLASS)
    Xparts.append(x)
    Yparts.append(np.full(len(x), label, dtype=np.int32))
    print(f"Loaded {sample}: {len(x):,}", flush=True)

X = np.concatenate(Xparts)
Y = np.concatenate(Yparts)

if X.shape[1] != len(ALL):
    raise RuntimeError(
        f"Feature dimension mismatch: {X.shape[1]} != {len(ALL)}"
    )

nb = X[:, BASE.index("nBJets")]
groups = {
    "all": np.ones(len(Y), dtype=bool),
    "nb_ge_3": nb >= 3,
    "nb_eq_2": nb == 2
}

print("\nEvent counts by subgroup")
for group, mask in groups.items():
    counts = np.bincount(Y[mask], minlength=3)
    print(group, dict(zip(SAMPLES, counts.tolist())))

summary = []
predictions = {"true": Y, "nBJets": nb}

def plot_cm(cm, title, filepath):
    totals = cm.sum(axis=1, keepdims=True)
    pct = np.divide(
        cm, totals,
        out=np.zeros_like(cm, dtype=float),
        where=totals > 0
    ) * 100

    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(3), SAMPLES)
    ax.set_yticks(range(3), SAMPLES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)

    for i in range(3):
        for j in range(3):
            ax.text(
                j, i, f"{pct[i,j]:.1f}%",
                ha="center", va="center", fontsize=12,
                color="white" if pct[i,j] >= 50 else "black"
            )

    fig.colorbar(im, ax=ax, label="Row percentage (%)")
    fig.tight_layout()
    fig.savefig(filepath, dpi=300)
    fig.savefig(filepath.with_suffix(".pdf"))
    plt.close(fig)

for name, features in CONFIG.items():
    print(f"\nEvaluating {name}", flush=True)

    scaler = np.load(MODEL_DIR / f"{name}_scaler.npz")
    if list(scaler["features"]) != features:
        raise RuntimeError(f"Feature order mismatch: {name}")

    indices = [ALL.index(f) for f in features]
    xx = (
        (X[:, indices].astype(np.float64) - scaler["mean"])
        / scaler["scale"]
    ).astype(np.float32)

    model = tf.keras.models.load_model(
        MODEL_DIR / f"{name}.keras"
    )
    prob = model.predict(xx, batch_size=2048, verbose=0)
    if prob.shape != (len(Y), 3) or not np.isfinite(prob).all():
        raise RuntimeError(f"Invalid model output: {name}")

    pred = np.argmax(prob, axis=1)
    predictions[name + "_pred"] = pred
    predictions[name + "_prob"] = prob

    for group, mask in groups.items():
        yy = Y[mask]
        pp = pred[mask]
        scores = prob[mask, 0]

        cm = confusion_matrix(
            yy, pp, labels=[0, 1, 2]
        )
        np.savetxt(
            OUT / f"{name}_{group}_counts.csv",
            cm, delimiter=",", fmt="%d"
        )

        plot_cm(
            cm, f"{name} | {group} | N={len(yy):,}",
            OUT / f"{name}_{group}_confusion.png"
        )

        auc = (
            roc_auc_score((yy == 0).astype(int), scores)
            if len(np.unique(yy == 0)) == 2
            else float("nan")
        )

        recall = (
            np.mean(pp[yy == 0] == 0)
            if np.any(yy == 0)
            else float("nan")
        )

        row = {
            "model": name,
            "group": group,
            "events": len(yy),
            "accuracy": accuracy_score(yy, pp),
            "ttHH_recall": recall,
            "ttHH_auc": auc
        }
        summary.append(row)

        print(
            f"  {group:8s} "
            f"N={len(yy):6,d} "
            f"Acc={row['accuracy']:.5f} "
            f"Recall={recall:.5f} "
            f"AUC={auc:.5f}",
            flush=True
        )

    del model

with (OUT / "summary.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)

np.savez_compressed(
    OUT / "test_predictions.npz", **predictions
)

(OUT / "metadata.json").write_text(
    json.dumps({
        "samples": SAMPLES,
        "events_per_class": N_PER_CLASS,
        "sampling_seed": SEED,
        "test_files": {
            s: splits[s]["test"] for s in SAMPLES
        },
        "note": (
            "Class-balanced, unweighted held-out test files. "
            "The same sampled events are used for all four models."
        )
    }, indent=2)
)

print("\nSUCCESS: Large-test evaluation complete")
