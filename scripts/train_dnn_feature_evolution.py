#!/usr/bin/env python3
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import ast
import json
from pathlib import Path

import awkward as ak
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import uproot

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, roc_auc_score,
    confusion_matrix, classification_report
)

ROOT = Path("results/dnn_baseline")
OUT = Path("results/dnn_feature_evolution")
OUT.mkdir(parents=True, exist_ok=True)

JROOT = Path("results/jabdt")
SEED = 42
rng = np.random.default_rng(SEED)

SAMPLES = ["ttHH", "HH", "ttbar"]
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
ALL = BASE + BPAIR + JPAIR
CANDIDATE = ["candidate_mass", "candidate_deltaR", "candidate_pt"]

OBJECT = [
    "Jet_pt", "Jet_eta", "Jet_phi", "Jet_mass",
    "Jet_btagUParTAK4B",
    "Muon_pt", "Muon_eta", "Muon_phi",
    "Muon_mediumId", "Muon_pfRelIso04_all",
    "Electron_pt", "Electron_eta",
    "Electron_phi", "Electron_cutBased"
]

with open(ROOT / "file_splits.json") as f:
    splits = json.load(f)

with open(JROOT / "original_file_splits.json") as f:
    original_splits = json.load(f)

with open(JROOT / "official_splits/dataset_manifest.json") as f:
    jmanifest = json.load(f)

# Verify ttHH train-file order for OOF fold assignment.
train_files = splits["ttHH"]["train"]
manifest_files = jmanifest["train"]
assert len(train_files) == len(manifest_files) == 154

for i, (cache_path, item) in enumerate(
    zip(train_files, manifest_files)
):
    expected = (
        "results/jabdt/official_splits/train/"
        + f"{i:04d}.npz"
    )
    if Path(item["pairs"]) != Path(expected):
        raise RuntimeError(
            f"OOF file order mismatch at index {i}"
        )
    if item["source"] != original_splits["train"][i]:
        raise RuntimeError(
            f"Original-source mismatch at index {i}"
        )

# Reuse previously established jet selection and pair statistics.
source = Path("scripts/train_allpairs.py")
tree = ast.parse(source.read_text())
required = {"delta_r", "selected_jets", "pair_stats"}
nodes = [
    n for n in tree.body
    if isinstance(n, ast.FunctionDef) and n.name in required
]
if {n.name for n in nodes} != required:
    raise RuntimeError("Physics functions missing")

exec(
    compile(
        ast.Module(body=nodes, type_ignores=[]),
        str(source), "exec"
    ),
    globals()
)

full_jabdt = joblib.load(
    JROOT / "full220_results/jabdt.joblib"
)
oof_models = [
    joblib.load(
        JROOT / "oof_models" / f"jabdt_fold{i}.joblib"
    )
    for i in range(5)
]

def candidate_arrays(bjets, model):
    pairs = ak.combinations(
        bjets, 2, fields=["a", "b"]
    )
    a, b = pairs.a, pairs.b

    dr = delta_r(a.eta, a.phi, b.eta, b.phi)

    px = a.pt * np.cos(a.phi) + b.pt * np.cos(b.phi)
    py = a.pt * np.sin(a.phi) + b.pt * np.sin(b.phi)
    pz = a.pt * np.sinh(a.eta) + b.pt * np.sinh(b.eta)

    ea = np.sqrt(
        (a.pt * np.cosh(a.eta))**2 + a.mass**2
    )
    eb = np.sqrt(
        (b.pt * np.cosh(b.eta))**2 + b.mass**2
    )
    mass2 = (ea + eb)**2 - px**2 - py**2 - pz**2
    mass = np.sqrt(np.maximum(mass2, 0.0))
    pair_pt = np.sqrt(px**2 + py**2)

    counts = ak.to_numpy(ak.num(pairs))
    n_events = len(counts)

    closest = np.full(
        (n_events, 3), -1.0, dtype=np.float32
    )
    jabdt = closest.copy()

    if counts.sum() == 0:
        return closest, jabdt

    def flat(x):
        return np.asarray(
            ak.to_numpy(ak.flatten(x)),
            dtype=np.float32
        )

    x_pair = np.column_stack([
        flat(mass),
        flat(dr),
        flat(pair_pt),
        flat(ak.where(a.btag < b.btag, a.btag, b.btag)),
        flat(ak.where(a.btag > b.btag, a.btag, b.btag)),
        flat(ak.where(a.pt < b.pt, a.pt, b.pt)),
        flat(ak.where(a.pt > b.pt, a.pt, b.pt))
    ])

    if x_pair.shape[1] != 7:
        raise RuntimeError("JABDT feature count mismatch")
    if not np.isfinite(x_pair).all():
        raise RuntimeError("Nonfinite JABDT pair features")

    scores = ak.unflatten(
        model.predict_proba(x_pair)[:, 1],
        counts
    )

    def chosen_triplet(indices):
        values = []
        for v in (mass, dr, pair_pt):
            selected = ak.firsts(v[indices])
            values.append(
                ak.to_numpy(
                    ak.fill_none(selected, -1.0)
                )
            )
        return np.column_stack(values).astype(np.float32)

    closest_index = ak.argmin(
        abs(mass - 125.0),
        axis=1,
        keepdims=True,
        mask_identity=True
    )
    jabdt_index = ak.argmax(
        scores,
        axis=1,
        keepdims=True,
        mask_identity=True
    )

    return (
        chosen_triplet(closest_index),
        chosen_triplet(jabdt_index)
    )

def get_jabdt_model(sample, split, filename):
    if sample != "ttHH" or split != "train":
        return full_jabdt

    index = train_file_index[str(filename)]
    return oof_models[index % 5]

train_file_index = {
    str(path): i for i, path in enumerate(train_files)
}

def sample_one(sample, split, quota):
    xparts = []
    remaining = quota

    for fn in splits[sample][split]:
        if remaining <= 0:
            break

        object_path = str(fn).replace(
            "cache/features/",
            "cache/objects/", 1
        )

        with uproot.open(f"{fn}:Events") as ft, \
             uproot.open(f"{object_path}:Events") as ot:

            if ft.num_entries != ot.num_entries:
                raise RuntimeError(
                    f"Entry mismatch: {fn}"
                )

            n = ft.num_entries
            if n == 0:
                continue

            width = min(n, 20000)
            start = int(rng.integers(0, n - width + 1))

            branches = list(dict.fromkeys(
                BASE + ["nNonBJets", "genWeight"]
            ))

            f = ft.arrays(
                branches,
                entry_start=start,
                entry_stop=start + width,
                library="np"
            )
            o = ot.arrays(
                OBJECT,
                entry_start=start,
                entry_stop=start + width,
                library="ak"
            )

            if "event" in ft and "event" in ot:
                fe = ft["event"].array(
                    entry_start=start,
                    entry_stop=start + width,
                    library="np"
                )
                oe = ot["event"].array(
                    entry_start=start,
                    entry_stop=start + width,
                    library="np"
                )
                if not np.array_equal(fe, oe):
                    raise RuntimeError(
                        f"Event order mismatch: {fn}"
                    )

        basic = np.column_stack([
            f[k] for k in BASE
        ]).astype(np.float32)

        good = (
            np.isfinite(basic).all(axis=1)
            & np.isfinite(f["genWeight"])
        )
        candidates = np.flatnonzero(good)
        if len(candidates) == 0:
            continue

        count = min(
            remaining, 5000, len(candidates)
        )
        take = rng.choice(
            candidates, count, replace=False
        )

        jets, bjets, nonbjets = selected_jets(o[take])

        actual = np.column_stack([
            ak.to_numpy(ak.num(jets)),
            ak.to_numpy(ak.num(bjets)),
            ak.to_numpy(ak.num(nonbjets))
        ])
        expected = np.column_stack([
            f["nSelectedJet"][take],
            f["nBJets"][take],
            f["nNonBJets"][take]
        ])

        if not np.array_equal(actual, expected):
            raise RuntimeError(
                f"Jet selection mismatch: {fn}"
            )

        reference = np.column_stack([
            basic[take],
            pair_stats(bjets),
            pair_stats(nonbjets)
        ]).astype(np.float32)

        model = get_jabdt_model(sample, split, fn)
        closest, jabdt = candidate_arrays(bjets, model)

        full = np.column_stack([
            reference, closest, jabdt
        ]).astype(np.float32)

        if full.shape[1] != 26:
            raise RuntimeError("Expected 26 total columns")
        if not np.isfinite(full).all():
            raise RuntimeError("Nonfinite event features")

        xparts.append(full)
        remaining -= count

    if remaining:
        raise RuntimeError(
            f"{sample}/{split}: {remaining} events missing"
        )

    return np.concatenate(xparts)

# Same sampled events across all three DNNs.
X, Y = {}, {}

for split, quota in QUOTAS.items():
    parts, labels = [], []

    for i, sample in enumerate(SAMPLES):
        x = sample_one(sample, split, quota)
        parts.append(x)
        labels.append(
            np.full(len(x), i, dtype=np.int32)
        )
        print(
            f"Loaded {split}/{sample}: {len(x):,}",
            flush=True
        )

    data = np.concatenate(parts)
    truth = np.concatenate(labels)
    perm = rng.permutation(len(truth))

    X[split] = data[perm]
    Y[split] = truth[perm]

CONFIG = {
    "Baseline_8": list(range(8)),
    "Reference_allpairs": list(range(20)),
    "Pair_closest_mass": list(range(23)),
    "Pair_JABDT": list(range(20)) + [23, 24, 25]
}

results = {}

for name, columns in CONFIG.items():
    print(f"\nTraining {name}", flush=True)

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(SEED)

    scaler = StandardScaler()
    train_x = scaler.fit_transform(
        X["train"][:, columns]
    ).astype(np.float32)
    val_x = scaler.transform(
        X["val"][:, columns]
    ).astype(np.float32)
    test_x = scaler.transform(
        X["test"][:, columns]
    ).astype(np.float32)

    model = tf.keras.Sequential([
        tf.keras.Input(shape=(len(columns),)),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(3, activation="softmax")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    history = model.fit(
        train_x, Y["train"],
        validation_data=(val_x, Y["val"]),
        epochs=40,
        batch_size=1024,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=6,
                restore_best_weights=True
            )
        ],
        verbose=2
    )

    probability = model.predict(
        test_x, batch_size=2048, verbose=0
    )
    prediction = probability.argmax(axis=1)
    truth = Y["test"]

    accuracy = float(
        accuracy_score(truth, prediction)
    )
    recall = float(
        np.mean(prediction[truth == 0] == 0)
    )
    auc = float(
        roc_auc_score(
            (truth == 0).astype(int),
            probability[:, 0]
        )
    )
    cm = confusion_matrix(
        truth, prediction, labels=[0, 1, 2]
    )

    results[name] = {
        "accuracy": accuracy,
        "ttHH_recall": recall,
        "ttHH_auc": auc,
        "best_val_loss": float(
            min(history.history["val_loss"])
        ),
        "confusion_matrix": cm.tolist(),
        "class_report": classification_report(
            truth, prediction,
            target_names=SAMPLES,
            output_dict=True
        )
    }

    model.save(OUT / f"{name}.keras")

    np.savez(
        OUT / f"{name}_scaler.npz",
        mean=scaler.mean_,
        scale=scaler.scale_,
        columns=np.asarray(columns)
    )

    np.savez_compressed(
        OUT / f"{name}_test_predictions.npz",
        truth=truth,
        prediction=prediction,
        probability=probability
    )

    cm_percent = (
        cm / cm.sum(axis=1, keepdims=True) * 100
    )

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(
        cm_percent, cmap="Blues", vmin=0, vmax=100
    )
    ax.set_xticks(range(3), SAMPLES)
    ax.set_yticks(range(3), SAMPLES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(name)

    for i in range(3):
        for j in range(3):
            ax.text(
                j, i, f"{cm_percent[i,j]:.1f}%",
                ha="center", va="center",
                color=(
                    "white" if cm_percent[i,j] > 50
                    else "black"
                )
            )

    fig.colorbar(
        image, ax=ax,
        label="Row percentage (%)"
    )
    fig.tight_layout()
    fig.savefig(
        OUT / f"{name}_confusion.png",
        dpi=300
    )
    fig.savefig(
        OUT / f"{name}_confusion.pdf"
    )
    plt.close(fig)

    print(
        f"{name}: Accuracy={accuracy:.5f}, "
        f"ttHH Recall={recall:.5f}, "
        f"ttHH AUC={auc:.5f}",
        flush=True
    )

report = {
    "seed": SEED,
    "quotas": QUOTAS,
    "samples": SAMPLES,
    "models": results,
    "method": (
        "Identical event samples across three DNN models. "
        "ttHH train uses file-level JABDT OOF models. "
        "Validation/test and non-ttHH use full JABDT. "
        "No generator truth among DNN input features."
    )
}

(OUT / "comparison.json").write_text(
    json.dumps(report, indent=2)
)

print("\n=== FINAL COMPARISON ===", flush=True)
for name, result in results.items():
    print(
        name,
        f"Accuracy={result['accuracy']:.5f}",
        f"Recall={result['ttHH_recall']:.5f}",
        f"AUC={result['ttHH_auc']:.5f}",
        flush=True
    )

print("\nSUCCESS: JABDT + DNN comparison complete",
      flush=True)
