import argparse
import csv
from pathlib import Path

import numpy as np
import awkward as ak
import uproot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--max-events", type=int, default=20000)
args = parser.parse_args()

OUT = Path("results/btag_performance")
OUT.mkdir(parents=True, exist_ok=True)

SAMPLES = ["ttHH", "HH", "ttbar"]
WP = 0.1272

BRANCHES = [
    "Jet_pt", "Jet_eta", "Jet_phi",
    "Jet_btagUParTAK4B", "Jet_hadronFlavour",
    "Muon_pt", "Muon_eta", "Muon_phi",
    "Muon_mediumId", "Muon_pfRelIso04_all",
    "Electron_pt", "Electron_eta", "Electron_phi",
    "Electron_cutBased"
]

def delta_r(e1, p1, e2, p2):
    dp = np.arctan2(np.sin(p1-p2), np.cos(p1-p2))
    return np.sqrt((e1-e2)**2 + dp**2)

def select_jets(o):
    mm = (
        (o["Muon_pt"] > 15)
        & (abs(o["Muon_eta"]) < 2.4)
        & o["Muon_mediumId"]
        & (o["Muon_pfRelIso04_all"] < 0.25)
    )

    em = (
        (o["Electron_pt"] > 15)
        & (abs(o["Electron_eta"]) < 2.5)
        & (o["Electron_cutBased"] >= 3)
    )

    le = ak.concatenate([
        o["Muon_eta"][mm],
        o["Electron_eta"][em]
    ], axis=1)

    lp = ak.concatenate([
        o["Muon_phi"][mm],
        o["Electron_phi"][em]
    ], axis=1)

    overlap = ak.any(
        delta_r(
            o["Jet_eta"][:, :, None],
            o["Jet_phi"][:, :, None],
            le[:, None, :],
            lp[:, None, :]
        ) < 0.4,
        axis=2
    )

    keep = (
        (o["Jet_pt"] > 30)
        & (abs(o["Jet_eta"]) < 2.4)
        & (~overlap)
    )

    scores = ak.to_numpy(
        ak.flatten(o["Jet_btagUParTAK4B"][keep])
    )
    flavours = ak.to_numpy(
        ak.flatten(o["Jet_hadronFlavour"][keep])
    )

    return scores, flavours

def read_sample(sample):
    filelist = Path(f"config/filelists/{sample}.txt")
    if not filelist.exists():
        raise FileNotFoundError(
            f"Missing {filelist}. Check sample filelist names."
        )

    paths = [
        p.strip() for p in filelist.read_text().splitlines()
        if p.strip() and not p.lstrip().startswith("#")
    ]

    scores_all = []
    flavours_all = []
    events = 0

    for filename in paths:
        if events >= args.max_events:
            break

        with uproot.open(f"{filename}:Events") as tree:
            missing = [b for b in BRANCHES if b not in tree]
            if missing:
                raise RuntimeError(
                    f"{filename}: missing branches {missing}"
                )

            for chunk in tree.iterate(
                BRANCHES, step_size=2000, library="ak"
            ):
                left = args.max_events - events
                chunk = chunk[:left]
                n = len(chunk)
                if n == 0:
                    break

                s, f = select_jets(chunk)
                scores_all.append(s)
                flavours_all.append(f)
                events += n

                if events >= args.max_events:
                    break

    if events == 0:
        raise RuntimeError(f"No events read for {sample}")

    print(
        f"{sample}: {events} events loaded",
        flush=True
    )

    return (
        np.concatenate(scores_all),
        np.concatenate(flavours_all)
    )

rows = []
curves = {}

for sample in SAMPLES:
    scores, flav = read_sample(sample)

    categories = {
        "b": flav == 5,
        "c": flav == 4,
        "light": flav == 0,
        "nonb": flav != 5
    }

    for name, mask in categories.items():
        total = int(mask.sum())
        passed = int(np.sum(scores[mask] > WP))
        rate = passed / total if total else np.nan

        rows.append({
            "sample": sample,
            "flavour": name,
            "total_jets": total,
            "tagged_jets": passed,
            "rate": rate
        })

        print(
            f"  {name:5s}: {passed:7d}/{total:7d} "
            f"= {rate:.3%}"
        )

    thresholds = np.linspace(0, 1, 201)
    eff_b, mistag_c, mistag_light = [], [], []

    for thr in thresholds:
        def rate(mask):
            return (
                np.mean(scores[mask] > thr)
                if np.any(mask) else np.nan
            )

        eff_b.append(rate(categories["b"]))
        mistag_c.append(rate(categories["c"]))
        mistag_light.append(rate(categories["light"]))

    curves[sample] = (
        thresholds,
        np.array(eff_b),
        np.array(mistag_c),
        np.array(mistag_light)
    )

with (OUT / "btag_summary.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

for ax, sample in zip(axes, SAMPLES):
    thr, eb, mc, ml = curves[sample]

    ax.plot(thr, eb, label="b efficiency", linewidth=2)
    ax.plot(thr, mc, label="c mistag", linewidth=2)
    ax.plot(thr, ml, label="light mistag", linewidth=2)

    ax.axvline(
        WP, color="black", linestyle="--",
        label=f"Threshold = {WP}"
    )

    ax.set_title(sample)
    ax.set_xlabel("UParT b-tag score threshold")
    ax.set_ylabel("Fraction passing threshold")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=9)

fig.tight_layout()
fig.savefig(OUT / "btag_performance.png", dpi=300)
fig.savefig(OUT / "btag_performance.pdf")
plt.close(fig)

print("\nSaved to:", OUT)
