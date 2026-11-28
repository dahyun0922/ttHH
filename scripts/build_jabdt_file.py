import argparse
import numpy as np
import awkward as ak
import uproot
from pathlib import Path
from itertools import combinations

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--max-events", type=int, default=10000)
args = parser.parse_args()

ROOT = args.input
OUTPUT = Path(args.output)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUT = Path("results/jabdt")
OUT.mkdir(parents=True, exist_ok=True)

BRANCHES = [
    "GenPart_pdgId", "GenPart_genPartIdxMother",
    "GenPart_statusFlags", "GenPart_eta", "GenPart_phi",
    "Jet_pt", "Jet_eta", "Jet_phi", "Jet_mass",
    "Jet_btagUParTAK4B",
    "Muon_pt", "Muon_eta", "Muon_phi",
    "Muon_mediumId", "Muon_pfRelIso04_all",
    "Electron_pt", "Electron_eta", "Electron_phi",
    "Electron_cutBased"
]

def dr(e1, p1, e2, p2):
    dp = np.arctan2(np.sin(p1-p2), np.cos(p1-p2))
    return np.hypot(e1-e2, dp)

def fourvec(j):
    pt, eta, phi, mass = (
        j["pt"], j["eta"], j["phi"], j["mass"]
    )
    return np.array([
        np.sqrt((pt*np.cosh(eta))**2 + mass**2),
        pt*np.cos(phi),
        pt*np.sin(phi),
        pt*np.sinh(eta)
    ])

def pair_features(a, b):
    v = fourvec(a) + fourvec(b)
    m2 = v[0]**2 - np.dot(v[1:], v[1:])
    mass = np.sqrt(max(0.0, m2))
    pair_pt = np.hypot(v[1], v[2])

    return [
        mass,
        dr(a["eta"], a["phi"], b["eta"], b["phi"]),
        pair_pt,
        min(a["btag"], b["btag"]),
        max(a["btag"], b["btag"]),
        min(a["pt"], b["pt"]),
        max(a["pt"], b["pt"])
    ]

def selected_leptons(event):
    leptons = []

    for i, pt in enumerate(event["Muon_pt"]):
        if (
            pt > 15
            and abs(event["Muon_eta"][i]) < 2.4
            and event["Muon_mediumId"][i]
            and event["Muon_pfRelIso04_all"][i] < 0.25
        ):
            leptons.append((
                event["Muon_eta"][i],
                event["Muon_phi"][i]
            ))

    for i, pt in enumerate(event["Electron_pt"]):
        if (
            pt > 15
            and abs(event["Electron_eta"][i]) < 2.5
            and event["Electron_cutBased"][i] >= 3
        ):
            leptons.append((
                event["Electron_eta"][i],
                event["Electron_phi"][i]
            ))

    return leptons

X, Y, GROUP = [], [], []
counts = {
    "events": 0,
    "hbb": 0,
    "candidate_events": 0,
    "matched_events": 0
}

for chunk in uproot.iterate(
    f"{ROOT}:Events",
    BRANCHES,
    step_size=500,
    library="ak",
):
    if args.max_events > 0 and counts["events"] >= args.max_events:
        break
    for event in ak.to_list(chunk):
        if args.max_events > 0 and counts["events"] >= args.max_events:
            break
        event_id = counts["events"]
        counts["events"] += 1

        pdg = event["GenPart_pdgId"]
        mother = event["GenPart_genPartIdxMother"]
        flags = event["GenPart_statusFlags"]

        # Last-copy Higgs with direct b and bbar daughters.
        candidates = []
        for h, pid in enumerate(pdg):
            if pid != 25 or not (flags[h] & (1 << 13)):
                continue
            daughters = [
                k for k, m in enumerate(mother)
                if m == h and abs(pdg[k]) == 5
            ]
            if (
                len(daughters) == 2
                and sorted(pdg[k] for k in daughters) == [-5, 5]
            ):
                candidates.append(daughters)

        if len(candidates) != 1:
            continue

        counts["hbb"] += 1
        daughters = candidates[0]
        leptons = selected_leptons(event)

        jets = []
        for j, pt in enumerate(event["Jet_pt"]):
            jet = {
                "index": j,
                "pt": pt,
                "eta": event["Jet_eta"][j],
                "phi": event["Jet_phi"][j],
                "mass": event["Jet_mass"][j],
                "btag": event["Jet_btagUParTAK4B"][j]
            }
            jets.append(jet)

        # Identify the best distinct reconstructed jets
        # for the two Higgs daughter partons.
        matches = []
        for i, j in combinations(range(len(jets)), 2):
            for a, b in [(i, j), (j, i)]:
                d1 = dr(
                    event["GenPart_eta"][daughters[0]],
                    event["GenPart_phi"][daughters[0]],
                    jets[a]["eta"], jets[a]["phi"]
                )
                d2 = dr(
                    event["GenPart_eta"][daughters[1]],
                    event["GenPart_phi"][daughters[1]],
                    jets[b]["eta"], jets[b]["phi"]
                )
                if d1 < 0.4 and d2 < 0.4:
                    matches.append((d1+d2, a, b))

        if not matches:
            continue

        _, a, b = min(matches)
        truth_pair = frozenset((a, b))

        # Same reconstructed jet selection as the DNN.
        tagged = []
        for jet in jets:
            if jet["pt"] <= 30 or abs(jet["eta"]) >= 2.4:
                continue
            if any(
                dr(jet["eta"], jet["phi"], le, lp) < 0.4
                for le, lp in leptons
            ):
                continue
            if jet["btag"] <= 0.1272:
                continue
            tagged.append(jet)

        if len(tagged) < 2:
            continue

        counts["candidate_events"] += 1

        pairs = list(combinations(tagged, 2))
        labels = [
            int(frozenset((u["index"], v["index"])) == truth_pair)
            for u, v in pairs
        ]

        # Only events whose true pair is in the candidate set.
        if sum(labels) != 1:
            continue

        counts["matched_events"] += 1

        for (u, v), label in zip(pairs, labels):
            X.append(pair_features(u, v))
            Y.append(label)
            GROUP.append(event_id)

X = np.asarray(X, dtype=np.float32)
Y = np.asarray(Y, dtype=np.int32)
GROUP = np.asarray(GROUP, dtype=np.int32)

np.savez_compressed(
    OUTPUT,
    X=X, y=Y, event_id=GROUP
)

print("\n=== JABDT SMOKE TEST ===")
for key, value in counts.items():
    print(f"{key}: {value:,}")
print("Total candidate pairs:", len(Y))
print("Positive pairs:", int(np.sum(Y == 1)))
print("Negative pairs:", int(np.sum(Y == 0)))
print("Saved:", OUTPUT)
