import sys
import math
import itertools
import uproot

if len(sys.argv) != 2:
    sys.exit("Usage: python scripts/match_higgs_jets.py FILE.root")

filename = sys.argv[1]
EVENT_IDX = 0
MATCH_DR = 0.4
BTAG_WP = 0.1272

branches = [
    "GenPart_pdgId",
    "GenPart_genPartIdxMother",
    "GenPart_statusFlags",
    "GenPart_pt",
    "GenPart_eta",
    "GenPart_phi",
    "Jet_pt",
    "Jet_eta",
    "Jet_phi",
    "Jet_mass",
    "Jet_btagUParTAK4B",
    "Jet_genJetIdx",
]


def delta_phi(phi1, phi2):
    return math.atan2(
        math.sin(phi1 - phi2),
        math.cos(phi1 - phi2)
    )


def delta_r(eta1, phi1, eta2, phi2):
    return math.hypot(
        eta1 - eta2,
        delta_phi(phi1, phi2)
    )


with uproot.open(filename) as f:
    tree = f["Events"]
    events = tree.arrays(
        branches,
        entry_start=EVENT_IDX,
        entry_stop=EVENT_IDX + 1,
        library="ak",
    )

ev = events[0]
pdg = ev["GenPart_pdgId"]
mother = ev["GenPart_genPartIdxMother"]
flags = ev["GenPart_statusFlags"]

# Find last-copy Higgs with direct b and anti-b daughters
higgs_decay = None

for h in range(len(pdg)):
    if int(pdg[h]) != 25:
        continue

    if not (int(flags[h]) & (1 << 13)):
        continue

    daughters = [
        i for i in range(len(pdg))
        if int(mother[i]) == h
    ]

    bs = [i for i in daughters if int(pdg[i]) == 5]
    bbs = [i for i in daughters if int(pdg[i]) == -5]

    if len(bs) == 1 and len(bbs) == 1:
        higgs_decay = (h, bs[0], bbs[0])
        break

if higgs_decay is None:
    sys.exit("No direct H -> bb found in this event.")

h, b, bbar = higgs_decay
partons = [("b", b), ("bbar", bbar)]
njet = len(ev["Jet_pt"])

print(f"\nEvent entry: {EVENT_IDX}")
print(f"Higgs index: {h}")
print(f"Reconstructed jets: {njet}")

# Compute distances from each Higgs daughter to each jet
dr_map = {}

for label, idx in partons:
    eta = float(ev["GenPart_eta"][idx])
    phi = float(ev["GenPart_phi"][idx])

    distances = [
        delta_r(
            eta,
            phi,
            float(ev["Jet_eta"][j]),
            float(ev["Jet_phi"][j]),
        )
        for j in range(njet)
    ]

    dr_map[label] = distances

    print(f"\n=== Higgs daughter {label} ===")
    print(
        f"GenPart idx={idx}, "
        f"pT={float(ev['GenPart_pt'][idx]):.2f}, "
        f"eta={eta:.3f}, phi={phi:.3f}"
    )
    print(
        "Jet   pT(GeV)     eta      phi"
        "       dR     btag    kinSel  btagged"
    )

    for j in sorted(range(njet), key=lambda j: distances[j]):
        pt = float(ev["Jet_pt"][j])
        jeta = float(ev["Jet_eta"][j])
        jphi = float(ev["Jet_phi"][j])
        btag = float(ev["Jet_btagUParTAK4B"][j])
        dr = distances[j]

        # Kinematic cuts only: lepton cleaning not applied
        kin_sel = pt > 30 and abs(jeta) < 2.4
        tagged = kin_sel and btag > BTAG_WP

        print(
            f"{j:3d}  {pt:9.2f}  {jeta:7.3f}"
            f"  {jphi:7.3f}  {dr:7.4f}"
            f"  {btag:7.3f}"
            f"  {str(kin_sel):>7}"
            f"  {str(tagged):>7}"
        )

    nearest = min(range(njet), key=lambda j: distances[j])
    print(
        f"Nearest jet: {nearest} "
        f"(dR={distances[nearest]:.4f})"
    )

# One-to-one matching:
# choose distinct jets, requiring each distance < 0.4
candidates = []

for j1, j2 in itertools.permutations(range(njet), 2):
    dr1 = dr_map["b"][j1]
    dr2 = dr_map["bbar"][j2]

    if dr1 < MATCH_DR and dr2 < MATCH_DR:
        candidates.append((dr1 + dr2, j1, j2, dr1, dr2))

print("\n=== One-to-one H -> bb matching ===")

if candidates:
    _, j1, j2, dr1, dr2 = min(candidates)

    print(f"b    -> Jet {j1}, dR={dr1:.4f}")
    print(f"bbar -> Jet {j2}, dR={dr2:.4f}")

    for label, j in [("b", j1), ("bbar", j2)]:
        pt = float(ev["Jet_pt"][j])
        eta = float(ev["Jet_eta"][j])
        btag = float(ev["Jet_btagUParTAK4B"][j])
        kin_sel = pt > 30 and abs(eta) < 2.4
        print(
            f"{label}: kinematic selection={kin_sel}, "
            f"btag WP passed={btag > BTAG_WP}"
        )
else:
    print("No valid two-jet match with dR < 0.4.")
    print("At least one daughter has no suitable distinct jet.")

print("\nNote: lepton overlap removal is not applied.")
print("Matching here is geometric, not definitive ancestry proof.")
