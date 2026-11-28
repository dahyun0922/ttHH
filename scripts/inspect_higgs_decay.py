import sys
import uproot

if len(sys.argv) != 2:
    sys.exit("Usage: python scripts/inspect_higgs_decay.py FILE.root")

filename = sys.argv[1]
MAX_EVENTS = 200

branches = [
    "GenPart_pdgId",
    "GenPart_genPartIdxMother",
    "GenPart_statusFlags",
    "GenPart_pt",
    "GenPart_eta",
    "GenPart_phi",
    "GenPart_mass",
    "Jet_pt",
    "Jet_eta",
    "Jet_phi",
    "Jet_mass",
    "Jet_btagUParTAK4B",
]

with uproot.open(filename) as f:
    tree = f["Events"]
    events = tree.arrays(
        branches,
        entry_stop=MAX_EVENTS,
        library="ak",
    )

    for event_idx in range(len(events)):
        event = events[event_idx]

        pdg = event["GenPart_pdgId"]
        mother = event["GenPart_genPartIdxMother"]
        flags = event["GenPart_statusFlags"]

        higgs_indices = [
            i for i in range(len(pdg))
            if int(pdg[i]) == 25
        ]

        # Look for the last Higgs copy that
        # directly decays to b and anti-b.
        found = []

        for h in higgs_indices:
            is_last_copy = bool(int(flags[h]) & (1 << 13))

            if not is_last_copy:
                continue

            daughters = [
                i for i in range(len(pdg))
                if int(mother[i]) == h
            ]

            b_daughters = [
                i for i in daughters
                if abs(int(pdg[i])) == 5
            ]

            if (
                len(b_daughters) == 2
                and sorted(int(pdg[i]) for i in b_daughters)
                == [-5, 5]
            ):
                found.append((h, b_daughters))

        if not found:
            continue

        print("=" * 65)
        print(f"ROOT entry: {event_idx}")
        print(f"Number of GenPart: {len(pdg)}")
        print(f"Number of Higgs copies: {len(higgs_indices)}")
        print(f"H -> bb candidates: {len(found)}")
        print("=" * 65)

        for h, b_indices in found:
            print(f"\nHiggs GenPart index = {h}")

            for i in [h] + b_indices:
                print(
                    f"  idx={i:3d}"
                    f"  pdgId={int(pdg[i]):4d}"
                    f"  mother={int(mother[i]):3d}"
                    f"  pt={float(event['GenPart_pt'][i]):8.2f}"
                    f"  eta={float(event['GenPart_eta'][i]):7.3f}"
                    f"  phi={float(event['GenPart_phi'][i]):7.3f}"
                    f"  mass={float(event['GenPart_mass'][i]):7.2f}"
                )

        print("\nReconstructed jets (first 12):")
        print(" idx       pt       eta      phi    btag")
        for j in range(min(len(event["Jet_pt"]), 12)):
            print(
                f" {j:3d}"
                f"  {float(event['Jet_pt'][j]):8.2f}"
                f"  {float(event['Jet_eta'][j]):8.3f}"
                f"  {float(event['Jet_phi'][j]):8.3f}"
                f"  {float(event['Jet_btagUParTAK4B'][j]):7.3f}"
            )

        break

    else:
        print(
            f"No direct H -> bb decay found among "
            f"the first {len(events)} events."
        )
        print("Further decay-record inspection may be needed.")
