import sys
import uproot

if len(sys.argv) != 2:
    print("Usage: python scripts/check_truth_branches.py FILE.root")
    sys.exit(1)

filename = sys.argv[1]

required = {
    "GenPart": [
        "GenPart_pdgId",
        "GenPart_genPartIdxMother",
        "GenPart_statusFlags",
        "GenPart_pt",
        "GenPart_eta",
        "GenPart_phi",
        "GenPart_mass",
    ],
    "GenJet": [
        "GenJet_pt",
        "GenJet_eta",
        "GenJet_phi",
        "GenJet_mass",
    ],
    "Jet": [
        "Jet_pt",
        "Jet_eta",
        "Jet_phi",
        "Jet_mass",
        "Jet_genJetIdx",
        "Jet_btagUParTAK4B",
        "Jet_jetId",
    ],
}

with uproot.open(filename) as f:
    tree = f["Events"]
    branches = set(tree.keys())

    print(f"\nFile: {filename}")
    print(f"Total events: {tree.num_entries:,}\n")

    for group, names in required.items():
        print(f"=== {group} ===")
        for name in names:
            status = "FOUND" if name in branches else "MISSING"
            print(f"  [{status:7}] {name}")
        print()

    print("=== Other matching-related branches ===")
    for name in sorted(branches):
        if name.startswith(("GenJet_", "Jet_")) and (
            "Flavour" in name or "genJetIdx" in name
        ):
            print(" ", name)
