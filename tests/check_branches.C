#include <TFile.h>
#include <TTree.h>
#include <TBranch.h>
#include <TLeaf.h>

#include <iostream>
#include <string>
#include <vector>

void check_branches() {

    const std::string base =
        "/data2/common/NanoAOD/mc/v15/"
        "RunIII2024Summer24NanoAODv15/";

    const std::vector<std::pair<std::string, std::string>> files = {
        {
            "ttHH",
            base +
            "TTHH-TTto2L2Nu-HHto2B2W_TuneCP5_13p6TeV_madgraph-pythia8/"
            "NANOAODSIM/150X_mcRun3_2024_realistic_v2-v2/120000/"
            "4eb8d3f9-cc43-489d-acf6-0021d4c50df4.root"
        },
        {
            "HH",
            base +
            "GluGlutoHHto2B2WtoLNu2Q_Par-c2-0p00-kl-1p00-kt-1p00_"
            "TuneCP5_13p6TeV_powheg-pythia8/"
            "NANOAODSIM/150X_mcRun3_2024_realistic_v2-v2/2560000/"
            "a00b309c-eaf1-44ac-ba4c-07b145645f1a.root"
        },
        {
            "ttbar",
            base +
            "TTto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8/"
            "NANOAODSIM/150X_mcRun3_2024_realistic_v2-v3/100000/"
            "3ff5b550-414a-41f8-a03e-a7827b19648e.root"
        }
    };

    const std::vector<std::string> branches = {
        "Jet_pt", "Jet_eta", "Jet_phi", "Jet_mass",
        "Jet_jetId", "Jet_btagUParTAK4B",
        "Muon_pt", "Muon_eta", "Muon_phi",
        "Muon_mediumId", "Muon_pfRelIso04_all",
        "Electron_pt", "Electron_eta", "Electron_phi",
        "Electron_cutBased",
        "PuppiMET_pt", "genWeight"
    };

    for (const auto &sample : files) {

        std::cout << "\n========== "
                  << sample.first
                  << " ==========\n";

        TFile file(sample.second.c_str(), "READ");

        if (file.IsZombie()) {
            std::cerr << "ERROR: Cannot open file\n";
            continue;
        }

        auto *tree = file.Get<TTree>("Events");

        if (!tree) {
            std::cerr << "ERROR: Events tree missing\n";
            continue;
        }

        std::cout << "Entries: "
                  << tree->GetEntries() << "\n";

        for (const auto &name : branches) {

            auto *branch = tree->GetBranch(name.c_str());

            if (!branch) {
                std::cout << name << " : MISSING\n";
                continue;
            }

            std::cout << name << " : ";

            const char *className =
                branch->GetClassName();

            if (className && className[0])
                std::cout << className;

            auto *leaf = branch->GetLeaf(name.c_str());

            if (leaf) {
                std::cout << " [leaf: "
                          << leaf->GetTypeName()
                          << "]";
            }

            std::cout << "\n";
        }
    }
}
