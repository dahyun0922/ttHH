#include <TFile.h>
#include <TTree.h>
#include <TBranch.h>
#include <ROOT/RDataFrame.hxx>
#include <iostream>
#include <string>
#include <vector>

void inspect_jet_branches() {
    const std::string filename =
        "/data2/common/NanoAOD/mc/v15/"
        "RunIII2024Summer24NanoAODv15/"
        "TTHH-TTto2L2Nu-HHto2B2W_"
        "TuneCP5_13p6TeV_madgraph-pythia8/"
        "NANOAODSIM/"
        "150X_mcRun3_2024_realistic_v2-v2/"
        "120000/"
        "4eb8d3f9-cc43-489d-acf6-0021d4c50df4.root";

    TFile file(filename.c_str(), "READ");
    if (file.IsZombie())
        throw std::runtime_error("Cannot open file");

    auto *tree = file.Get<TTree>("Events");
    if (!tree)
        throw std::runtime_error("Events tree missing");

    std::cout << "=== Jet-related branches ===\n";

    auto *branches = tree->GetListOfBranches();
    for (int i = 0; i < branches->GetEntries(); ++i) {
        auto *b = static_cast<TBranch*>(branches->At(i));
        std::string name = b->GetName();

        if (name.rfind("Jet_", 0) == 0)
            std::cout << name << '\n';
    }

    std::cout << "\n=== RDataFrame column types ===\n";

    ROOT::RDataFrame df("Events", filename);

    const std::vector<std::string> names = {
        "Jet_pt",
        "Jet_jetId",
        "Jet_btagUParTAK4B",
        "Muon_mediumId",
        "Muon_pfRelIso04_all",
        "Electron_cutBased"
    };

    for (const auto &name : names) {
        if (df.HasColumn(name))
            std::cout << name << " : "
                      << df.GetColumnType(name) << '\n';
        else
            std::cout << name << " : MISSING\n";
    }
}
