#include <ROOT/RDataFrame.hxx>
#include <ROOT/RVec.hxx>
#include <iostream>
#include <iomanip>

void check_deltaR_boundary()
{
    ROOT::RDataFrame df(
        "Events",
        "cache/objects/ttbar/0048.root"
    );

    auto selected = df.Range(694406, 694407)
        .Define(
            "dr_cpp",
            "ROOT::VecOps::DeltaR("
            "Jet_eta[0], Muon_eta[0], "
            "Jet_phi[0], Muon_phi[0])"
        );

    auto dr = selected.Min("dr_cpp");

    std::cout << std::setprecision(12);
    std::cout << "C++ ROOT DeltaR = "
              << *dr << std::endl;

    std::cout << "Jet removed? "
              << (*dr < 0.4f ? "YES" : "NO")
              << std::endl;
}
