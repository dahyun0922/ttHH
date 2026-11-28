#include "../AnalysisFeatures.h"
#include <ROOT/RDataFrame.hxx>

#include <fstream>
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <vector>

int audit_cutflow_chunk(
    const char* sample,
    const char* chunk,
    const char* filelist)
{
    std::ifstream input(filelist);
    if (!input)
        throw std::runtime_error("Cannot open filelist");

    std::vector<std::string> files;
    std::string filename;

    while (std::getline(input, filename)) {
        if (!filename.empty())
            files.push_back(filename);
    }

    if (files.empty())
        throw std::runtime_error("Empty filelist");

    std::cout << "Sample: " << sample << "\n";
    std::cout << "Chunk: " << chunk << "\n";
    std::cout << "Files: " << files.size() << "\n";

    ROOT::RDataFrame df("Events", files);

    auto base = AddBJetVars(df)
        .Define("auditWeight", "double(genWeight)")
        .Define("nNonBJets", "nSelectedJet - nBJets");

    auto jets = base.Filter("nSelectedJet >= 2");
    auto bjets = base.Filter("nBJets >= 2");
    auto nonb = base.Filter("nNonBJets >= 2");
    auto both = base.Filter(
        "nBJets >= 2 && nNonBJets >= 2");

    // Book all actions before the event loop.
    auto n0 = base.Count();
    auto n1 = jets.Count();
    auto n2 = bjets.Count();
    auto n3 = nonb.Count();
    auto n4 = both.Count();

    auto w0 = base.Sum<double>("auditWeight");
    auto w1 = jets.Sum<double>("auditWeight");
    auto w2 = bjets.Sum<double>("auditWeight");
    auto w3 = nonb.Sum<double>("auditWeight");
    auto w4 = both.Sum<double>("auditWeight");

    std::string output =
        std::string("results/validation/cutflow_chunks/")
        + sample + "_" + chunk + ".csv";

    std::ofstream csv(output);
    if (!csv)
        throw std::runtime_error("Cannot create CSV");

    csv << "sample,chunk,selection,n_events,sum_weight\n";
    csv << std::setprecision(17);

    auto write = [&](const char* selection,
                     ULong64_t n, double w) {
        csv << sample << ","
            << chunk << ","
            << selection << ","
            << n << ","
            << w << "\n";

        std::cout << selection
                  << ": " << n
                  << " events, sumW=" << w << "\n";
    };

    write("All", *n0, *w0);
    write("Jet2", *n1, *w1);
    write("BJet2", *n2, *w2);
    write("NonBJet2", *n3, *w3);
    write("Both", *n4, *w4);

    csv.close();

    std::cout << "Saved: " << output << "\n";

    return 0;
}
