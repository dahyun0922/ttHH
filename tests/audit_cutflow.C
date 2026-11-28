#include "../AnalysisFeatures.h"
#include <ROOT/RDataFrame.hxx>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <string>

int audit_cutflow(const char* filename)
{
    ROOT::RDataFrame df("Events", filename);

    auto base = AddBJetVars(df)
        .Define("auditWeight", "double(genWeight)")
        .Define("nNonBJets", "nSelectedJet - nBJets");

    auto jets = base.Filter("nSelectedJet >= 2");
    auto bjets = base.Filter("nBJets >= 2");
    auto nonb = base.Filter("nNonBJets >= 2");
    auto both = base.Filter(
        "nBJets >= 2 && nNonBJets >= 2");

    // Book all actions before starting the event loop.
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

    std::ofstream out("results/validation/cutflow_smoke.csv");
    out << "selection,n_events,sum_weight,count_eff,weighted_eff\n";
    out << std::setprecision(12);

    const double totalN = double(*n0);
    const double totalW = *w0;

    auto write = [&](const char* name,
                     ULong64_t n, double w) {
        const double effN = totalN > 0 ? n / totalN : 0;
        const double effW = totalW != 0 ? w / totalW : 0;

        out << name << "," << n << "," << w << ","
            << effN << "," << effW << "\n";

        std::cout << name << " : " << n
                  << " events, efficiency = "
                  << 100 * effN << "%\n";
    };

    write("All", *n0, *w0);
    write("nJet>=2", *n1, *w1);
    write("nBJet>=2", *n2, *w2);
    write("nNonBJet>=2", *n3, *w3);
    write("Both", *n4, *w4);

    return 0;
}
