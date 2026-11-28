#include <ROOT/RDataFrame.hxx>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int audit_weights(const char* sample, const char* filelist)
{
    std::ifstream input(filelist);
    if (!input)
        throw std::runtime_error("Cannot open file list");

    std::vector<std::string> files;
    std::string filename;

    while (std::getline(input, filename)) {
        if (!filename.empty())
            files.push_back(filename);
    }

    if (files.empty())
        throw std::runtime_error("Empty file list");

    std::cout << "Sample: " << sample << "\n";
    std::cout << "ROOT files: " << files.size() << "\n";

    // Single-threaded: avoid high memory usage.
    ROOT::RDataFrame df("Events", files);

    auto weighted = df
        .Define("weight_double",
                "static_cast<double>(genWeight)")
        .Define("weight_abs",
                "std::abs(weight_double)")
        .Define("weight_sq",
                "weight_double * weight_double");

    // Book all actions before triggering the event loop.
    auto nTotal = weighted.Count();
    auto nPositive = weighted.Filter("genWeight > 0").Count();
    auto nNegative = weighted.Filter("genWeight < 0").Count();
    auto nZero = weighted.Filter("genWeight == 0").Count();

    auto sumW = weighted.Sum<double>("weight_double");
    auto sumAbsW = weighted.Sum<double>("weight_abs");
    auto sumW2 = weighted.Sum<double>("weight_sq");

    const auto total = *nTotal;
    const auto positive = *nPositive;
    const auto negative = *nNegative;
    const auto zero = *nZero;

    const double sw = *sumW;
    const double saw = *sumAbsW;
    const double sw2 = *sumW2;

    if (positive + negative + zero != total)
        throw std::runtime_error(
            "Event count mismatch; check non-finite weights");

    const double negativeFraction =
        total ? double(negative) / total : 0.0;

    const double neff =
        sw2 > 0.0 ? sw * sw / sw2 : 0.0;

    std::cout << std::setprecision(17);
    std::cout << "N_total: " << total << "\n";
    std::cout << "N_positive: " << positive << "\n";
    std::cout << "N_negative: " << negative << "\n";
    std::cout << "N_zero: " << zero << "\n";
    std::cout << "Negative fraction: "
              << negativeFraction << "\n";
    std::cout << "Sum W: " << sw << "\n";
    std::cout << "Sum |W|: " << saw << "\n";
    std::cout << "Sum W^2: " << sw2 << "\n";
    std::cout << "N_eff: " << neff << "\n";

    const std::string output =
        std::string("results/validation/weight_")
        + sample + ".csv";

    std::ofstream csv(output);
    if (!csv)
        throw std::runtime_error("Cannot write CSV");

    csv << std::setprecision(17);
    csv << "sample,n_files,n_total,n_positive,n_negative,"
           "n_zero,negative_fraction,sum_w,sum_abs_w,"
           "sum_w2,n_eff\n";

    csv << sample << ","
        << files.size() << ","
        << total << ","
        << positive << ","
        << negative << ","
        << zero << ","
        << negativeFraction << ","
        << sw << ","
        << saw << ","
        << sw2 << ","
        << neff << "\n";

    csv.close();
    std::cout << "Saved: " << output << "\n";

    return 0;
}
