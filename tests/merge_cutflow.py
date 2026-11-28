from pathlib import Path
from collections import defaultdict
import csv
import math

base = Path("results/validation")
manifest = Path("config/cutflow_chunks/manifest.tsv")

expected = [
    "All", "Jet2", "BJet2", "NonBJet2", "Both"
]

totals = defaultdict(lambda: defaultdict(
    lambda: {"n": 0, "w": 0.0}
))

for line in manifest.read_text().splitlines():
    sample, chunk, _ = line.split("\t")

    path = base / "cutflow_chunks" / f"{sample}_{chunk}.csv"

    if not path.exists():
        raise RuntimeError(f"Missing: {path}")

    with path.open() as f:
        rows = list(csv.DictReader(f))

    selections = [r["selection"] for r in rows]

    if selections != expected:
        raise RuntimeError(f"Invalid rows: {path}")

    for row in rows:
        key = row["selection"]
        totals[sample][key]["n"] += int(row["n_events"])
        totals[sample][key]["w"] += float(row["sum_weight"])

# Check totals against completed MC weight audit.
for sample in ["ttHH", "HH", "ttbar"]:
    with (base / f"weight_{sample}.csv").open() as f:
        audit = next(csv.DictReader(f))

    n_expected = int(audit["n_total"])
    w_expected = float(audit["sum_w"])

    n_actual = totals[sample]["All"]["n"]
    w_actual = totals[sample]["All"]["w"]

    if n_actual != n_expected:
        raise RuntimeError(
            f"{sample}: event count mismatch "
            f"{n_actual} != {n_expected}"
        )

    if not math.isclose(
        w_actual, w_expected, rel_tol=1e-5, abs_tol=1e-5
    ):
        raise RuntimeError(
            f"{sample}: sumW mismatch "
            f"{w_actual} != {w_expected}"
        )

output = base / "cutflow_full.csv"

with output.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "sample", "selection", "n_events",
        "sum_weight", "count_eff", "weighted_eff"
    ])

    for sample in ["ttHH", "HH", "ttbar"]:
        n0 = totals[sample]["All"]["n"]
        w0 = totals[sample]["All"]["w"]

        for selection in expected:
            values = totals[sample][selection]
            n = values["n"]
            w = values["w"]

            writer.writerow([
                sample, selection, n, w,
                n / n0 if n0 else 0,
                w / w0 if w0 else 0
            ])

        print(f"{sample}: {n0:,} events verified")

print(f"Saved: {output}")
