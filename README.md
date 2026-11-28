# ttHH Event Classification with Deep Neural Networks

**A CMS Run III (2024) simulation study of feature engineering, Higgs candidate assignment, and three-class event classification at $\sqrt{s}=13.6$ TeV.**

This project investigates whether jet-pair kinematics and reconstructed Higgs-candidate information improve the separation of simulated $t\bar tHH$ events from two selected comparison processes, $HH$ and $t\bar t$. The principal classifier is a fully connected neural network (DNN); a separate jet-assignment boosted decision tree (JABDT) selects a candidate $H\to b\bar b$ jet pair.

> **Scope:** These are classification results for three specific, class-balanced Monte Carlo samples. They are **not** a measurement of $t\bar tHH$ production or a demonstration of performance on the complete set of CMS collision backgrounds.

[**Detailed research report**](docs/RESEARCH_REPORT.md) · [**Earlier analysis summary (Korean)**](ttHH_DNN_analysis_summary.md) · [**Data format**](docs/DATA_FORMAT.md)

## At a glance

| Event classifier | Inputs | Test accuracy | $t\bar tHH$ recall | $t\bar tHH$ one-vs-rest AUC |
|---|---:|---:|---:|---:|
| Baseline DNN | 8 | **74.74%** | 82.88% | 0.94428 |
| All-pairs DNN | 20 | **78.16%** | 83.89% | 0.95179 |
| Closest-mass candidate DNN | 23 | **78.23%** | 83.34% | 0.95214 |
| JABDT-candidate DNN | 23 | **78.29%** | 83.52% | 0.95222 |

The principal gain comes from adding **12 all-pairs jet-kinematics features**: +3.42 percentage points in overall accuracy compared with the baseline. Adding three JABDT-selected Higgs-candidate features yields a further ~0.13 percentage points over the all-pairs DNN in this single-seed comparison; this small difference should not be interpreted as established statistical superiority over simpler candidate-selection methods.

These values come from [`results/dnn_feature_evolution/comparison.json`](results/dnn_feature_evolution/comparison.json), which reports a common balanced test set of 60,000 events (20,000 per class). The earlier baseline training and multi-seed studies used other evaluation configurations and may report different values.

![DNN feature evolution: confusion matrices](results/poster_plots/a0/feature_evolution_confusion.png)

## Data

- **Source:** CMS Run III 2024 simulated NanoAODSIM, `RunIII2024Summer24NanoAODv15`.
- **Processes:** $t\bar tHH$ (`TTto2L2Nu-HHto2B2W`), $HH$ (`HHto2B2WtoLNu2Q`), and $t\bar t$ (`TTto2L2Nu`).
- **Input inventory:** 220 / 61 / 780 ROOT files and 9,987,962 / 1,199,991 / 470,123,263 events respectively (1,061 files; 481,311,216 events total).
- **Training/evaluation:** Class-balanced, unweighted MC for the core DNN comparisons; signed generator weights are used separately for the full-MC selection-efficiency study.

The samples have **different generator-level decay configurations**. This and the limited background set restrict the physics interpretation of the classifier performance. Raw NanoAOD files, large ROOT caches, and trained model binaries are not distributed in this repository.

## Method

### 1. Baseline DNN — 8 inputs

Event-level kinematics: `nSelectedJet`, `nBJets`, `HT`, `ST`, `PuppiMET_pt`, `leading_jet_pt`, `subleading_jet_pt`, `leading_lepton_pt`.

The fully connected event-classification network uses dense layers **64 → 64 → 32 → 3-class softmax**, trained with Adam and early stopping in the documented baseline setup.

### 2. All-pairs DNN — 20 inputs

Adds the minimum, mean, and maximum **invariant mass** and **$\Delta R$** of all eligible jet pairs, calculated **separately for b-tagged-jet pairs and non-b-tagged-jet pairs** (12 additional quantities). This avoids forcing one jet pair to match a chosen particle mass.

### 3. Candidate-enhanced DNN — 23 inputs

Appends three kinematic quantities of one selected b-jet pair: candidate mass $m_{bb}$, separation $\Delta R_{bb}$, and transverse momentum $p_{T,bb}$. Candidate-selection strategies include:

- **Closest mass:** Select the b-jet pair whose invariant mass is closest to the Higgs-boson mass.
- **JABDT:** Score candidate b-jet pairs with a boosted decision tree and select the highest-scoring pair.

**JABDT assigns jets; the DNN classifies the complete event.** The event DNN receives the three selected-pair kinematic quantities, **not** the JABDT score or all of its internal input variables. The JABDT-enhanced ttHH training setup uses file-level out-of-fold (OOF) assignment models, as recorded in the result metadata.

![DNN accuracy comparison](results/poster_plots/fig_classification_accuracy.png)

## Additional checks

**Candidate-selection alternatives.** For a separate same-sample comparison, all-pairs, closest-mass, minimum-$\Delta R$, and maximum-$p_T$ candidate-enhanced DNNs achieved approximately 78.16%, 78.23%, 78.28%, and 78.29% accuracy respectively. A separate 150,000-event evaluation is provided in [`results/dnn_pairing_large_test/summary.csv`](results/dnn_pairing_large_test/summary.csv). It does **not** contain a JABDT row; do not use it to claim a JABDT advantage.

**Multi-seed baseline vs all-pairs check.** Across five earlier reruns, the reported mean gain in ttHH AUC was **0.00681**, with a **run-to-run standard deviation of 0.00017**. This is not a statistical confidence interval on a measured physics quantity.

**Weighted full-MC score efficiency.** The earlier **20-input all-pairs DNN**, with a common ttHH softmax-score threshold of **0.561638**, retained **80.4277% ttHH**, **3.4985% HH**, and **6.5460% ttbar** in the full-MC signed-generator-weight evaluation. This study included training events and is **not** an independent held-out generalization test. See the [detailed report](docs/RESEARCH_REPORT.md).

## Code and workflow

| Step | Representative code |
|---|---|
| Baseline DNN | `scripts/train_baseline.py`, `train_dnn.sh` |
| All-pairs DNN | `scripts/train_allpairs.py`, `train_allpairs.sh` |
| Higgs jet matching | `scripts/match_higgs_jets.py`, `scripts/measure_higgs_matching.py` |
| JABDT dataset/training | `scripts/build_jabdt_dataset.py`, `scripts/train_jabdt_full.py`, `scripts/train_jabdt_oof.py` |
| DNN feature evolution | `scripts/train_dnn_feature_evolution.py`, `run_dnn_feature_evolution.sh` |
| JABDT-enhanced event DNN | `scripts/train_dnn_jabdt.py`, `run_dnn_jabdt.sh` |
| Evaluation and figures | `scripts/evaluate_confusion_matrix.py`, `scripts/plot_feature_evolution_a0.py` |

This project was developed on an HPC environment using Python 3, TensorFlow, NumPy, Awkward Array, uproot, scikit-learn, Matplotlib, CERN ROOT, and Slurm. Install versions compatible with the local environment and provide the input NanoAOD/cache paths separately. **The scripts have environment-specific paths and were not validated as a clean, one-command external reproduction package.** For available commands and additional analysis stages, see the existing shell scripts and [research report](docs/RESEARCH_REPORT.md).

## Reproducibility and interpretation limits

1. The evaluation is restricted to three MC process samples with differing forced decay definitions; additional relevant backgrounds are not included.
2. Class-balanced, unweighted classification accuracy does not estimate signal purity in a realistic pp collision sample.
3. The final four-model feature-evolution comparison uses one reported seed; small model differences require further uncertainty checks.
4. Full-MC generator-weighted efficiencies were computed for an earlier all-pairs classifier, and its evaluation includes training events.
5. Cross-section and generator filter/branching-fraction normalizations require validation before quoting physics yields.
6. A documented ROOT C++ vs Python jet-cleaning discrepancy near $\Delta R=0.4$ should be resolved in a future harmonized implementation.

For the full research narrative, previous ablations, and outstanding validation tasks, read [`docs/RESEARCH_REPORT.md`](docs/RESEARCH_REPORT.md). The existing Korean summary is retained as a historical record of the earlier analysis stage.

---

## JABDT Higgs Candidate Assignment

We developed a Jet Assignment Boosted Decision Tree (JABDT)
to select Higgs boson candidate b-jet pairs.

In the full 220-file evaluation, JABDT achieved a
**66.84% conditional pairing accuracy**, compared with
**61.30%** for closest-mass selection
(**+5.54 percentage points**).

Adding JABDT-selected candidate features to the event-level
DNN increased classification accuracy from **78.16% to 78.29%**.

Pairing accuracy and event-classification accuracy measure
different tasks and should not be interpreted interchangeably.

For detailed methodology, evaluation conditions, and limitations,
see [Research Report](docs/RESEARCH_REPORT.md).

[View JABDT benchmark results](results/jabdt/full220_results/comparison.json).
