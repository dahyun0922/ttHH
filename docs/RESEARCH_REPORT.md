# Research Report: Jet-Pair Features and Higgs Candidate Assignment for ttHH Classification

## 1. Research question and interpretation

This study explores how information about reconstructed jets and candidate Higgs-boson decays affects neural-network classification of simulated $t\bar tHH$ events. The selected comparison processes are $HH$ and $t\bar t$. The physics motivation is that $t\bar tHH$ production is sensitive to Higgs-sector interactions, including the top-Higgs coupling and Higgs self-interactions. However, **this is a simulation classification study**, not a coupling measurement or a cross-section extraction.

The central comparison holds the event-classifier family fixed while extending its input representation:

1. Basic event kinematics (8 variables).
2. Summary statistics of jet-pair kinematics (20 variables).
3. Candidate $H\to b\bar b$ pair kinematics selected by a dedicated assignment algorithm (23 variables).

The analysis asks whether these physically motivated representations help distinguish the three selected Monte Carlo labels, and how much information is gained at each stage.

## 2. Simulation dataset and preparation

The study uses CMS Run III 2024 NanoAODSIM at $\sqrt{s}=13.6$ TeV (`RunIII2024Summer24NanoAODv15`). The original project documents the following inventory:

| Label | Generator-level process/channel | ROOT files | Events |
|---|---|---:|---:|
| ttHH | `TTto2L2Nu-HHto2B2W` | 220 | 9,987,962 |
| HH | `HHto2B2WtoLNu2Q` | 61 | 1,199,991 |
| ttbar | `TTto2L2Nu` | 780 | 470,123,263 |
| **Total** | | **1,061** | **481,311,216** |

Reconstructed-object caches retain selected jet/lepton information, while event-feature caches store derived variables. The earlier analysis checked event counts and sums of signed generator weights against the original files. For the main classifier comparison, samples were constructed with equal representation for each process and without generator-event weights. A common test population contained **20,000 events per process, 60,000 total**. In the feature-evolution output, the per-class sample quotas are recorded as **80,000 train, 20,000 validation, and 20,000 test** with seed 42.

**Important confounder:** the simulation channels do not share an identical, inclusive decay configuration. Thus, model discrimination can reflect both production-process and generator-level decay-channel differences. This matters when interpreting the results as generalizable ttHH identification.

## 3. Event classifier and feature design

### 3.1 Baseline: 8 event-level features

The baseline inputs are:

`nSelectedJet`, `nBJets`, `HT`, `ST`, `PuppiMET_pt`, `leading_jet_pt`, `subleading_jet_pt`, `leading_lepton_pt`.

A dense feed-forward network maps these fixed-length features to three softmax scores (ttHH, HH, ttbar). The original baseline documentation specifies 64 → 64 → 32 dense hidden units, Adam optimization, and early stopping. Fully connected layers provide an appropriate straightforward baseline for tabular, engineered kinematics; their choice does not establish that they outperform graph or attention-based alternatives.

### 3.2 All-pairs: 20 features

The all-pairs input set retains the eight baseline quantities and adds 12 pair-summary statistics:

- For **b-tagged jet pairs**: minimum, mean, and maximum invariant mass; minimum, mean, and maximum pair $\Delta R$.
- For **non-b-tagged jet pairs**: the same six summaries.

This approach uses information from the distributions of available pairs rather than committing to a single Higgs/W hypothesis. For an undefined pair summary, the documented analysis uses a sentinel value of `-1`.

An earlier feature-group ablation found the following results:

| Feature set | Inputs | ttHH AUC | Test accuracy |
|---|---:|---:|---:|
| Event-only | 8 | 0.94428 | 74.740% |
| Event + b-tagged pairs | 14 | 0.94998 | 77.698% |
| Event + b-tagged and non-b-tagged pairs | 20 | 0.95179 | 78.155% |

The earlier investigation also found an AUC of approximately 0.95015 from mass-only pair statistics and 0.94997 from $\Delta R$-only statistics. Because feature groups are correlated, these results should not be assigned an independent causal interpretation.

### 3.3 Candidate assignment: closest mass and JABDT

For candidate-enhanced models, an additional three features summarize one selected b-jet pair: the pair's invariant mass, angular separation, and transverse momentum. They are appended to the 20 all-pairs features, yielding 23 inputs.

**Closest mass** chooses the pair with invariant mass nearest the nominal Higgs mass (~125 GeV). This is a physically motivated heuristic but does not ensure truth-level matching.

**JABDT (Jet Assignment Boosted Decision Tree)** instead evaluates eligible b-jet pairs using a learned ranking/classification algorithm and selects the highest-scoring candidate. Its purpose is **pair assignment**, distinct from the final DNN's **event classification**. Three kinematic features of the selected pair are passed to the event DNN; the final DNN does **not** receive the JABDT score itself or all of the JABDT's pair-level training inputs. The feature-evolution metadata specifies file-level out-of-fold JABDT models for ttHH *training* data and a full JABDT for validation/test and non-ttHH samples. Generator truth is not provided as an event-DNN input feature.

Interpret pairing correctness and event-classification accuracy as **different metrics with different denominators**. A better pair assignment does not necessarily imply a meaningful gain in event classification.

## 4. Main comparison: common balanced 60,000-event test set

Source: [`results/dnn_feature_evolution/comparison.json`](../results/dnn_feature_evolution/comparison.json). Each model is evaluated on the same balanced samples; this record reports a single training seed (42).

| Model | Inputs | Accuracy | ttHH recall | ttHH AUC |
|---|---:|---:|---:|---:|
| Baseline_8 | 8 | 74.740% | 82.875% | 0.944284 |
| Reference_allpairs | 20 | 78.155% | 83.890% | 0.951793 |
| Pair_closest_mass | 23 | 78.228% | 83.340% | 0.952141 |
| Pair_JABDT | 23 | 78.288% | 83.520% | 0.952221 |

The baseline-to-all-pairs improvement is **3.415 percentage points** in accuracy, commonly rounded to **3.42 pp**. The additional JABDT gain over all-pairs is **0.133 percentage points**, or approximately **0.13 pp**. The JABDT model achieves the highest accuracy in this particular four-model comparison, but its ttHH recall (83.52%) is slightly below that of all-pairs (83.89%).

The raw confusion matrices, with rows ordered ttHH/HH/ttbar and columns predicted in the same order, are:

**Baseline**

```text
[[16575, 1808, 1617],
 [ 1578,15157, 3265],
 [ 2002, 4886,13112]]
```

**All-pairs**

```text
[[16778, 1338, 1884],
 [ 1150,15677, 3173],
 [ 1902, 3660,14438]]
```

**JABDT-enhanced**

```text
[[16704, 1416, 1880],
 [ 1036,15833, 3131],
 [ 1843, 3721,14436]]
```

![Model confusion-matrix comparison](../results/poster_plots/a0/feature_evolution_confusion.png)

### 4.1 Other candidate-selection baselines

A separate candidate-selection study compared all-pairs (78.155%), closest mass (78.228%), minimum $\Delta R$ (78.275%), and maximum $p_T$ (78.292%) on a balanced test set. Source: [`results/dnn_pairing_comparison/comparison.json`](../results/dnn_pairing_comparison/comparison.json).

The **maximum-$p_T$ heuristic's 78.292%** is numerically comparable to the JABDT-enhanced **78.288%** from the feature-evolution study. Because the specific comparisons are recorded in separate result files, and the observed differences are tiny, **do not claim robust JABDT event-classification superiority** on the basis of these point estimates.

A larger **150,000-event** experiment compares the all-pairs and the three *heuristic* candidate-selection methods, with subgroup results by b-jet multiplicity. Source: [`results/dnn_pairing_large_test/summary.csv`](../results/dnn_pairing_large_test/summary.csv). Its overall accuracies are 78.152% (all-pairs), 78.286% (closest mass), 78.256% (minimum $\Delta R$), and 78.297% (maximum $p_T$). **JABDT is not evaluated in that table.** The subgroup denominators and definitions are contained in the accompanying [`metadata.json`](../results/dnn_pairing_large_test/metadata.json).

## 5. Validation and robustness studies performed earlier

### 5.1 Multiplicity control

The earlier study tested whether all-pairs features merely represented jet multiplicity. For one restricted group with `nBJets=2` and `nNonBJets=2`, the ttHH-versus-(HH+ttbar) AUC improved from approximately **0.8294** to **0.8690**. Some multiplicity bins have limited background counts; the result is not a universal performance estimate.

### 5.2 Multiple training seeds

A separate baseline-vs-all-pairs training experiment used seeds 42, 123, 2026, 777, and 31415 and reported the all-pairs AUC higher in each rerun. The mean AUC difference was **+0.00681**, with **0.00017 run-to-run standard deviation**. This is an estimate of training-to-training variability in that particular setup, not a confidence interval for a physical signal measurement.

### 5.3 Generator-weighted score efficiency over the full MC cache

The earlier **20-feature all-pairs model**, not the JABDT-enhanced model, was applied across the full **481,311,216 cached events**. It used the ttHH softmax score $s_{ttHH}$, with the same threshold applied to all three processes. The signed-weight efficiency was computed as

$$
\epsilon_k^{w}(c)=\frac{\sum_{i\in k,\,s_i>c}w_i^{\mathrm{gen}}}{\sum_{i\in k}w_i^{\mathrm{gen}}}.
$$

At the previously chosen cut $c=0.561638$:

| MC process | Signed-generator-weighted pass efficiency |
|---|---:|
| ttHH | 80.4277% |
| HH | 3.4985% |
| ttbar | 6.5460% |

These correspond to rejection fractions of 96.5015% for HH and 93.4540% for ttbar **within the specified MC samples**. The analysis includes events used in model training, so this result is **not a held-out generalization benchmark**. It also omits additional backgrounds and cannot be used by itself to quote realistic signal purity or statistical sensitivity.

## 6. Code organization and how to inspect the work

- Initial classifiers: `scripts/train_baseline.py`, `scripts/train_allpairs.py`.
- Matching/assignment studies: `scripts/match_higgs_jets.py`, `scripts/measure_higgs_matching.py`, `scripts/build_jabdt_dataset.py`, `scripts/train_jabdt_full.py`, `scripts/train_jabdt_oof.py`.
- Extended event classifiers: `scripts/train_dnn_feature_evolution.py`, `scripts/train_dnn_jabdt.py`, `scripts/train_pairing_comparison.py`.
- Evaluation: `scripts/evaluate_confusion_matrix.py`, `scripts/evaluate_pairing_large_test.py`.
- Figures: `scripts/plot_feature_evolution_a0.py`, `scripts/plot_poster_confusions_a0.py`.
- Workflow scripts: `run_dnn_feature_evolution.sh`, `run_dnn_jabdt.sh`, `run_jabdt_train.sh`, and related `run_*.sh` jobs.
- Descriptions: `docs/DATA_FORMAT.md`, `ttHH_DNN_analysis_summary.md`.

The original workflow uses Python, TensorFlow, Awkward Array, uproot, scikit-learn, Matplotlib, ROOT, and Slurm on an HPC system. Analysis scripts may assume locally generated ROOT caches or trained models. This report describes the recorded workflow and results; a fresh-environment end-to-end reproduction has **not** been verified.

## 7. Caveats and open tasks

1. **Limited process coverage and decay-channel confounding.** Samples use different generated decay configurations. Relevant backgrounds such as tt+heavy flavor, ttH, ttZ, and four-top are not comprehensively included.
2. **Evaluation vs measurement.** The class-balanced test setup does not represent realistic process priors or discovery significance.
3. **Uncertainty on small gains.** The JABDT-versus-all-pairs gain (~0.13 pp) is from one listed final seed and should be assessed with repeated training, uncertainties, and held-out checks before claiming a stable improvement.
4. **Independent samples.** A previous full-MC weighted efficiency calculation includes training events. Separate training/validation/test provenance is important for subsequent selection-efficiency measurements.
5. **Generator normalization.** Effective sample cross sections, filters, and branching fractions were not fully validated. Earlier cross-section-based yield estimates are preliminary and should not be presented as CMS measurements.
6. **Selection consistency.** An earlier comparison found a single jet-cleaning boundary mismatch around $\Delta R=0.4$ between ROOT C++ and Python (`ttbar/0048.root`); production use requires harmonizing those implementations.
7. **External reproducibility.** Public code excludes large caches and model weights; setup details, file lists, and environment-specific paths need adaptation.

## 8. Summary

The clearest and most reproducible conclusion of this work is that **physically motivated all-pairs jet kinematics improves DNN separation of the three selected simulated MC samples** relative to a compact event-only baseline. Learned Higgs-candidate assignment is a useful additional feature-engineering avenue, but its incremental contribution to overall event classification is small in the documented tests, and simple heuristics are competitive. The provided result JSON files and figures make this conclusion inspectable without overstating its implications for real-data ttHH searches.

---

## JABDT Higgs Candidate Assignment Performance

### Motivation and methodology

The Jet Assignment Boosted Decision Tree (JABDT) was developed
to identify the b-tagged jet pair most likely to originate from
a Higgs boson decay.

Each candidate pair is evaluated using seven input features:

- Pair invariant mass
- Pair angular separation (Delta R)
- Pair transverse momentum
- Minimum and maximum b-tag scores
- Minimum and maximum individual jet transverse momenta

The JABDT performance was compared against three conventional
pair-selection methods:

1. Closest invariant mass to 125 GeV
2. Minimum Delta R
3. Maximum pair transverse momentum

### Higgs candidate pairing accuracy

| Selection method | Official test | Full 220-file test |
|---|---:|---:|
| Closest mass | 61.62% | 61.30% |
| Minimum Delta R | 48.84% | 47.73% |
| Maximum pair pT | 47.31% | 46.29% |
| **JABDT** | **67.06%** | **66.84%** |

In the full 220-file evaluation, JABDT improved pairing accuracy
over the closest-mass baseline by **5.54 percentage points**,
with a paired 95% confidence interval of
**[+5.27, +5.83] percentage points**.

The evaluation used file-disjoint training, validation, and
test splits. The full study included 100,950 test events.

Importantly, these results are conditional on ttHH events
containing exactly one truth-matched Higgs pair among the
selected b-tagged jet candidates. They do not represent the
Higgs reconstruction efficiency over all collision events.

### Impact on event-level DNN classification

The selected Higgs candidate contributes three additional
features to the event-level classifier:

- Candidate invariant mass
- Candidate angular separation
- Candidate transverse momentum

| DNN model | Input features | Test accuracy |
|---|---:|---:|
| Baseline | 8 | 74.74% |
| All-pairs | 20 | 78.16% |
| JABDT-enhanced | 23 | 78.29% |

Although JABDT improved truth-matched Higgs candidate assignment
relative to the closest-mass method, its additional contribution
to event-level classification was modest: approximately
**+0.13 percentage points** over the All-pairs DNN.

This illustrates that better candidate assignment does not
necessarily translate into a similarly large improvement in
event-level process classification.

The event-classification results were obtained using balanced
Monte Carlo samples of ttHH, HH, and ttbar, rather than a
realistic full-background CMS collision dataset.

### Reproducibility

Detailed numerical results are available in:

- `results/jabdt/full220_results/comparison.json`
- `results/jabdt/official_results/comparison.json`
- `results/dnn_feature_evolution/comparison.json`
