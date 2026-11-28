# ttHH Intermediate ROOT Data Format

## Overview

Two intermediate ROOT datasets are planned:

1. Object-level ROOT
2. Event-level Feature ROOT

Source: CMS RunIII 2024 Summer24 NanoAODv15 MC

Samples:
- ttHH
- HH
- ttbar

Tree name: `Events`

## 1. Object-level ROOT

Purpose:
Preserve object information so that selection thresholds
can be changed without rereading the full NanoAOD.

No object selection or event selection is applied.

### Jet branches

| Branch | Type | Description |
|---|---|---|
| Jet_pt | RVec<Float_t> | Jet transverse momentum [GeV] |
| Jet_eta | RVec<Float_t> | Jet pseudorapidity |
| Jet_phi | RVec<Float_t> | Jet azimuth [rad] |
| Jet_mass | RVec<Float_t> | Jet mass [GeV] |
| Jet_btagUParTAK4B | RVec<Float_t> | UParT b-tag score |

### Muon branches

| Branch | Type | Description |
|---|---|---|
| Muon_pt | RVec<Float_t> | Muon transverse momentum [GeV] |
| Muon_eta | RVec<Float_t> | Muon pseudorapidity |
| Muon_phi | RVec<Float_t> | Muon azimuth [rad] |
| Muon_mediumId | RVec<Bool_t> | Medium muon ID |
| Muon_pfRelIso04_all | RVec<Float_t> | Relative isolation |

### Electron branches

| Branch | Type | Description |
|---|---|---|
| Electron_pt | RVec<Float_t> | Electron transverse momentum [GeV] |
| Electron_eta | RVec<Float_t> | Electron pseudorapidity |
| Electron_phi | RVec<Float_t> | Electron azimuth [rad] |
| Electron_cutBased | RVec<UChar_t> | Cut-based electron ID |

### Event branches

| Branch | Description |
|---|---|
| PuppiMET_pt | Missing transverse momentum [GeV] |
| genWeight | Signed generator weight |
| run | Run identifier, if available |
| luminosityBlock | Luminosity block identifier, if available |
| event | Event identifier, if available |

Notes:
- Jet_jetId is absent from the inspected source files.
- Tight Jet ID is not applied.
- Preserve negative genWeight values.
- Preserve all events, including those with zero jets.
- Event identifiers alone may not uniquely identify
  simulated events across different source files.

## 2. Event-level Feature ROOT

Status: Planned, not generated yet.

This dataset will be derived from the object-level ROOT.

### Multiplicity
- nSelectedJet
- nBJets
- nNonBJets

### Event activity
- HT
- ST
- PuppiMET_pt

### Leading object kinematics
- leading_jet_pt
- subleading_jet_pt
- leading_lepton_pt

### Reconstruction
- m_bb
- m_bb_leading
- pt_bb
- deltaR_bb_leading
- deltaR_bb_Hcand
- m_W_had

### Candidate flags
- has_bb_candidate
- has_jj_candidate

### Weight and metadata
- genWeight
- Sample label
- Event/source identifiers

Candidate quantities that cannot be reconstructed
will use documented missing-value conventions.

## 3. Current feature selection

Muon:
- pt > 15 GeV
- abs(eta) < 2.4
- mediumId = true
- pfRelIso04_all < 0.25

Electron:
- pt > 15 GeV
- abs(eta) < 2.5
- cutBased >= 3

Jet:
- pt > 30 GeV
- abs(eta) < 2.4
- DeltaR >= 0.4 from selected leptons
- Tight Jet ID not applied

b-tagging:
- UParTAK4B > 0.1272
- Working point requires further validation

These thresholds apply only when building
event-level features, not the object-level cache.

## 4. Reproducibility

Record for each completed cache:
- Source file list and campaign
- Event count
- Output branch types
- ROOT version
- Git commit
- Selection configuration, if applicable
- Creation command and date

ROOT cache files must not be committed to Git.

## 5. Implemented feature-cache schema (v1)

Implementation: `scripts/make_feature_cache.C`

Tree name: `Events`

| Branch | Description | Unit |
|---|---|---|
| sample_id | ttHH=0, HH=1, ttbar=2 | - |
| genWeight | Original signed MC generator weight | - |
| nSelectedJet | Number of selected jets | - |
| nBJets | Number of b-tagged selected jets | - |
| nNonBJets | nSelectedJet - nBJets | - |
| HT | Scalar sum of selected jet pt | GeV |
| ST | HT + selected lepton pt sums + MET | GeV |
| PuppiMET_pt | Missing transverse momentum | GeV |
| leading_jet_pt | Highest selected jet pt | GeV |
| subleading_jet_pt | Second-highest selected jet pt | GeV |
| leading_lepton_pt | Highest selected muon/electron pt | GeV |
| has_bb_candidate | At least two selected b-jets | bool |
| has_jj_candidate | At least two selected non-b jets | bool |
| m_bb | bb mass closest to 125 GeV | GeV |
| m_bb_leading | Two leading-pt b-jet invariant mass | GeV |
| pt_bb | Closest-to-125-GeV bb candidate pt | GeV |
| deltaR_bb_leading | DeltaR of leading-pt b-jet pair | - |
| deltaR_bb_Hcand | DeltaR of Higgs candidate b-jet pair | - |
| m_W_had | Non-b dijet mass closest to 80.4 GeV | GeV |

Optional source identifiers:
- run
- luminosityBlock
- event

### Missing-value handling

- Undefined leading-object quantities: -1
- Undefined reconstructed candidate quantities: -1
- Use has_bb_candidate and has_jj_candidate
  to identify invalid candidate values.
- These are storage conventions, not physical values.

### Event selection

No event-level multiplicity cut is applied.
Events with no reconstructable Higgs or W candidate
are retained.

### Sample ID policy

0 = ttHH
1 = HH
2 = ttbar

sample_id is a classification target, NOT a DNN input.

### Regeneration policy

When object-selection thresholds change,
regenerate event-level features from object-level ROOT.

Object-level ROOT does not need to be regenerated
unless the required source branches change.

### Validation status

Object-cache single-file test:
- 125000 input and output events
- 19 branches preserved
- successful ROOT Snapshot

Feature-cache single-file test:
- 125000 input and output events
- 22 branches preserved
- successful ROOT Snapshot
- Object cache size: 26 MB
- Feature cache size: 5.4 MB

Both cache types passed the initial single-file
event-count and branch-existence verification.

Per-event feature-value comparison against the
original NanoAOD is still pending.

## 6. Feature consistency validation

Test dataset:
- Sample: ttHH
- Events: 125000

Compared processing paths:
1. Original NanoAOD -> Feature ROOT
2. Original NanoAOD -> Object ROOT -> Feature ROOT

Results:
- Compared feature/metadata fields: 19
- Mismatched events: 0
- Relative comparison tolerance: 1e-5
- Validation status: PASSED

This validates the tested file only.
Full-dataset validation is pending.

## 7. Full cache production and validation

Production status: COMPLETED

Source dataset:
- CMS RunIII 2024 Summer24 NanoAODv15 MC
- Total source files: 1061
- Total events: 481311216

### Files produced

| Sample | Object ROOT | Feature ROOT | Events |
|---|---:|---:|---:|
| ttHH | 220 | 220 | 9987962 |
| HH | 61 | 61 | 1199991 |
| ttbar | 780 | 780 | 470123263 |
| Total | 1061 | 1061 | 481311216 |

### Generator weight validation

| Sample | Sum of signed genWeight |
|---|---:|
| ttHH | 9987962 |
| HH | 35550.602502387017 |
| ttbar | 37820110815.09285 |

Validation method:
- ROOT RDataFrame event counting
- Signed genWeight summation
- Comparison with the original NanoAOD audit
- Validation performed on both cache levels

Results:
- Object-level checks: 3/3 PASSED
- Feature-level checks: 3/3 PASSED
- Total checks: 6/6 PASSED
- Error logs: empty

Validation job: 3136240

### Cache structure

Object-level:
cache/objects/{sample}/{index}.root

Feature-level:
cache/features/{sample}/{index}.root

The original signed genWeight is retained.
No event-level multiplicity cut is applied.

### Validation limitations

The full dataset was verified for event counts
and signed generator-weight sums.

Per-event feature consistency was separately
tested on 125000 ttHH events with zero mismatches.

A full-dataset per-event comparison against
the source NanoAOD has not been performed.
