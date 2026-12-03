# Applicability domain measures and inter-model disagreement as reliability signals for ADMET prediction: a pre-specified evaluation on natural products

Code, protocol and amendment log for the study of the above title.

Mani U., Ramalingam L. P., Rathinasamy S.
Green Separation Engineering Laboratory, SASTRA Deemed to be University,
Thanjavur, Tamil Nadu 613 401, India

---

## What this deposit is for

The study fixed its protocol, decision rules and controls before the analyses
were run. `PROTOCOL.md` is that protocol. `AMENDMENTS.md` records every change
made after it was fixed, each with an explicit statement of whether the results
the change could affect had already been seen. Two entries record decision-rule
gaps that were disclosed and deliberately **not** corrected, because rewriting a
rule after seeing the result it governs would make an unregistered analysis look
registered.

Read `PROTOCOL.md` before running anything. The code implements decisions made
there; changing a threshold here without adding an amendment entry breaks the
correspondence between the protocol and the analysis.

Note on terminology: the protocol was written before the corresponding analyses
but was **not** deposited with an independent timestamp before the results were
seen. The study is therefore described as *pre-specified*, never as
*pre-registered*.

---

## Contents

### Protocol and log

| File | What it is |
| --- | --- |
| `PROTOCOL.md` | The pre-specified protocol, sections 1-14 plus Appendices A-H |
| `AMENDMENTS.md` | Amendment log, 10 entries |

Appendices A-H hold the recorded results for each phase: A (H1), B (H2 pilot),
C (eight endpoints), D (H2 full panel), E (H3), F (exploratory molecular-weight
stratification), G (exploratory follow-ups A1-A5 and two corrections), H (formal
signal comparison, which retracts part of Appendix G).

### Pipeline, in run order

| Script | Stage |
| --- | --- |
| `prepare_inputs.py` | Turn raw downloads into two-column CSVs |
| `domain_pipeline.py` | Standardise structures, build the reference space, compute leverage and similarity |
| `run_predictors.py` | Run the four-member predictor panel, compute inter-model disagreement |
| `analyse_h1.py` | H1: are natural products outside the approved-drug domain? |
| `analyse_h2.py` | H2: does disagreement track domain position? |
| `check_external_units.py` | Calibrate external measured values against the training units (rule R6) |
| `prepare_external.py` | Build the external evaluation sets (rules R1-R6) |
| `run_h3.py` | H3: does error rise outside the domain? (rules R7-R10) |

### Exploratory analyses, not pre-specified

| Script | What it does |
| --- | --- |
| `analyse_mw_strata.py` | Molecular-weight stratification with rank partial correlation |
| `analyse_followups.py` | A1 disagreement vs error, A2 quadrants, A3 hERG probabilities, A4 sim* sensitivity, A5 near-analogue leakage |
| `compare_signals.py` | Head-to-head AUROC and precision@n for five candidate reliability signals against a molecular-weight null baseline |

### Figures

| Script | Figure |
| --- | --- |
| `make_figure5_workflow.py` | Workflow diagram (Figure 1 in the manuscript; all counts read from the result files) |
| `make_figure6_disagreement_error.py` | Disagreement against absolute error |
| `make_figure7_roc.py` | ROC curves for the five candidate signals |

Figures 2-4 are written by `analyse_h1.py`, `analyse_h2.py` and `run_h3.py`.
Rendered copies are in `figures/`.

### Configuration

| File | What it is |
| --- | --- |
| `external_map.json` | Endpoint map for the external sets, including the explicit unit transforms required by rule R6 |
| `requirements.txt` | Pinned package versions |

---

## Files you must add before this deposit is complete

The following were produced on the machine where the analyses were run and are
**not** included here. Copy them in from your `results/` and `data/processed/`
directories before publishing the deposit, or the scripts cannot be checked
against the numbers in the paper:

- `results/calibration.json` — the reference-space calibration, including
  `h* = 0.008544` and `sim* = 0.219`
- `results/h1_results.json`
- `results/h2_results.json`
- `results/panel_summary.json`
- `results/external_summary.json`
- the per-compound result files written by `domain_pipeline.py`,
  `run_predictors.py` and `run_h3.py`
- the provenance sidecars written alongside each result file (package versions,
  input checksums, random seeds)
- `data/processed/` — the standardised two-column CSVs

Raw inputs are **not** redistributed here. They are obtained from their
providers:

| Source | Used for |
| --- | --- |
| IMPPAT 2.0 | 17,347 phytochemicals |
| COCONUT 2.0 | 18,085-compound natural-product sample |
| Therapeutics Data Commons | Scaffold splits, seed 1 |
| AqSolDB (via TDC) | Aqueous solubility training data |
| PharmaBench | External measured values |
| `admet_ai` package resources | The 2,458-compound approved-drug reference set |

`prepare_inputs.py` reconstructs the processed sets from these originals. Note
that the approved-drug reference set is the file distributed inside the
`admet_ai` package (SHA-256 `85ebf596...de40b`), not a DrugBank export; this is
stated as a limitation in the paper.

---

## Reproducing the analysis

```
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then run the pipeline scripts in the order given above. Each writes its results
and a provenance sidecar into `results/`.

Seeds are fixed in the scripts. The TDC scaffold split uses seed 1 throughout.

---

## Licence

Code: MIT. Protocol and amendment log: CC BY 4.0.
Third-party data retain the licences of their providers and are not
redistributed here.
