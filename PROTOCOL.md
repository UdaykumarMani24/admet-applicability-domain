# Applicability domain measures and inter-model disagreement as reliability signals for ADMET prediction: a pre-specified evaluation on natural products

## Pre-specified study protocol

**Title:** Applicability domain measures and inter-model disagreement as reliability signals for ADMET prediction: a pre-specified evaluation on natural products

Nov 30, 2026 · @uday

> **Status: pre-registration draft.** Everything below is to be fixed *before* predictions are generated. Record the date this document is frozen. Any change made after that date goes in a dated amendment log at the end, with the reason — not as a silent edit.

## 1. Objective and scope

This study measures whether ADMET prediction models operate inside or outside their applicability domain when applied to natural-product chemistry, and whether domain position predicts unreliability.

The motivation is a specific gap in practice. Phytochemicals are routinely passed through ADMET predictors and the output reported as if it were measurement, with no check on whether the models have training support for that chemistry. No systematic audit of this exists.

### What the study does

1. Quantifies where natural-product chemistry sits relative to drug-like descriptor space, using leverage and nearest-neighbour similarity.
2. Measures how much independent ADMET models disagree with each other on the same compound, and whether disagreement tracks domain position.
3. Tests, on an external set with measured values, whether prediction error rises for compounds outside the domain.

### What the study does not do

- It does not measure the absolute accuracy of any named public web server, and does not rank tools against each other.
- It generates no experimental data; all ground truth comes from existing measured datasets.
- It does not claim the reference set is any model's training set. The reference set is a documented stand-in for drug-like chemical space, and this limitation is stated wherever a conclusion rests on it.
- It does not recommend a threshold for routine use beyond the one it calibrates and reports.

### Why disagreement is the central measure

Inter-model disagreement requires no ground truth. If five independently built models return values spanning three log units for one compound, at least four are wrong, whatever the true value is. This makes the primary analysis possible across the full compound set, where measured values exist for almost none of it. Agreement, by contrast, does not prove correctness, so disagreement is treated throughout as a lower bound on error, never as an estimate of it.

## 2. Pre-specified hypotheses

Three hypotheses, each with a stated direction, fixed before any prediction is generated. Writing the direction down in advance is what separates a finding from a story fitted to whatever the data showed.

| ID | Hypothesis | Pre-specified direction | Primary measure |
| --- | --- | --- | --- |
| H1 | Natural-product chemistry sits further from the centre of drug-like descriptor space than approved drugs do | Phytochemical leverage *h* > approved-drug *h*; phytochemical k-NN similarity < approved-drug k-NN similarity | Cliff's delta between the two distributions, and percentage of each set beyond the calibrated thresholds |
| H2 | Inter-model disagreement increases with distance from the domain | Positive association between *h* and disagreement; negative association between k-NN similarity and disagreement | Spearman rho per endpoint, pooled across endpoints |
| H3 | Prediction error increases with distance from the domain | Median absolute error higher for compounds outside the domain than inside | Ratio of median absolute error, outside bin to inside bin, on the external measured set |

### The null result, stated in advance

Each hypothesis has a specific shape of failure, and each is a publishable outcome:

- **H1 fails** if phytochemicals occupy drug-like space about as well as drugs do. That would mean the premise of the audit is wrong and the field's practice is better founded than assumed.
- **H2 fails** if disagreement is flat with respect to domain position. That would mean domain metrics do not flag unreliable predictions, which is a direct argument against the usefulness of applicability-domain checking, including our own tool.
- **H3 fails** if error is unrelated to domain position. Combined with H2 failing, this would be a substantive negative result worth reporting.

### Exploratory, not confirmatory

Anything else the data suggests — which endpoints are worst, which structural classes flag most often, whether glycosides behave differently from terpenoids — is labelled exploratory in the paper and reported without p-values presented as confirmatory. These analyses generate hypotheses for later work; they do not test the three above.

## 3. Data sources and sets

Four sets, each with a fixed role. Record the exact version and download date of every one; a version left unrecorded makes the study unreproducible even to you.

| Set | Role | Source | Licence | Approximate size |
| --- | --- | --- | --- | --- |
| Reference | Defines drug-like space; all thresholds calibrated from it | DrugBank approved small molecules | Check DrugBank's terms before redistribution | \~2,000–2,500 after filtering |
| Query (primary) | The chemistry under audit | [IMPPAT 2.0](https://cb.imsc.res.in/imppat/) | Confirm terms with the maintainers | 17,967 phytochemicals |
| Query (secondary) | Broader natural-product space, robustness check | [COCONUT 2.0](https://coconut.naturalproducts.net/download) | CC0 | Sample 20,000 at random, seeded |
| External measured | Ground truth for H3 | [PharmaBench](https://pmc.ncbi.nlm.nih.gov/articles/PMC11387650) or equivalent | Check per dataset | 11 datasets, 52,482 entries |

### Notes on each

**Reference set.** IMPPAT 2.0 compiles manually curated information on 4,010 Indian medicinal plants, 17,967 phytochemicals and 1,095 therapeutic uses, and provides a FAIR-compliant non-redundant stereo-aware library, which is why it is the primary query set rather than a larger but noisier collection. COCONUT data is released under CC0, allowing free use, modification and distribution without restrictions, which makes the secondary set safe to redistribute with the paper.

**External measured set.** PharmaBench was built because existing open ADMET benchmark sets are limited by small dataset sizes and poor representation of compounds used in drug discovery projects. Before using it, compute InChIKey overlap against the TDC datasets the predictors were trained on, and exclude every overlapping compound. This is the leakage control; without it H3 is uninterpretable.

### Compounds in both reference and query

Some phytochemicals are themselves approved drugs — morphine, atropine, digoxin, quinine. These will appear in both sets. Do not silently drop them. Flag them by InChIKey, exclude them from the H1 comparison to keep the two groups disjoint, and analyse them separately as a positive control: phytochemicals that became drugs should fall inside the domain. If they do not, the domain metric is miscalibrated.

### Open question

Confirm DrugBank's current redistribution terms for the derived reference file before the paper is submitted. If redistribution is restricted, ship the build script and a list of accession numbers rather than the structures.

## 4. Structure standardisation

Standardisation is where silent errors live, and natural products are the worst case: salts, mixtures, sugars, undefined stereocentres and tautomers are all common. Every set passes through the identical ordered procedure, implemented once in `domain_pipeline.py`.

1. **Parse.** RDKit `MolFromSmiles` with sanitisation. Unparseable structures are rejected and counted, never silently dropped.
2. **Largest organic fragment.** `rdMolStandardize.LargestFragmentChooser` is deliberately NOT used: it prefers organic fragments and will quietly pick the ammonia out of a platinum complex, turning a coordination compound into a one-atom molecule. Fragments are split by hand instead. A disallowed element alone in its own fragment is a counter-ion, so that fragment is discarded and the organic part kept. A disallowed element inside a multi-atom fragment is a coordination complex, so the whole record is rejected. The largest remaining fragment by heavy-atom count is kept. Record how many structures were changed; for natural-product sets it will be substantial.
3. **Normalise functional groups.** `rdMolStandardize.Normalizer` applies RDKit's standard transformations so that equivalent drawings converge.
4. **Neutralise.** `rdMolStandardize.Uncharger` removes formal charges where chemically reasonable, so that a drawn salt and its free acid give the same descriptors.
5. **Element filter.** Retain only H, B, C, N, O, F, Si, P, S, Cl, Se, Br, I. Applied per fragment during step 2, and again to the chosen fragment after normalisation.
6. **Mass window.** Retain 100–900 Da, matching the reference-set definition. Reject outside it, with the count reported.
7. **Deduplicate.** By standard InChIKey, within each set and across reference and query. First occurrence kept, duplicate count reported.

### Decisions fixed in advance

- **Stereochemistry is retained** in the stored structure, but the Morgan fingerprint is computed without chirality, so two stereoisomers are treated as one point in similarity space. Stated because it affects the k-NN result for sugar-rich natural products.
- **Tautomers are not canonicalised.** RDKit tautomer canonicalisation is slow and can change the descriptor values in ways that are hard to audit at this scale. Note it as a limitation rather than apply it inconsistently.
- **Undefined stereocentres are kept.** Phytochemical records frequently have partial stereo assignment; dropping them would bias the query set toward well-characterised compounds, which is exactly the population we do not want to select for.

### Reporting requirement

Publish a rejection table: for each set, the count lost at each numbered step above, and the final retained count. A reader cannot judge the study without knowing how much of each database survived, and a large unexplained loss at one step is the first sign of a pipeline bug.

## 5. Applicability domain metrics

Two complementary measures, both calibrated from the reference set rather than set by hand. Hand-chosen thresholds are the weakest point of most applicability-domain work, and they are avoidable here because the reference set supplies its own distribution.

### Descriptor space

Six descriptors, giving *p* = 6: molecular weight, Crippen cLogP, topological polar surface area, hydrogen-bond donors, hydrogen-bond acceptors, rotatable bonds. Donor and acceptor counts use the Lipinski definitions (`CalcNumHBD`, `CalcNumHBA`), stated because RDKit offers several and they disagree.

Each descriptor is standardised using the **reference set's** mean and standard deviation, never the query set's.

### Leverage

With **Z** the *n* × *p* matrix of standardised reference descriptors and **z** a single standardised compound vector:

```latex
h = \mathbf{z}^{\top}\left(\mathbf{Z}^{\top}\mathbf{Z}\right)^{-1}\mathbf{z}
```

```latex
h^{*} = \frac{3(p+1)}{n}
```

**The scaling matters and is easy to get wrong.** Because **Z** is standardised, **Z**ᵀ**Z** equals (*n* − 1) times the correlation matrix **R**. So *h* is the squared Mahalanobis distance divided by (*n* − 1):

```latex
h = \frac{d_{M}^{2}}{n-1}
```

Using **R**⁻¹ directly instead of (**Z**ᵀ**Z**)⁻¹ inflates *h* by a factor of *n* − 1, which puts every compound at hundreds of multiples of *h*\* and makes the threshold meaningless. The mandatory check: **mean *h* across the reference set must equal *p*/*n*.** If it does not, the implementation is wrong. This is a known defect in the current Domain Check build and must be verified before any result is generated.

If the descriptor correlation matrix is near-singular — molecular weight and heavy-atom count are badly collinear, which is why heavy-atom count is not in the set — report the condition number and use a pseudo-inverse with a documented tolerance.

### Nearest-neighbour similarity

Morgan fingerprints, radius 2, 2048 bits, chirality excluded. For each compound, the **mean Tanimoto similarity to its 5 nearest reference compounds**, not to its single nearest. One neighbour is noisy; five is standard practice and more stable.

The threshold is calibrated, not chosen: *sim*\* is the **5th percentile of the reference set's own leave-one-out 5-NN similarity distribution**. By construction, 5% of approved drugs fall below it.

### Three-way verdict

| Verdict | Condition |
| --- | --- |
| Outside | *h* > *h*\* **or** mean 5-NN similarity < *sim*\* |
| Edge | Not outside, **and** (*h* > 95th percentile of reference *h* **or** similarity < 10th percentile of reference) |
| Inside | Neither |

Because the two criteria are combined with OR, their false-exclusion rates compound. Section 11 specifies the calibration check that must pass before these verdicts are used.

## 6. Predictor panel

**All predictors run locally from open-source code. No public web server is queried in bulk.** This is a deliberate design decision with three justifications: form-based servers without APIs are likely to prohibit automated bulk querying, scraped results cannot be regenerated by a reader, and the servers change without notice. Running open models locally makes the entire study reproducible from a repository.

| Predictor | Access | Training data | Notes |
| --- | --- | --- | --- |
| ADMET-AI | `pip install admet_ai` | 41 TDC datasets | Chemprop-RDKit graph neural network; runs on CPU only if no GPU |
| ADMETboost | Public server, check for local code | TDC ADMET group | XGBoost; ranked first on 18 of 22 TDC tasks |
| FP-ADMET | Open source | Mixed public | Fingerprint-based random forest, 50+ properties |
| Own baseline A | Trained in-house on TDC | TDC, our own splits | Random forest on Morgan + descriptors |
| Own baseline B | Trained in-house on TDC | TDC, our own splits | Gradient boosting, different features |

Four predictors is the minimum for a meaningful disagreement measure; five is better. Training two baselines ourselves is worth the effort because it gives full control over what data the model has seen, which matters for H3.

### Endpoint selection

Fix the endpoint list before running anything. Include only endpoints available from **at least four** predictors, and record the list in this document. Candidates: aqueous solubility, Caco-2 permeability, hERG inhibition, CYP inhibition, oral bioavailability, plasma protein binding, hepatotoxicity.

### Leakage control, which decides whether H3 means anything

ADMET-AI, ADMETboost and the in-house baselines are all trained on TDC. If H3 is tested on TDC test splits, the models have seen that data and the error estimate is invalid. The procedure:

1. Compute standard InChIKeys for every compound in the external measured set and for every compound in every TDC dataset used for training.
2. Remove from the external set any compound whose InChIKey appears in the training data of **any** panel member.
3. Report the number removed and the number remaining per endpoint.
4. If fewer than 200 compounds remain for an endpoint, drop that endpoint from H3 rather than report an underpowered result.

### Record for every predictor

Exact version string, commit hash where available, model weights checksum, random seed, and the date run. A predictor without a recorded version cannot be re-run, and "we used ADMET-AI" is not a method.

## 7. Disagreement metrics

Disagreement is the study's primary measure, so its definition is fixed here and not adjusted later.

### Regression endpoints

For compound *i* and endpoint *e*, with *M* predictors giving values *y*:

```latex
D_{i,e} = \mathrm{sd}\left(y_{i,e,1},\;\ldots,\;y_{i,e,M}\right)
```

Reported in the endpoint's native units, because a spread of 0.5 log units means something to a reader and a unitless number does not. Also record the range (max − min) as a secondary measure, since it is what a practitioner actually notices.

### Classification endpoints

Use the predicted probabilities, not the binarised calls, because thresholding discards the information we want. Primary measure is the standard deviation of predicted probabilities across predictors. Secondary measure is the normalised Shannon entropy of the binary votes, which captures the practically important case where the panel splits on the actual call:

```latex
H_{i,e} = -\frac{1}{\log 2}\sum_{c \in \{0,1\}} p_{c}\log p_{c}, \qquad p_{c} = \frac{\text{votes for } c}{M}
```

### Pooling across endpoints

Endpoints have incomparable scales, so raw disagreement cannot be averaged across them. For pooled analyses, express each compound's disagreement as a **ratio to the median disagreement of the reference set on the same endpoint**:

```latex
R_{i,e} = \frac{D_{i,e}}{\mathrm{median}_{j \in \text{reference}} D_{j,e}}
```

This makes the quantity interpretable: *R* = 3 means the panel disagrees three times as much about this compound as it typically does about an approved drug. Pooled analyses use the median of *R* across endpoints per compound.

### Two cautions that must appear in the paper

**Shared training data inflates agreement.** ADMET-AI, ADMETboost and the in-house baselines all train on TDC, so they are not independent. Their agreement is partly an artefact of a shared training set, which means measured disagreement **underestimates** true uncertainty. Report the pairwise correlation matrix between predictors so a reader can see how independent the panel really is, and state the direction of the bias explicitly: disagreement is a lower bound on error.

**Near-constant predictors produce false confidence.** If a model returns almost the same value for every compound on some endpoint — which happens when a model is poorly fit — it will appear to agree with nothing and will dominate the spread, or will flatten it. Before using an endpoint, check each predictor's prediction variance across the reference set, and exclude any predictor-endpoint pair whose standard deviation is below 10% of the reference set's measured standard deviation for that endpoint.

## 8. Statistical analysis plan

### Effect sizes carry the argument, not p-values

With roughly 18,000 query compounds against 2,000 reference compounds, almost any difference will be statistically significant. A p-value of 10⁻³⁰ on a trivial difference is not a finding. Every test therefore reports an effect size with a bootstrap confidence interval, and the text leads with the effect size.

| Hypothesis | Test | Effect size | Correction |
| --- | --- | --- | --- |
| H1 | Mann–Whitney U, phytochemical vs approved drug, on *h* and on 5-NN similarity | Cliff's delta, 95% CI by bootstrap (10,000 resamples) | Two tests, Holm |
| H2 | Spearman rho between domain metric and disagreement, computed per endpoint | rho per endpoint, plus median rho across endpoints with CI | Benjamini–Hochberg across endpoints, FDR 0.05 |
| H3 | Kruskal–Wallis across three domain bins, then pairwise Mann–Whitney | Ratio of median absolute error (outside / inside), CI by bootstrap | Benjamini–Hochberg across endpoints |

### Supporting analyses, specified now

- **Binned medians.** For H2 and H3, divide *h* into deciles and plot median disagreement or median absolute error per decile with bootstrap CIs. A monotone trend across deciles is stronger evidence than a single correlation coefficient, and it also reveals a non-monotone relationship that a rho would hide.
- **Partial correlation controlling for size.** Spearman partial correlation between *h* and disagreement, controlling molecular weight. This addresses the main confounder in Section 10.
- **Size-matched subset.** Match each phytochemical to an approved drug within ±25 Da and ±0.5 cLogP where possible, then repeat H1 and H2 on the matched pairs. If the effect survives matching, size is not the explanation.

### Rules fixed in advance

1. **No threshold tuning after seeing outcomes.** *h*\* and *sim*\* come from the formulas and percentiles in Section 5. If a reviewer requests a sensitivity analysis, run it as a clearly labelled secondary analysis; the primary result stays as pre-specified.
2. **Two-sided tests throughout**, even though the hypotheses state a direction. A result in the opposite direction is a finding, and a one-sided test would hide it.
3. **Missing predictions are not imputed.** If a predictor fails on a compound, record the failure, exclude that compound from that endpoint's disagreement calculation, and require at least 4 predictions before computing disagreement. Report the per-predictor failure rate; a predictor failing disproportionately on natural products is itself a result.
4. **Seeds recorded for every resampling step**, so every confidence interval is reproducible to the digit.

## 9. Decision rules

Written now so the conclusion is determined by the data rather than by what makes a better story later. Each hypothesis has three possible outcomes and all three are reportable.

| Hypothesis | Supported if | Refuted if | Otherwise |
| --- | --- | --- | --- |
| H1 | Cliff's delta ≥ 0.33 (medium) in the stated direction, on both *h* and similarity, with CI excluding zero | Delta < 0.15 on both measures, or CI spans zero | Reported as weak or mixed, with both numbers given |
| H2 | Median Spearman rho ≥ 0.20 in the stated direction, significant after BH, **and** a monotone trend across *h* deciles | Median rho < 0.10, or trend non-monotone with no CI excluding zero | Reported as inconclusive; state the rho and its CI |
| H3 | Median absolute error ratio (outside / inside) ≥ 1.5, CI excluding 1.0, in ≥ half the endpoints tested | Ratio CI includes 1.0 in most endpoints | Reported endpoint by endpoint with no pooled claim |

### What each outcome licenses in the paper

- **H1 supported alone.** The claim is limited to: natural-product chemistry lies outside the descriptor space of approved drugs. That is a statement about chemistry, not about model reliability. Do not extend it to reliability without H2 or H3.
- **H2 supported.** Permits the claim that domain position is associated with model uncertainty on this compound set. Still an association, not causation, and worded as such.
- **H3 supported.** The strongest available claim: being outside the domain is associated with larger prediction error on measured data. This is what would justify recommending a domain check before reporting a predicted value.
- **H2 and H3 both refuted.** Report it plainly: domain metrics did not flag unreliable predictions in this setting. This argues against routine applicability-domain checking, including against the usefulness of our own Domain Check tool. **Publish this outcome if it occurs.** It is more useful to the field than the positive result, because it is the one nobody is looking for.

### The claim the study cannot make under any outcome

That a specific public server is unreliable, or that any particular published phytochemical ADMET result is wrong. The panel is composed of open models, not the servers people actually use, and the study has no per-server ground truth. The discussion may note the implication for practice; it may not name a server as inaccurate.

## 10. Confounders and threats to validity

Each of these will be raised by a reviewer. Addressing them in the methods is cheaper than defending them in revision.

| Threat | Why it matters | Mitigation |
| --- | --- | --- |
| **Molecular size** | Natural products are larger and more complex than drugs. Disagreement may track size rather than domain position, making the finding trivial | Partial correlation controlling MW; size-matched subset analysis (Section 8) |
| **Non-independent predictors** | Panel members share TDC training data, so agreement is inflated and disagreement underestimates error | Report pairwise predictor correlation matrix; state that disagreement is a lower bound |
| **Training-set leakage into H3** | Models have seen TDC test data; error would be underestimated | InChIKey exclusion against all training sets, with counts reported (Section 6) |
| **Descriptor choice** | Leverage measures position in *our* six descriptors, not in each model's actual feature space | State plainly as a limitation; report sensitivity to a larger descriptor set as a secondary analysis |
| **Reference set is a proxy** | Approved drugs are not any model's training set; ADMET models often train on broader chemistry | Do not claim otherwise anywhere in the paper; test robustness by repeating H1 with a ChEMBL-derived reference as a secondary analysis |
| **Database quality** | Phytochemical records contain errors, wrong structures and partial stereo | Report the rejection table; sample 100 structures manually against the source literature and report the error rate found |
| **Stereochemistry discarded in fingerprints** | Sugar-rich natural products differ mainly in stereo; similarity may be overstated | Stated as a limitation; repeat the k-NN analysis with chirality enabled as a secondary check |
| **Tautomers not canonicalised** | Same compound may occupy two descriptor positions | Stated as a limitation; quantify by counting tautomer-related InChIKey near-duplicates in a sample |

### The confounder most likely to sink the paper

Size. If the entire H2 effect disappears under size matching, the honest conclusion becomes "models disagree more about large complex molecules," which is already widely assumed and much less interesting. Run the matched analysis **early**, before investing in the full pipeline, on a few thousand compounds and two endpoints. If the effect vanishes there, reconsider the framing before spending weeks on it.

This is the single most valuable thing in this protocol: a cheap test that can kill the project before it costs you a month.

## 11. Controls and sanity checks

**No analysis is believed until all five of these pass.** Each is cheap, each catches a specific class of silent failure, and each gets a line in the paper's methods.

| # | Check | Passes if | Catches |
| --- | --- | --- | --- |
| C1 | Mean leverage across the reference set | Equals *p*/*n* to three significant figures | The leverage scaling error described in Section 5 |
| C2 | Fingerprint round-trip | A reference compound re-fingerprinted scores Tanimoto 1.000 against its stored bit vector | Bit-order mismatch between the build script and the consuming code |
| C3 | Reference self-exclusion rate | ≤ 10% of approved drugs classified "outside" by their own calibrated thresholds | Miscalibrated OR-combined criteria |
| C4 | Known-drug phytochemicals | Morphine, atropine, quinine, digoxin and similar classify "inside" | A domain metric that flags everything natural as foreign regardless of drug status |
| C5 | Predictor variance | Every predictor-endpoint pair has prediction SD ≥ 10% of the reference set's measured SD | A degenerate model that returns near-constant values |

### If a check fails

Stop and fix the implementation. Do not adjust the check to pass, and do not proceed with a note that it failed. C1 and C2 are correctness checks on the code; a failure there means every downstream number is wrong. C3 and C4 are calibration checks; a failure means the thresholds, not the data, need revisiting, and the revision happens before any hypothesis is tested and is recorded in the amendment log.

### A note on C2

This check exists because the current Domain Check web app has no such test. Its JavaScript accepts whatever bit layout RDKit's WebAssembly build returns and compares it against a fingerprint file written by Python RDKit. If the two pack bits in opposite order, every similarity is wrong and nothing throws an error. The fix is to store one canonical SMILES plus its expected bit vector in the calibration JSON, and assert the round trip at startup. Build it into the pipeline now so both the study and the tool inherit it.

## 12. Reproducibility

The study's main methodological advantage over any web-server-based audit is that a reader can regenerate every number. Protect that.

### Captured at run time

- Exact versions of Python, RDKit, NumPy, SciPy and every predictor package, written to a `environment.txt` by the pipeline itself, not by hand.
- Git commit hash of the analysis code for every run that produces a reported number.
- Random seeds for every stochastic step: bootstrap resampling, the COCONUT subsample, any model training.
- Download date and version string for each database.

### Repository layout

```markdown
admet-audit/
  domain_pipeline.py        standardisation + domain metrics
  run_predictors.py         panel execution, one output file per predictor
  analyse.py                hypotheses H1-H3, figures, tables
  checks.py                 C1-C5, run before analyse.py
  data/
    raw/                    as downloaded, never edited
    processed/              standardised structures + domain metrics
  results/
  environment.txt
  AMENDMENTS.md
```

`data/raw/` is never modified. Every transformation is a script, so the chain from download to figure is inspectable.

### Deposition

Deposit on Zenodo for a DOI: the code, the processed structures and domain metrics, the predictor outputs, and this protocol with its freeze date. Where a source licence prevents redistribution of structures, deposit accession lists and the build script instead, and say which.

### Amendment log

`AMENDMENTS.md` records every change made to this protocol after the freeze date: what changed, when, why, and whether it was made before or after seeing the relevant results. A change made after seeing results is not automatically wrong, but it must be visible, and the affected analysis is reported as exploratory rather than confirmatory. An undisclosed post-hoc change is the difference between a study and a story.

## 13. Planned figures and tables

Specified in advance so the analysis produces the paper rather than the paper being assembled from whatever the analysis produced.

| Exhibit | Content | Serves |
| --- | --- | --- |
| Figure 1 | Williams-style plot: leverage on x, 5-NN similarity on y, approved drugs and phytochemicals in two colours, *h*\* and *sim*\* drawn as lines | H1 |
| Figure 2 | Median disagreement ratio *R* per leverage decile, with bootstrap CIs, one panel per endpoint | H2 |
| Figure 3 | Median absolute error by domain verdict (inside / edge / outside) on the external measured set, one panel per endpoint, n per bin annotated | H3 |
| Figure 4 | Pairwise predictor correlation heatmap, showing how independent the panel actually is | Honesty about the disagreement measure |
| Table 1 | Rejection table: counts lost at each standardisation step, per set | Methods transparency |
| Table 2 | Control checks C1–C5 with their measured values and pass status | Methods transparency |
| Table 3 | Per-endpoint summary: n, predictors used, median *R*, Spearman rho with CI, H3 error ratio with CI | H2, H3 |
| Supplementary | Full per-compound output: structure, InChIKey, descriptors, *h*, similarity, verdict, per-predictor values | Reuse by others |

### Figure 1 is the paper's single most important exhibit

It shows in one glance where natural-product chemistry sits relative to drug space, with the thresholds visible. If the two clouds overlap heavily, H1 is refuted and the reader sees it immediately. Draw it before anything else; it will tell you early whether the project has a finding.

### Design notes

For Figure 1, roughly 20,000 points will overplot badly. Use density contours or hexbin for the phytochemical cloud with the reference set as points on top, not 20,000 semi-transparent markers. Annotate n for every group in every panel. Use the same colour for "phytochemical" and the same for "approved drug" in every figure, and do not rely on colour alone for the verdict bins in Figure 3.

## 14. Timeline and commitments

The plan is gated rather than linear: each phase has a condition that must hold before the next one starts, so the project can be stopped cheaply instead of expensively.

&#91;embedded content: study plan · 4 phases, 3 gates\]

The second gate is the one that matters. If the H2 effect does not survive size matching on 3,000 compounds and two endpoints, it will not survive on 18,000 compounds and seven, and the framing should be reconsidered before weeks 4 to 10 are spent. Reaching that gate costs about three weeks; skipping it risks ten.

### Commitments made in advance

1. **Publish the outcome whichever way it falls.** A result showing that domain position does not predict unreliability is reported with the same prominence as the positive result, including where it argues against our own tool.
2. **Freeze this document before predictions are generated.** Record the freeze date here, and log every later change in `AMENDMENTS.md` with its reason and whether results had been seen.
3. **Run the controls before the hypotheses.** No hypothesis is tested until C1 to C5 pass, and their measured values appear in the paper as Table 2.
4. **Name no server as inaccurate.** The panel is open models, not the servers in common use; the discussion may note implications for practice but makes no claim about a named tool's accuracy.

### Freeze record

Protocol frozen on: *to be completed before the first predictor run.*

Signed off by: *list all authors who have read and agreed this version.*

## Appendix A. H1 result, 30 November 2026

**Sections 1 to 14 above are the pre-registration and are left exactly as written before any data was seen.** This appendix records what was found. H2 and H3 remain unrun and unamended.

### Outcome

**H1 as specified is `weak_or_mixed`, not supported.** Section 9 required a medium effect on *both* measures. Only one delivered. The decomposition is the finding, and because both measures were pre-specified separately with stated directions, reporting it is confirmatory rather than post-hoc.

| Measure | IMPPAT | COCONUT | Size-matched |
| --- | --- | --- | --- |
| Leverage, Cliff's delta | +0.156 \[+0.133, +0.181\] | +0.186 \[+0.164, +0.207\] | **refuted** in both |
| Similarity, Cliff's delta | -0.448 \[-0.471, -0.426\] | -0.534 \[-0.554, -0.513\] | **supported** in both |
| Outside the domain | 25.6% (2.9x) | 33.0% (3.7x) | 21.9% and 25.6% vs \~8.5% |
| Median MW | 311 Da | 413 Da | reference 335 Da |
| Spearman *h* vs MW | 0.622 | 0.692 | reference 0.326 |

Reference set: 2,458 approved drugs retained from 2,845. Baseline 8.9% outside. *h*\* = 0.008544, *sim*\* = 0.2191. Overlapping compounds excluded: 178 IMPPAT, 66 COCONUT. Seed 20261130, 2,000 bootstrap resamples.

### What the data showed

Under size matching (±25 Da, ±0.5 cLogP, \~2,440 pairs per set) the similarity effect **strengthened** — -0.448 to -0.496 for IMPPAT, -0.534 to -0.573 for COCONUT — while the leverage effect collapsed, to +0.011 with a CI spanning zero for COCONUT. Molecular weight was suppressing the structural signal, not creating it. For IMPPAT the size explanation fails outright: its phytochemicals are *smaller* than the reference drugs.

So natural products sit inside drug-like physicochemical space but outside drug-like structural space. Leverage, which correlates with MW at rho = 0.62 to 0.69, cannot see this; fingerprint similarity can.

### What this licenses, and what it does not

Permitted: that natural-product chemistry is structurally dissimilar to approved drugs by a medium-to-large margin that survives size matching, and that leverage and similarity disagree on this population.

Not permitted: claiming H1 was supported; claiming the divergence between the two metrics was predicted. It was not. The implication that leverage-based applicability domain checking under-detects this for natural products belongs in the Discussion, framed as what the data showed.

### Noted for the methods

The mass window removed 865 IMPPAT and 1,894 COCONUT compounds, which are the largest and therefore the most likely to score outside. Both estimates are lower bounds.

COCONUT contains a block of 769 dietary lipids (median MW 810 Da, 44 rotatable bonds), 610 of which take triheptanoin as their nearest approved drug. They raise COCONUT's leverage distribution but sit above *sim*\*, so they do not affect the surviving result. They are reported, not excluded.

## Appendix B. H2 pilot result, 30 November 2026

Phase 2 pilot: two endpoints, four predictors, 5,458 compounds (2,458 reference drugs plus 3,000 IMPPAT phytochemicals, seed 20261130). Panel: `rf_morgan`, `hgb_desc`, `et_maccs`, `admet_ai`.

### Outcome: supported on one endpoint, inverted on the other

| Endpoint | Metric | rho | partial rho (MW) | Pre-specified verdict |
| --- | --- | --- | --- | --- |
| Solubility\_AqSolDB | leverage | +0.193 | **+0.028** | weak |
| Solubility\_AqSolDB | similarity | -0.246 | **-0.278** | **supported** |
| hERG | leverage | +0.002 | +0.013 | refuted |
| hERG | similarity | **+0.094 (wrong sign)** | +0.095 | refuted |

Disagreement by verdict, solubility: 1.03x inside, 1.30x edge, 1.38x outside. hERG: 1.06x, 1.02x, 1.02x -- flat and faintly inverted.

### What held

The solubility similarity association survives and strengthens under molecular-weight control, is negative in all three weight tertiles, and is near-monotone across deciles (-0.988). This is the third independent route to the same conclusion, after H1 and the H1 size-matched analysis: **similarity carries the signal, leverage is molecular weight.**

The association **saturates**. Deciles 1 to 4 sit flat at 1.35 to 1.39x, then fall steeply. Past a certain dissimilarity, models do not disagree more; they are all equally lost. The metric therefore discriminates near the boundary and poorly far outside it.

### What did not, and why it matters

hERG inverted: disagreement is *lower* for compounds least like approved drugs, monotonically. The diagnostic confirms the mechanism -- unanimous "not a blocker" calls rise from 19.0% inside to 31.0% outside, and mean predicted probability falls from 0.489 to 0.447. Every model confidently predicts the unfamiliar chemistry is safe, and models sitting near probability 0 cannot disagree.

**Agreement there reflects shared ignorance, not reliability** -- and it fails on a safety endpoint, on unfamiliar chemistry, which is the case where a confident wrong answer does most harm.

The deeper cause is a design limitation the pilot exposed. Median prediction SD for hERG is 0.218 on a 0-1 scale, for every compound regardless of verdict: the panel is uncertain about nearly everything, because the hERG models were trained on 458 compounds. The applicability domain here is calibrated against 2,458 approved drugs, which does not describe those models' training space at all. For solubility (6,986 training compounds, drug-like) the proxy holds. For hERG it does not, so H2 was never testable there.

### Gate decision

**Conditional pass.** Proceed to the full run, with the design change recorded in the amendment log: domain metrics computed against each endpoint's own training set alongside the DrugBank-referenced ones. Endpoint selection should separate task type from training-set size, so the split between these two results can be attributed.

### What this licenses

Permitted: that inter-model disagreement rises with structural dissimilarity for a data-rich regression endpoint, modestly (1.0x to 1.4x) and with saturation; and that it does not for a data-poor classification endpoint, where it inverts.

Not permitted: a general claim that disagreement predicts unreliability. Two endpoints, one each way. The hERG inversion must be reported with equal prominence, not as an anomaly.

## Appendix C. Endpoint list, fixed 30 November 2026

Section 6 requires the endpoint list to be recorded in this document before predictions are run. Eight endpoints, fixed here **before the full run** and after the pilot. The two pilot endpoints are retained so the full run can be checked against them.

All eight are TDC ADMET benchmark datasets and all eight appear as output columns of ADMET-AI, so every panel member covers every endpoint. TDC split is unchanged from the pilot: scaffold, seed 1.

| Cell | Endpoint | n | Task |
| --- | --- | --- | --- |
| Regression, data-rich | `solubility_aqsoldb` *(pilot)* | 9,982 | regression |
| Regression, data-rich | `ld50_zhu` | 7,385 | regression |
| Regression, data-poor | `caco2_wang` | 910 | regression |
| Regression, data-poor | `half_life_obach` | 667 | regression |
| Classification, data-rich | `cyp3a4_veith` | 12,328 | classification |
| Classification, data-rich | `ames` | 7,278 | classification |
| Classification, data-poor | `herg` *(pilot)* | 655 | classification |
| Classification, data-poor | `dili` | 475 | classification |

### Why this design

The pilot gave opposite answers on two endpoints: H2 supported for solubility, inverted for hERG. Three explanations were available -- task type, training-set size, or something specific to those endpoints. A 2x2 separates the first two.

The size gap is unambiguous: 7,278 against 910 between the nearest data-rich and data-poor cells, a 15-fold range across the panel.

**Each cell deliberately mixes easy and hard chemistry.** Physicochemical properties are intrinsically easier to predict than toxicity, so a panel of solubility and lipophilicity against hERG and DILI would confound task type, training size and intrinsic difficulty together. Pairing `solubility_aqsoldb` with `ld50_zhu`, and `cyp3a4_veith` with `ames`, puts one physicochemical or pharmacokinetic endpoint and one toxicological endpoint in the same cell. If results then split by cell rather than by chemistry type, the explanation is size and task, not difficulty.

### Pre-specification status

Fixed before the full run, so the full-run analysis is confirmatory. The two pilot endpoints were chosen before any H2 result was seen; the other six were chosen after the pilot but before any prediction was generated for them. This distinction is recorded here rather than left implicit.

## Appendix D — H2 full-panel result (2 December 2026)

**Sections 1–14 as pre-registered; Appendix C fixed the panel before any prediction was run.** Eight endpoints predicted for 37,890 compounds (IMPPAT 18,314 + COCONUT sample 20,000, less rejections) by four predictors: `rf_morgan`, `hgb_desc`, `et_maccs`, `admet_ai`. Two endpoints fell below the section 6 skill bar (two in-house models at R² ≥ 0.30 or AUROC ≥ 0.70) and were excluded from the primary analysis: `LD50_Zhu` (R² 0.110 / 0.054 / 0.147) and `Half_Life_Obach` (0.145 / −0.177 / −0.348, log₁₀ hours). Six endpoints remain, one per 2×2 cell except classification, which has two each.

### Outcome: H2 supported for one endpoint of six

Similarity, both reference frames. Negative ρ is the predicted direction (less similar → more disagreement); partial(MW) is the rank partial correlation controlling molecular weight.

| Endpoint | Cell | ρ (DrugBank) | partial | ρ (endpoint) | partial | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| Solubility\_AqSolDB | regression/rich | −0.242 | −0.259 | −0.341 | −0.289 | **supported**, both frames |
| AMES | classification/rich | −0.118 | −0.126 | −0.176 | −0.130 | weak |
| CYP3A4\_Veith | classification/rich | −0.108 | −0.131 | −0.014 | −0.020 | refuted |
| DILI | classification/poor | −0.040 | −0.045 | +0.002 | +0.008 | refuted |
| Caco2\_Wang | regression/poor | −0.011 | −0.012 | +0.021 | +0.000 | refuted |
| hERG | classification/poor | +0.131 | +0.131 | +0.050 | +0.051 | refuted, sign inverted |

Leverage is supported nowhere. Raw ρ runs +0.015 to +0.173 and is positive for every endpoint, but partial(MW) is **negative** for AMES, CYP3A4, DILI and Solubility in both frames — most sharply for CYP3A4 in the endpoint frame, ρ +0.015 with partial −0.350. It stays positive only for Caco2 (+0.123 / +0.087) and hERG (+0.059 / +0.083). This reproduces Appendix A at panel scale: descriptor leverage, as the OECD approach computes it, is molecular weight wearing a statistic's clothes.

Disagreement by DrugBank verdict, as a ratio to the reference median — inside / edge / outside: Solubility 1.18 / 1.41 / 1.40; CYP3A4 1.06 / 1.14 / 1.21; DILI 1.08 / 1.06 / 1.12; AMES 0.96 / 1.01 / 1.10; Caco2 1.03 / 1.01 / 1.08; hERG 1.08 / 1.04 / 1.07. Only Solubility shows a ratio a user would notice. Its edge and outside bins are tied (1.41 vs 1.40), the same saturation seen in the Appendix B deciles: the penalty is paid on leaving the domain, not on going further out.

### The excluded endpoints are the finding

Run with `--no-skill-filter`, `LD50_Zhu` gives the **strongest** similarity association in the entire study: ρ −0.315 (DrugBank) and −0.411 (endpoint), partial −0.334 and −0.363, disagreement 1.32× outside. It is produced by three models whose best R² is 0.147 — a panel that cannot predict acute toxicity at all. `Half_Life_Obach` runs the other way, similarity inverted (+0.074 / +0.042).

This is what the pre-specified skill bar exists to catch, and it earned its place. Disagreement among unskilled models tracks structural novelty without tracking error: such models differ most on unfamiliar scaffolds whether or not their predictions there are worse, because none of their predictions anywhere are any good. Had the bar been added after seeing this, the study would have no defence. It was in section 6 before the panel ran.

### Sensitivity to panel composition

Dropping `et_maccs` (the weakest in-house model) moves two verdicts across the weak/supported line:

- Solubility **leverage** becomes `supported` in the DrugBank frame at ρ +0.224 — with partial(MW) **+0.003**. The whole association is molecular weight. This is the section 9 gap in plain view: the rule asks for sign, significance and monotonicity, and not for the MW control, so a correlation with nothing left in it after controlling MW still reads as support. Disclosed in the amendment log, not corrected.
- AMES endpoint-frame **similarity** becomes `supported` (ρ −0.218, partial −0.181).

Only **Solubility similarity** holds `supported` across both panels and both frames. Every other verdict near the boundary is a function of which models are in the ensemble, which is an argument for reporting the disagreement metric as panel-dependent rather than as a property of the compound.

### hERG, confirmed at scale

The pilot inversion is not an artefact of the pilot. At n = 37,890 the four models **agree more** on compounds outside the drug-like domain (ρ +0.131, p\_BH 3e-144). The mechanism diagnosed in Appendix B stands: bounded probability outputs trained on 458 compounds, converging on "not a blocker" for anything structurally unfamiliar. Agreement here is shared ignorance, and a user reading an ADMET server's consensus as confidence would be most misled exactly where they are most at risk.

### Gate decision

**Proceed to phase 3.** H2 as a general claim is refuted: inter-model disagreement is not a usable domain signal across ADMET endpoints. The surviving claim is narrow and should be stated that way — for an unbounded continuous endpoint with a large, diverse training set, disagreement rises as structural similarity to the drug-like reference set falls, by roughly 1.2× to 1.4×.

H3 is now the load-bearing test. Disagreement is a proxy; whether error itself rises outside the domain requires external measured values, and nothing in Appendix D licenses a claim about accuracy.

### What this appendix permits and does not

Permitted: drafting H2 methods and results; the PharmaBench acquisition and InChIKey leakage filter for H3; Figure 2 as specified.

Not permitted: changing the section 9 rule, the skill bar, the panel, the metrics or the 2×2 design; dropping `et_maccs` from the primary analysis; promoting the `LD50_Zhu` or sensitivity-run results to primary findings.

## Appendix E — H3 result, external measured data (2 December 2026)

**Sections 1–14 as pre-registered; rules R7–R10 and the disclosed gap in section 9's H3 threshold were logged before this run.** External measured values from PharmaBench (Niu et al., Sci Data 2024; github.com/mindrank-ai/PharmaBench), restricted to compounds absent from the TDC dataset for each endpoint — train, valid and test — by InChIKey connectivity block. Two of the eight endpoints have an external counterpart: water solubility and AMES. CYP3A4 was excluded because PharmaBench measures it as a continuous inhibition value against TDC's binary qHTS call, and hepatic half-life because microsomal clearance is a different quantity. Caco2, hERG, DILI and LD50 have no counterpart in PharmaBench at all.

Controls: the rebuilt DrugBank reference space holds 2,458 records and reproduces stage 1's calibrated thresholds, *h*\* = 0.008544 and *sim*\* = 0.2191 (check C7 PASS). The leave-one-out similarity routine reproduces `ReferenceSpace.knn_sim` to 1.1e-16 and 2.2e-16 on compounds absent from the reference set (check C6 PASS); 32 AMES and 490 solubility compounds were themselves approved drugs and received leave-one-out values under rule R8.

### Outcome: neither supported nor refuted

Primary measure, panel median absolute error by the section 5 three-way verdict in the DrugBank frame:

| Endpoint | n | Inside | Edge | Outside | Ratio | 95% CI | CI excludes 1.0 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Solubility\_AqSolDB | 8,415 | 0.9135 (6,961) | 0.9861 | 1.1706 (734) | **1.281** | 1.186–1.354 | yes |
| AMES | 1,664 | 0.3578 (1,099) | 0.3689 | 0.4005 (258) | **1.119** | 1.009–1.204 | yes |

Both ratios are above 1.0 with intervals excluding it, and both are monotone across the three bins. Neither reaches the pre-specified 1.5. Section 9 therefore gives **reported per endpoint, no pooled claim**: H3's direction is confirmed and its registered effect size is not.

Secondary bins, solubility: endpoint frame 1.300 (1.248–1.359), leverage tertiles 1.395 (1.340–1.453), similarity tertiles 1.151 (1.108–1.200). AMES: endpoint frame 0.950 (0.878–1.079), leverage tertiles 1.012, similarity tertiles 1.047 — the DrugBank frame carries the AMES effect and the endpoint frame does not, the reverse of the Appendix D pattern.

Per model, solubility: `hgb_desc` 1.634 (1.501–1.762), `admet_ai` 1.299, `rf_morgan` 1.191, `et_maccs` 1.181. AMES: `admet_ai` 1.289, `rf_morgan` 1.115, `et_maccs` 1.082, `hgb_desc` 0.786 (0.610–0.960, inverted). The panel median was fixed as primary under R9 before these were seen; they are reported, not selected from. Note that `hgb_desc` is simultaneously the strongest solubility model (R² 0.689) and the only one clearing 1.5, and the only inverted model on AMES.

### What the inside-domain error means

The practically important number is not the ratio but its denominator. Inside the applicability domain the panel's median absolute error on solubility is **0.91 log units** — a prediction wrong by roughly a factor of eight. Outside, 1.17 log units, a factor of fifteen. The domain flag is not separating reliable predictions from unreliable ones; it is separating bad ones from slightly worse ones. Any claim that an applicability-domain warning tells a user when to trust an ADMET prediction has to contend with that denominator.

### Disagreement and error are carried by different measures

In Appendix D, similarity carried the disagreement signal and leverage's partial correlation went negative once molecular weight was controlled. Here the ordering reverses: leverage tertiles give the larger error ratio (1.395) and similarity tertiles the smaller (1.151). Taken at face value this would mean inter-model disagreement and distance-based unreliability are distinct phenomena, and that using the first as a proxy for the second — standard practice, and the premise of H2 — is unsound.

It cannot be claimed on this evidence. Leverage correlates with molecular weight at 0.62–0.69 (Appendix A), and larger molecules are harder to predict for reasons unrelated to domain position, so the leverage ratio may be a size effect. The test is the error ratio computed within molecular-weight strata. That analysis is **exploratory**, outside the registration, and will be labelled as such wherever it appears.

### Gate decision

**Phase 3 complete.** The three hypotheses together give: natural products sit outside drug-like structural space but inside its physicochemical envelope (H1); the models' disagreement registers that distance for one endpoint of six (H2); their error registers it for both endpoints testable, reliably but at about 1.3x rather than the 1.5x registered as meaningful (H3).

A further limitation belongs with H3 rather than in the general discussion: 79% of PharmaBench's AMES compounds were already in TDC's AMES set, at 99.5% label agreement. For the well-studied endpoints there is little public measured data left that the public models have not trained on, which is why H3 rests on 1,664 AMES compounds and why six endpoints could not be tested at all.

### What this appendix permits and does not

Permitted: drafting the H3 methods and results; the MW-stratified exploratory analysis, labelled exploratory; Figure 3; the abstract, discussion and conclusion, which were gated on this result.

Not permitted: relaxing the 1.5 threshold, the leakage filter or rules R1–R10; promoting `hgb_desc` or any secondary binning to primary; pooling the two endpoints into a single claim; stating the leverage-versus-similarity reversal as a finding before the MW-stratified check is run.

## Appendix F — exploratory: is the leverage-error association reducible to size? (2 December 2026)

**EXPLORATORY. NOT PRE-REGISTERED.** No section 9 rule covers this analysis and none was invented for it. It cannot support, refute or qualify H2 or H3, and it decides one thing only: whether the contrast between Appendix D and Appendix E may be stated as a finding. It is labelled exploratory wherever it appears in the manuscript.

Appendix E found leverage tertiles giving a larger error ratio (1.395) than similarity tertiles (1.151) — the reverse of Appendix D, where similarity carried disagreement and leverage's partial correlation went negative under the MW control. Leverage correlates with molecular weight at 0.62–0.69, so the obvious rival explanation is that the leverage ratio is a size effect.

### Result: the contrast is real, and it is not the one first described

Solubility, n = 8,415. Error ratio recomputed within molecular-weight quartiles:

| MW stratum | n | Leverage ratio | Similarity ratio |
| --- | --- | --- | --- |
| 142–240 | 2,104 | 1.198 \[1.104, 1.301\] | 1.302 \[1.191, 1.415\] |
| 240–306 | 2,104 | 1.221 \[1.120, 1.330\] | 1.321 \[1.229, 1.445\] |
| 306–390 | 2,103 | 1.192 \[1.096, 1.323\] | 0.972 \[0.902, 1.063\] |
| 390–893 | 2,104 | 1.526 \[1.412, 1.667\] | **0.741 \[0.686, 0.814\]** |

Leverage clears 1.0 with the interval excluding it in **every** stratum, and rises in the heaviest. Similarity is significantly positive in the two light strata and significantly **inverted** in the heaviest: among large molecules the panel's error is *lower* for the structurally dissimilar compounds. The pooled similarity ratio of 1.151 and its MW-controlled partial of −0.042 are both artefacts of averaging two opposite relationships, so the similarity ratio is reported per stratum and never pooled.

Correlations of absolute error with domain position, solubility:

| Measure | rho | partial (MW) | partial (MW, cLogP) |
| --- | --- | --- | --- |
| leverage | +0.2194 | +0.1529 | +0.1862 |
| similarity | −0.0851 | −0.0422 | −0.0473 |

Controlling cLogP alongside MW **strengthens** the leverage association rather than weakening it. The rival explanation that descriptor outlyingness predicts solubility error through extreme lipophilicity — mechanistically obvious, and the reason the control was added — is not supported.

### The statement this licenses, and its limit

Statable, labelled exploratory: for aqueous solubility, prediction error tracks descriptor-space leverage in every molecular-weight stratum, and the association is not reducible to molecular weight or lipophilicity; whereas structural similarity, which carried the disagreement signal in Appendix D, has no single relationship with error, reversing sign between light and heavy molecules.

The limit is worth stating plainly. Leverage is computed over six descriptors, two of which are now controlled; the residual association may rest on the remaining four, and controlling all six would be controlling leverage itself. So the claim is not that the leverage-error association is free of any descriptor explanation — that claim is unavailable by construction — but that it is not reducible to the two descriptors most obviously confounded with it.

If it holds, the implication for practice is that inter-model disagreement and descriptor-space distance are tracking different things, and that disagreement, which is what ensemble ADMET servers expose to users, is not the quantity associated with error.

### AMES contributes nothing to this question

Leverage: 0.999, 0.982, 0.979, 1.048, every interval spanning 1.0. Similarity: 1.018, 1.395, 0.871, 1.069 — significant in opposite directions in adjacent strata. At 1,664 compounds with 258 outside the domain this is noise, and it is reported as noise rather than read for a pattern.

### Tooling note

The first version of this analysis summarised each measure by the mean of its stratum ratios, which averaged 1.302, 1.321, 0.972 and 0.741 into 1.084 and reported a stable weak effect where the effect actually reverses. The summary was replaced by a sign-consistency test across strata; the mean is retained in the output for reference only and decides nothing. The two-variable partial was verified to reduce a wholly cLogP-mediated association from +0.58 to +0.01 on synthetic data before being applied here.

## Appendix G — exploratory follow-ups, and two corrections (2 December 2026)

**EXPLORATORY. NOT PRE-REGISTERED.** Five analyses added after the primary results were complete, prompted by external review of the manuscript draft. No section 9 rule covers them and none was created. They use only the per-compound error files; no prediction was recomputed. They cannot change the H1, H2 or H3 verdicts, and two of them correct errors in earlier appendices rather than adding findings.

### A1. Disagreement predicts error better than domain position does

The draft asserted that inter-model disagreement does not track error. **No analysis in this study tested that.** H2 related disagreement to domain position; H3 related error to domain position; the link between them was inferred from the pair and never measured. Computed directly on the external compounds:

| Endpoint | rho | partial (MW) | partial (MW, cLogP) | High/low disagreement tertile | Domain-position ratio (Appendix E) |
| --- | --- | --- | --- | --- | --- |
| Solubility\_AqSolDB | +0.454 | +0.393 | +0.361 | **2.073** \[1.980, 2.175\] | 1.281 |
| AMES | +0.163 | +0.163 | +0.178 | **1.249** \[1.157, 1.337\] | 1.119 |

Median absolute error across solubility disagreement tertiles: 0.621, 0.890, 1.287 log units.

Disagreement is associated with error more strongly than domain position is, on both endpoints, and the association survives both descriptor controls. The assertion in the draft was not merely unsupported but backwards, and has been reversed throughout.

This is compatible with Appendix D. Domain position is a poor predictor of disagreement for five of six endpoints; disagreement is nonetheless the better predictor of error. Both hold, and together they locate the weakness in the applicability-domain measures rather than in the ensemble. For a user with several models in hand, their spread carries more information about likely error than a domain verdict does.

One caveat belongs with it: all four panel members draw on the same benchmark collection, so this is disagreement within a dependent panel, and it is measured on two endpoints.

### Correction 1. The three-way rule was misdescribed in the manuscript draft

The draft stated that a compound is inside the domain when it passes both thresholds, outside when it fails both, and at the edge otherwise. `ReferenceSpace.verdict` is **disjunctive**: a compound is outside if *h* > *h*\* **or** *sim* < *sim*\*; of those passing both, it is at the edge if *h* exceeds the 95th percentile of reference leverage (0.007575) or *sim* falls below the 10th percentile (0.2413); otherwise inside. Sections 1–14 and the appendices describe the thresholds correctly; the error was in the manuscript's prose and is now fixed. The primary bins are unchanged, and no reported number moves.

The consequence is worth stating: the outside bin is dominated by similarity failures. For the external solubility set, of 735 outside-domain compounds, 612 fail similarity alone, 119 fail leverage alone and 4 fail both.

### A2. Decomposition of the outside bin

| Quadrant | n | Median AE | Ratio to inside |
| --- | --- | --- | --- |
| Passes both | 7,680 | 0.921 | — |
| Similarity failure only | 612 | 1.071 | 1.162 |
| Leverage failure only | 119 | 1.929 | **2.094** |
| Both | 4 | 5.648 | 6.131 |

The leverage-only group is one fifth the size of the similarity-only group and carries twice the inside-domain error. That is consistent with Appendix F and suggests the two criteria are not interchangeable: leverage identifies a small set of badly predicted compounds, similarity a larger set of mildly worse ones.

### A3. Correction 2. The hERG mechanism is shrinkage, not a confident negative call

Appendices B and E read the hERG inversion as the models converging on a low probability of blockade for unfamiliar compounds, labelled an interpretation. The predicted probabilities do not support that form of it. By endpoint-frame domain position, `rf_morgan` falls from a median 0.667 inside (IQR 0.564–0.740) to 0.442 outside (0.359–0.523), with 0.3% and 0.0% of predictions below 0.1; `et_maccs` falls from 0.521 (0.415–0.638) to 0.440 (0.321–0.538). Predictions move toward the training base rate and their spread narrows; they do not cluster at zero. `hgb_desc` is the exception and stays bimodal throughout (outside: median 0.626, IQR 0.073–0.987).

The corrected reading is that predictions shrink toward the base rate as novelty increases, and the shrinkage compresses the spread across models. The 458-compound training set is consistent with this, but the shrinkage was not manipulated experimentally. The wording "converge on a low probability of blockade" should be read as superseded wherever it appears in Appendices B and E.

### A4. Similarity threshold sensitivity

The pre-specified *sim*\* is the 5th percentile and **was not changed**. Recomputing the error ratio with similarity-only bins at stricter percentiles: solubility 1.157 (5th), 1.111 (10th), 1.106 (25th), 1.105 (50th); AMES 1.143, 1.058, 1.020, 0.898. The ratio does not improve as the threshold tightens, and for AMES it degrades. The permissiveness of the threshold is not what limits the measure, which removes one rival explanation for the high inside-domain error.

### A5. Residual similarity to training compounds

Leakage was removed by exact InChIKey connectivity block (rule R1), leaving close analogues in place. Median maximum Tanimoto similarity to any training compound is 0.361 for solubility and 0.309 for AMES; 21% and 13% exceed 0.5, and 3.6% and 2.3% exceed 0.7. Restricting the solubility analysis to compounds below 0.40 (n = 5,027) leaves the ratio at 1.136 (1.034–1.203), with inside-domain error rising to 1.010 log units.

The external sets are therefore not predominantly analogues of training data, and the reported effect does not rest on the analogues that remain. The limitation stated in the manuscript has been weakened accordingly — one of the few places in this study where a stated weakness turned out to be smaller than claimed.

### Status

Nothing here is pre-registered and nothing here is a decision. A1 corrects a claim the study never tested, A3 corrects a mechanism the study described too confidently, and A2, A4 and A5 close rival explanations that a reader would reasonably raise. All five are reported as exploratory in Section 3.5 of the manuscript, with the pre-specified results unchanged beside them.

## Appendix H — formal signal comparison, and what it takes back from Appendix G (2 December 2026)

**EXPLORATORY. NOT PRE-REGISTERED.** Appendix G compared disagreement with domain position using a rank correlation for one and a bin ratio for the other. Those are not commensurable, so the comparison was unfair even though its direction looked clear. This scores every candidate signal on a single task: ranking the compounds that are actually predicted worst. Molecular weight is included as a null baseline, on the principle that a domain measure failing to beat it is not measuring domain position.

AUROC for identifying the top decile and top quartile of panel median absolute error. Higher predicts worse; 0.5 is uninformative. Paired bootstrap over compounds, 2,000 resamples.

| Signal | Sol. decile | Sol. quartile | AMES decile | AMES quartile |
| --- | --- | --- | --- | --- |
| Disagreement | 0.701 | 0.698 | **0.428** | 0.519 |
| Leverage | **0.707** | 0.648 | 0.555 | 0.541 |
| Dissimilarity | 0.525 | 0.526 | 0.429 | 0.474 |
| Domain verdict | 0.558 | 0.533 | 0.444 | 0.493 |
| Molecular weight (null) | 0.680 | 0.655 | 0.409 | 0.479 |

### What Appendix G got right

For solubility, disagreement beats the three-way domain verdict by 0.142 AUROC (0.118–0.165) and nearest-neighbour dissimilarity by 0.174 (0.149–0.200) at the top decile, both intervals clear of zero and confirmed at the quartile. Precision at the flag rate follows: acting on disagreement returns 24.7% genuinely high-error compounds against 17.9% for the verdict and 12.9% for dissimilarity, on a 10% base rate. The claim that the domain verdict is the weaker signal survives a fair test.

### What Appendix G overstated

**Disagreement does not beat leverage.** At the top decile the paired difference is −0.006 (−0.030 to 0.018), indistinguishable; leverage is nominally higher at 0.707 and has the better precision, 28.6%. Disagreement exceeds leverage only at the quartile, by 0.050 (0.032–0.066). Appendix G's framing — disagreement against "domain position" as one thing — concealed that the two domain measures behave very differently, which Appendix F had already indicated.

**Nothing beats molecular weight at the extreme.** Molecular weight alone reaches 0.680 at the solubility top decile, not distinguishable from disagreement (0.020, −0.004 to 0.044) and with comparable precision, 23.9%. At the quartile disagreement does exceed it, by 0.043 (0.026–0.060). So for the worst-predicted tenth of solubility compounds, a single descriptor requiring no model, no training set and no domain calculation performs about as well as any of the machinery examined here. This is consistent with H1 and Appendix F, where leverage was shown to track weight, and it sets a floor that a proposed reliability measure for this endpoint should be required to clear.

**For AMES no signal is informative, and disagreement is worse than chance.** AUROC 0.428 at the top decile, precision 0.084 against a base rate of 0.100: selecting compounds by disagreement would preferentially return better-predicted ones. Leverage is the only signal above 0.5 (0.555). This coexists with the weak positive rank correlation of +0.163 in Appendix G because the association is not monotone in the tail. On 167 high-error compounds this does not establish an inverse relationship, only a failure to establish a positive one.

### Revised position

The defensible statement is narrower than Appendix G's and is now what the manuscript says:

For aqueous solubility, inter-model disagreement and descriptor leverage both identify the worst-predicted compounds substantially better than the three-way domain verdict or nearest-neighbour similarity, but neither exceeds molecular weight alone at the extreme of the error distribution. For Ames mutagenicity none of the signals is informative. Both results are exploratory, rest on two endpoints, and use a panel whose members share training data.

### Note on the sequence

This is the third exploratory analysis in succession to narrow a claim: Appendix F restricted the leverage-versus-similarity contrast to a per-stratum statement, Appendix G corrected a claim the study had never tested, and Appendix H has taken back part of Appendix G. Each step was prompted by asking what a sceptical reader would check next, and each produced a smaller but better-supported claim. The pre-specified results in sections 1–14 and Appendices A–E are unchanged throughout; only the exploratory layer has moved.

## Amendment log

| Date | Change | Before results seen? |
| --- | --- | --- |
| 30 Nov 2026 | **Standardisation fix.** RDKit's `LargestFragmentChooser` returns the ammonia from a platinum complex; replaced with explicit fragment rules (section 4). | Yes - found in testing before any data was processed |
| 30 Nov 2026 | **Bug fix.** Reference-set similarity was computed including each compound's similarity to itself, inflating its 5-NN score and understating the baseline. Corrected to leave-one-out in `domain_pipeline.py`, matching what check C3 already did. Baseline moved from 4.1% to 8.9%, and enrichment from 6.3x/8.1x to 2.9x/3.7x. All reported numbers come from the corrected run. | No - found by the inconsistency between C3 and the first analysis run |
| 30 Nov 2026 | **Analysis addition.** The size-matched test originally covered leverage only; similarity was added, since it is the measure carrying the effect. Both are pre-specified in section 2, so this closes a gap in the implementation rather than changing the protocol. | No |
| 30 Nov 2026 | **Sensitivity analysis pre-specified.** H2 to be reported with all four predictors and again excluding `et_maccs`, the weakest model (R^2 0.295 on solubility), since a weak model inflates disagreement for reasons unrelated to domain position. | Yes - fixed before the H2 analysis was run |
| 30 Nov 2026 | **Decision rule gap DISCLOSED, NOT CORRECTED.** Section 9's H2 rule requires rho, significance and monotonicity, but not the partial correlation controlling molecular weight. In the sensitivity run leverage therefore passes as "supported" (rho +0.237, monotone +0.891) while its partial rho is +0.066, i.e. the association is almost entirely weight. The rule is left exactly as written; both the pre-specified verdict and the partial correlation are reported side by side, and the gap is stated in the limitations. Rewriting a decision rule after seeing the result it governs would make an unregistered analysis look registered. | No - noticed only after the H2 run |
| 30 Nov 2026 | **Design change for the full run.** Domain metrics to be computed against each endpoint's own TDC training set, alongside the existing DrugBank-referenced metrics. The pilot showed the DrugBank reference does not describe the hERG models' training space (458 compounds), so H2 was untestable there. The DrugBank-referenced analysis remains as pre-specified and will be reported; the endpoint-specific version is an addition. | No - prompted by the pilot, but fixed before the full run |
| 2 Dec 2026 | **H3 preparation rules pre-specified. **Section 3 named the external measured set but left its handling open. Six rules now fixed in prepare\_external.py before any external data was built: R1 compound identity for de-duplication and leakage is the InChIKey first block, so stereoisomers and salts count as seen; R2 replicates combined by median (regression) or majority (classification); R3 a regression compound whose replicates span more than 1.0 unit is rejected, not averaged, and a tied classification vote is rejected; R4 an endpoint under 100 surviving compounds is dropped and reported as dropped, not analysed at reduced power; R5 leakage removal against the TDC scaffold split seed 1, train and valid and test, test included because ADMET-AI's published weights may have seen it; R6 every endpoint must carry an explicit unit transform, with no default. | Yes - fixed before any external compound was processed |
| 2 Dec 2026 | **Bug fix, and the unit calibration it produced. **The first version of check\_external\_units.py judged scale agreement from correlation and slope alone, which passes a set that is out by orders of magnitude. PharmaBench solubility is log10 nmol/L and TDC's is log10 mol/L: on the 2,573 shared compounds the correlation is +0.959 and the slope +0.942, but the median offset is -9.000. Corrected to measure intercept and residual offset and to require an explicit transform. The solubility transform is therefore value minus 9.0; AMES polarity confirmed unchanged at 0.9948 label agreement on 6,382 shared compounds. Calibration used only compounds that the leakage filter then deletes, so none of them enter the H3 test set. | Yes - found and fixed before stage B was run, and no H3 result had been computed |
| 2 Dec 2026 | **H3 analysis rules pre-specified. **Fixed in run\_h3.py before the first run: R7 absolute error for a classification endpoint is the distance from the predicted probability to the label, so the metric is identical for AMES and for solubility; R8 an external compound that is itself in the DrugBank reference set is given a leave-one-out 5-NN similarity rather than being dropped, because dropping it would thin the inside bin and bias the ratio - the leave-one-out routine is proven to reproduce ReferenceSpace.knn\_sim to 1e-9 on compounds absent from the reference set (new check C6) and the script aborts if it does not; R9 primary error per compound is the median of the panel's absolute errors, with per-model ratios reported but not selected from; R10 intervals by 10,000 stratified bootstrap resamples, percentile method, primary bins being the section 5 three-way verdict in the DrugBank frame, with the endpoint frame and similarity and leverage tertiles secondary. A further check C7 confirms the rebuilt reference space reproduces stage 1's calibrated thresholds. | Yes - fixed before any H3 prediction was made |
| 2 Dec 2026 | **Decision rule gap DISCLOSED, NOT CORRECTED. **Section 9's H3 rule asks for the error ratio to clear 1.5 in at least half the endpoints tested. It was written expecting a panel. PharmaBench supplies external measured data for only two of the eight endpoints - water solubility and AMES - so one endpoint clearing the bar satisfies the rule, and that endpoint would be solubility, the one H2 already favoured. The rule is applied exactly as written. The per-endpoint ratios and their intervals are printed beside the verdict and will be reported in the paper, so a reader can see when a supported verdict rests on a single endpoint. Rewriting the threshold now, with the external sets built and the direction of the H2 result known, would make an unregistered rule look registered. | Yes - noticed and logged before the H3 run, while neither endpoint's result was known |
