# 28 · Fitting objectives and donor coverage

[Notebook 28](../notebooks/28_objective_audit.ipynb) · [Objective code](../brain_profiles/objective_audit.py) · [Coverage code](../brain_profiles/lineage_coverage.py) · [Tests](../tests/test_objective_audit.py)

**Decision.** Keep the outer evaluation closed. None of the eight readouts improved on either the fixed predictor or zero deviation across the reviewed development pairs. Five additional donors support a separate three-target replication check. Establish that those effects reproduce across cohorts before spending more GPU units on adapter variants.

## Results on the original four donors

All entries below are percentage reductions in pooled RMSE relative to the named comparator. Positive would mean improvement. The fixed predictor had RMSE 0.040629 and zero deviation had RMSE 0.040628. On this scale, zero predicts the validation donor's mean over training conditions. It does not predict zero gene expression.

| Fitting loss | Five weights vs fixed | Five weights vs zero | Five weights vs shifted | One weight vs fixed |
| --- | ---: | ---: | ---: | ---: |
| Pooled MSE | −0.07030% | −0.07343% | −0.05358% | −0.00352% |
| Equal relative weight per donor | −0.06833% | −0.07146% | −0.05191% | −0.00310% |
| Cell support | −0.07093% | −0.07406% | −0.05573% | −0.00213% |
| Worst relative donor loss | −0.06627% | −0.06940% | −0.04798% | −0.00295% |

Reducing the number of coefficients brought the errors closer to the fixed predictor. Even the closest result had 0.00526% higher RMSE than zero deviation. All eight trailed their respective shifted fits. These are small descriptive differences on previously inspected data. They supply no evidence that a larger QLoRA search would help. They do not rule out benefit from other objectives or more data.

The five-weight results remained negative after dropping fold 0 from scoring (−0.01305% to −0.00915% vs fixed). Removing donor 3's validation scores also left all eight results negative. Dropping scores does not remove that donor from fitting in other rotations.

## Development design

- Use the 12 splits from [Notebook 26](donor-rotation.md) with the same 22 conditions. In a given rotation two donors fit the readout, a third supplies validation outcomes, and the outer donor and outer condition group remain excluded. Each condition is scored in three validation donors. The 66 pairs per method are correlated. The 528 rows include repeated assessments of the same pairs.
- Average captures within donors. For inner fitting, predict each training condition from the other training conditions measured in the opposite fitting donor. Subtract the mean of those other conditions from the inner outcome. Fit centering and kernel normalization within each split. The fitted coefficients never use validation outcomes or validation cell counts.
- Use the frozen mean-pooled description kernels for layers 1–14, 15–28, 29–41 and 42, centered and trace-normalized, plus the centered unit-normalized final layer. The kernel ridge penalty is 1. Coefficients are nonnegative and sum to at most one. The remaining mass predicts zero deviation. A penalty of 0.05 times the unweighted training prediction Gram trace multiplies the squared coefficient norm.
- Pooled MSE averages the paired errors equally. Equal-donor loss scales each donor's MSE by the overall zero-model MSE divided by that donor's zero-model MSE. The worst-donor fit minimizes the maximum of the two scaled losses. Cell support weights the training pairs by normalized inverse variance under the equal-cell-variance model in [Notebook 27](generalization-audit.md). The counts are an approximation to precision.
- The shifted comparison circularly moves training outcomes and support together by one condition when learning coefficients. At validation time the same correctly aligned fitting profiles construct all predictors. This one shift diagnoses fitting behavior and provides no permutation p-value. The one-coefficient variant was added after inspecting the five-weight results. It uses the unit-normalized final kernel and recomputes the trace for that one coefficient.
- The fixed comparator uses the original unit-normalized final-layer ridge and training-only calibration. Its squared errors and the zero errors are independently checked against the Notebook 25 Gram calculation on each rotation. This is an offline comparison using the saved kernel cache. No backbone or adapter training occurred.

## Separate day-7 lineage screen

[Ding et al., Nature (2026)](https://doi.org/10.1038/s41586-025-09997-7) report a day-7 lineage experiment in nine human donors. The [UCSC collection](https://cells.ucsc.edu/?ds=cortical-lineage-perturb-44tf) provides the [lineage table](https://cells.ucsc.edu/cortical-lineage-perturb-44tf/lineage-resolved/meta.tsv) and [original screen table](https://cells.ucsc.edu/cortical-lineage-perturb-44tf/tf-perturb-seq/meta.tsv). See also [Speir et al.](https://academic.oup.com/bioinformatics/article/37/23/4578/6318386) for the browser.

All nine lineage codes differ from the four original ones. This is within-study donor replication and uses the study's identifiers. It cannot establish independent laboratory replication or verify identity genetically.

The release contains 129,003 cells, including 18,814 with the exact IN annotation. Of the five lineage targets, ARX, NR2E1 and SOX2 occur in the original 22-condition panel. The other two are NEUROD2 and ZNF219. Requiring one of the three exact labels or a non-targeting control leaves 9,089 IN cells, including 1,998 controls. Multi-target labels are excluded. The selected cells have 5,225 distinct clone identifiers, 307 of which occur across captures in the selection.

| Counting unit per target and control | Donors with ≥1 passing capture at 10 | Donors with ≥2 at 10 | Donors with ≥2 at 25 |
| --- | ---: | ---: | ---: |
| Cells with exact target label | 8 | 6 | 5 |
| Cells with one guide | 8 | 6 | 5 |
| Distinct clones per capture | 8 | 5 | 5 |
| Consistent clones confined to one capture | 8 | 5 | 3 |

The original cell-count threshold is ten per target and ten controls in each of two distinct captures. The stricter sensitivity analysis counts unique clones after excluding any clone observed across captures or with multiple distinct target labels anywhere in the full release. The clone threshold is an exploratory choice. Statistical power remains unknown. The remaining captures may still share sample preparation or culture history.

## Decision for the next analysis

Use L01, L02, L04, L05 and L06 as the primary replication group with two qualifying captures each. Keep the six-donor cell-count analysis secondary. These codes are assigned in sorted lineage donor order. They do not correspond to the numbered original donors. The original pipeline requires at least four common conditions, so the new cohort cannot enter that pipeline unchanged.

1. Preserve the original development splits. Reserve lineage expression for replication. Verify barcodes, raw counts, feature identifiers and normalization against the original before comparing outcomes.
2. Restrict both screens to the three shared conditions. Use the existing cell-level aggregates for the original screen. For the lineage cohort, aggregate within clone, then within capture, and average the two captures equally within each donor. Repeat with cell-level averages for a like-for-like comparison. Center each capture over those three conditions so that its reference is observed in both screens. Keep controls for coverage and quality checks.
3. First assess whether the same measured condition agrees across cohorts more than the two mismatches. Compare the original donor mean to each new donor and report the paired contrasts separately, with leave-one-donor-out summaries. Preserve donor identities when permuting condition names. Only six global label assignments exist for three conditions, so this is a descriptive check.
4. If matched effects do not reproduce across donors, pause model expansion. If they do, evaluate a fixed predictor on the same three-condition contrasts under a separate plan. No model selection on the replication donors. A larger independent panel is still needed to evaluate generalization to unseen conditions.

The lineage audit uses metadata only. The uninfected developmental cultures cannot establish performance in an infected brain or identify a treatment.

## Local replay and outputs

From a checkout of this branch, use the Notebook 27 numerical environment and place the following in one directory. The notebook defaults to Downloads.

- `day7_aggregate_inputs.npz` and `layers_396683a8936926cc2e09_15.zip`
- Original TF screen `meta.tsv`
- Separate lineage metadata under any other name ending in `.tsv`. Browser duplicates are recognized by size and SHA-256. Only one is read.

Run the notebook on CPU. The first three sections work without the lineage file. The last section audits the second table. All input digests are checked. Run the numerical and coverage tests with `python -m unittest discover -s tests -p "test_objective_audit.py"`.

Each fresh run creates a timestamped folder under `brain_reference/supervised/objective28`. The summary, rotations, conditions and omissions CSVs contain gains for the five-weight fits. The scale-prefixed versions contain the exploratory fits. In pairs.csv the four error columns are mean squared errors before pooling. Coefficients.csv includes every matched and shifted fit. Lineage counts are listed by pseudonymous donor and capture. The two JSON files give source digests and analysis settings.
