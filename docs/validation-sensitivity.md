# 25 · Donor, condition and measurement sensitivity

[CPU notebook](../notebooks/25_validation_sensitivity.ipynb) · [Source](../brain_profiles/validation_sensitivity.py) · [Notebook 24 design](qlora-diagnostics.md)

## Scope

Three analyses use the same previously reviewed uninfected day-7 developmental cultures. The first audits the trained models at the resolution available in the report. The second uses the frozen description kernel to separate condition and donor sensitivity as far as the design allows. The third measures agreement of the observed expression profiles without predictions. All comparisons are retrospective. They provide no evidence about treatments.

## Replay on CPU

From a local checkout, open Notebook 25 with the CPU dependencies from Notebook 21. Point `folder` to the directory containing the original `CellGemma_24_report.zip`, `day7_aggregate_inputs.npz` and `layers_396683a8936926cc2e09_15.zip`. The default is Downloads. The original UCSC `meta.tsv` is optional for cell counts. The notebook also checks the local UCSC cache for that file. No internet access, GPU, model weights or new fitting of adapters is required. Results and hashes go into a new timestamped subdirectory of `brain_reference/supervised/validation25/`.

The report must have the same experiment, revision, input hash and split plan as Notebook 24. Its 80 summary rows are recalculated from all 32 curves. Archive reads use named entries and NumPy loads with pickle disabled. The snapshot and layer archive require the exact original digests. Counts are rechecked against all eight donor-by-batch totals, control counts and condition size ranges.

## 1. What the adapters actually did

Use step 64 as scheduled. Compute 100 times one minus the square root of the ratio of summed squared errors. A positive value means less error than the indicated reference. For each precision and seed, remove one validation fold at a time and pool the remaining errors. In `adapter_omissions.csv`, −1 denotes no omission. Average the resulting percentages across seeds for presentation. The report contains validation totals for five or six conditions per fold, with no individual fitted errors. Removing a fold also changes the condition set and fitting donors. It cannot isolate a donor effect. The two seeds reuse the same biological samples.

## 2. Frozen sensitivity analysis

Use the archived Notebook 20 final-layer mean-pooled BF16 description kernel. Center about the fitting descriptions, normalize each centered vector to unit length, and apply the fixed ridge and two-donor scaling rule from Notebook 24. Compute errors using small inner-product matrices from the measured profiles. A unit test compares these with a regression directly in feature space. `frozen_check.csv` reports discrepancies from the original BF16 step-zero runs. Differences in the cached features and numerical implementation matter at this effect size.

For each of the four original condition groups, rotate the validation role among the three development donors. The other two supply the fitting data. The excluded donor and excluded conditions for that split stay outside scoring. These 12 comparisons assess sensitivity to a donor arrangement. The training pair also changes. No outer test permutation is scored. For the original split plan, omit each of the 22 conditions from every role and recompute the kernel centering, calibration, reference and prediction. The separate validation-only omission table removes one measured condition from the score, preserving the other predictions. Gains in frozen tables use the zero-deviation reference. They cannot be assigned to a trained adapter.

## 3. Reproducibility of the measured signal

For each donor, average two captures with equal weight. Center profiles across the conditions under consideration within that donor. Divide the mean inner product across distinct donor pairs by the mean squared profile norm. This estimates the fraction of observed variation shared between donors on this scale. It can be negative and is neither prediction accuracy nor a ceiling on accuracy. Repeat after excluding each donor, each condition and all 231 pairs of conditions. The same calculation is applied to each validation group, re-centering after every omission. The cross-omission table repeats that calculation after additionally excluding a donor.

Compare the overall fraction with 9,999 independent within-donor permutations of the condition labels, keeping both captures together. Use a one-sided plus-one p-value. This tests agreement of measurements, not model performance. Unequal cell counts may affect exchangeability. The counts of equally sized subsets at least as reproducible as a given group are descriptive comparisons over all 26,334 five-condition or 74,613 six-condition sets. Groups were already inspected. These counts are not confirmatory significance tests.

Individual condition covariance shares use the original 22-condition centroid. They are signed contributions to the shared covariance, distinct from the fractions obtained after re-centering. Single-capture estimates compare two capture blocks at a time. Average eligible block comparisons within donor pair before averaging across pairs. Keep these separate from the pooled two-capture estimates. All measurement-only calculations use the previously examined profiles from Notebook 21. They do not score an outer prediction or load the 36 reserved conditions from the separate study.
