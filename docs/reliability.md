# Measurement reliability in the public neuronal benchmark

[Notebook 06B](../notebooks/06b_measurement_reliability.ipynb) checks the measurement assumptions behind [notebook 06](supervised-baselines.md). The questions arose after reviewing validation results. Treat the tests as exploratory.

## Data boundary

Use the same Drive with the original GSE152988 audit. The locked plan, development labels, aligned panel and pseudobulk normalization are unchanged. The notebook uses the original 112 training targets to reconstruct the mean and text ridge baselines. It measures reliability only for the 28 validation targets across four batches. All scored vectors exclude the measured genes corresponding to training and validation targets. No external or holdout treatment rows enter the analysis. The earlier 06 report, if available, must pass its checksum and agree with the six masked RMSE values within 0.000001.

## Equal-size control comparison

The 06 shared-control analysis used more cells per control estimate than its disjoint analysis. Here each seed from 42 through 73 partitions each batch into two equal groups A and B, omitting one cell when the count is odd. We always evaluate against B. In the disjoint arm the training changes use A. In the reused arm they use B. The same treated cells, scoring panel and vocabulary apply in both arms.

Both fitted baselines have an intercept. Subtracting the same control from every training outcome in a batch shifts every fitted value by exactly that control. The code uses this identity to avoid fitting 64 times. Under reuse the control cancels from the fitted prediction error. It remains in the no-change error. Across seeds, repeated values of the reused mean and ridge RMSE are expected. Each paired contrast keeps the no-change error fixed. Positive median_change means that reusing controls improves the apparent gain of the mean over no change. The seed percentiles are descriptive sensitivity ranges. The same cells contribute repeatedly.

## Cross-batch matching

For the primary diagnostic, subtract the mean over the 28 validation targets separately for each gene in each batch. The common control cancels algebraically. Each profile then describes how the target differs from its validation peers. This transformation uses observations from the validation cohort and is restricted to the diagnostic. We also compare the original split and shared control changes.

For each of the six batch pairs, compute all 28 by 28 Pearson correlations between targets. The reported gap subtracts the average off-diagonal correlation from the diagonal average. The best-match fraction scores both matching directions and divides credit equally among ties. Under random matching its expectation is 1/28. The six pairs share batches.

For each of 10,000 permutations, independently relabel each batch once and carry that mapping into every pair involving that batch. The statistic is mean same-target correlation across pairs. The reference distribution compares correct matching with random matching. The Monte Carlo tail fraction includes one added success and one added draw. A large positive gap with a small tail fraction supports label-specific repeatability under exchangeable labels. Unequal cell counts, technical effects and unknown donor provenance limit this interpretation. Check individual batch pairs and retrieval accuracy before relying on the pooled result.

## Within-batch comparison

For each target and batch, randomly divide cells into two equal halves eight times, omitting one randomly chosen cell when needed. Normalize the two pseudobulks separately and center across targets within each half. Average the eight similarity matrices per batch before applying the label test between halves. The repetitions do not create eight independent replicates. Small groups produce noisy half estimates. Shared technical effects can increase agreement within a batch.

## Repeated-measurement reference

For each batch, average the centered profile for the same target across the other three batches. Compare its RMSE against a zero centered deviation, and compute the same matching diagnostics. A negative gain can result from noisy estimates even when matching is above chance. The reference requires other measurements of the same target and cannot bound the performance of a model predicting unseen perturbations.

## Files

A complete run writes review.txt, eight aggregate CSV files and a manifest with input identifiers, random seeds, software versions and output checksums. The review omits cell IDs, target lists and expression vectors. Each run uses a separate folder. Neither the old reports nor the locked split are updated.
