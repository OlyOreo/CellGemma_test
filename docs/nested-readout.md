# 21–22 · CPU evaluation of frozen readouts

[Geometry](../notebooks/21_readout_geometry.ipynb) · [Nested validation](../notebooks/22_nested_readout.ipynb) · [Input provenance](layer-audit.md)

## Replay

Run either notebook from a fresh CPU session. They work independently. Launch locally from the repository root with the numerical dependencies from Notebook 20, or use Colab with the same Drive. Single-threaded BLAS is recommended for the many small solves. Neither step requires CUDA or a model checkpoint.

* Put the original `day7_aggregate_inputs.npz` in `brain_reference/supervised/` or Downloads. The notebooks also check the working directory, phase20 and the sibling outputs directory. Colab offers upload if missing.
* Put the four original Notebook 20 files in `brain_reference/supervised/phase20/` or Downloads. Exact names and SHA-256 values are in [readout_geometry.py](../brain_profiles/readout_geometry.py). The first three files suffice with SECOND_STUDY off. Checkpoint revision, label order and original encodings are checked before scoring. These scripts deliberately replay one archived run. Independently regenerated files can have different binary hashes.
* Reuse the Notebook 18 cache for the reference JSON. The second comparison requires the locked Notebook 05 plan, verified KG sentences and the validation count cache or Notebook 12 H5AD with anndata. See [Notebook 20](layer-audit.md). FETCH enables missing reference and text downloads. It defaults to true in Colab.
* Inspect the CSV files and run.json in the timestamped `cpu21` and `cpu22` folders under the supervised directory. Keep all data and results outside version control.

## Evaluation units

Reuse the [public developmental culture analysis](frozen-decoder.md). The primary comparison has 22 conditions crossed with four day-7 donors, each averaged over two batches. Each test pair excludes its donor and its condition across all training donors. The sensitivity check additionally drops the test batch ID in the other donors. It scores 176 pairs from the same four people. Genes, batches, repeat orders and overlapping folds are not independent biological replicates.

The separate GSE152988 comparison uses 28 disjoint, previously inspected validation conditions and four capture lanes. It uses treated means and scores within-lane contrasts only. Lanes may share donors. The original 36 reserved outcomes are excluded. Both cohorts informed earlier exploration. Results are descriptive and do not establish generalization to disease or clinical use.

## Notebook 21

For each replicate, subtract the profile averaged across its conditions. Divide the mean cross-replicate covariance of matching profiles by the mean within-replicate variance. The resulting untruncated fraction describes repeatability on this scale. It is sensitive to condition mix and technical effects. Shuffle condition identities independently per replicate 10,000 times for a one-sided comparison. Pairwise rows use one-based positions in the sorted replicate order.

Report off-diagonal mean cosine, average centered squared norm and effective rank (squared trace divided by sum of squared eigenvalues). Agreement uses the off-diagonal U-centered similarity from Notebook 20 relative to the final description layer. These whole-panel measurements are descriptive. Every predictive transformation uses a centroid fitted on training conditions only.

Apply fixed ridge with the Notebook 17 training-only scales. The fixed screen covers original, centered with mean training squared norm set to one, and centered unit-length representations at all 42 layers. Nine additional comparisons cover pooling, order and graph controls. Collapse order replicates before regression. Compare the measured MSE improvement over the shrunken mean with 10,000 joint reassignments of both axes of the descriptor kernel across donors. Apply Holm correction over all 135 primary comparisons. Fixed-test p-values quantify assignment specificity. The RMSE reference in the tables is zero change.

## Notebook 22

For each outer split the inner loop excludes a further replicate and a further condition. On day 7 each inner model sees two donors and 20 conditions. The fitted readout predicts a deviation from the average of the other conditions. The measured contrast uses the same test replicate for both sides of the subtraction. Test outcomes enter scoring only. Each ridge prediction subtracts the mean of its training weights, ensuring invariance to a common offset in the training profiles.

Use 16 frozen candidates. The four layer groups are 1–14, 15–28, 29–41 and 42. Trace-normalize each centered layer before averaging within its group. Apply penalties 0.1, 1 and 10 to each group. Add four penalty-one candidates using the raw final layer, centered unit-length final layer, averaged second-group order permutations and final label-only representation. The fit excludes contextual input kernels to keep held-out control profiles out of the inner loop. Fit an independent graph-only comparator at the same three penalties.

Stack predictions with nonnegative weights summing to at most one. Unused weight predicts zero. Minimize inner mean squared error plus 0.05 times the trace of the prediction Gram times the squared coefficient norm. The Gram and inner products use the same averaging over replicates, conditions and genes. Use 80 accelerated projected-gradient iterations. Only numerical readout coefficients are learned. The model, its decoder and all cached features remain frozen.

* **Contrast** is the primary specificity metric. Its zero predictor means no condition-specific deviation. Compare the full donor stack with 9,999 whole-label reassignments, refitting all inner coefficients in each draw. The reported p-value includes a plus-one correction. This is one exploratory test, without correction for past project decisions.
* **Absolute** scores control-relative profiles on day 7. The stack adds its deviation to the training-only shrunken mean. The variant ending in `_alone` omits that offset. Fixed predictions use the same scaling as Notebook 21.
* **Transfer** applies the mean day-7 mixture coefficients unchanged in the other study. Each lane's underlying ridge predictions still use that study's other lanes and conditions. This checks transfer of mixture weights only. The ordinary lane stack refits them inside the second study.
* **Repeat check** allows the same condition from the other replicates, using a scalar learned on training replicates to shrink the mean contrast. This easier diagnostic measures reproducibility. Never include it in unseen-condition model selection.

Positive `pct_zero` means a reduction in pooled RMSE, expressed as a percentage of baseline RMSE. The aggregation gives equal weight to each test pair. Read the per-replicate table alongside the pooled score. The tests compare the small-matrix optimization with direct fitting in gene space and verify withholding, permutation order, normalization and fixed-reference equivalence.
