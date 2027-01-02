# 12 · How much does neuronal lane agreement depend on QC?

[Notebook 12](../notebooks/12_qc_sensitivity.ipynb) reuses the day-10 validation cohort in [scPerturb](https://zenodo.org/records/13350497). The [study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8254803/) reports a mitochondrial cutoff whose units matter. See [Notebook 11's provenance notes](annotation-provenance.md). None of these filters establishes the authors' exact processing history.

## Reproduction

Use a CPU kernel with the project requirements. The defaults look under `brain_reference/supervised` for the cached study and the exact `measurement_audit/<run>/panels.csv` from Notebook 10. With a local kernel, run from the repository root with DRIVE disabled. For a script, call `brain_profiles.qc_sensitivity.run(study_file, fresh_output_dir, panel_file, plan_file)`. The fourth argument is optional. The study and panel hashes are pinned. The standard reader uses AnnData. The local audit used the HDF5 library directly to read the same count matrix and metadata, then passed the validation subset through the same analysis.

The 05 plan is checked if present. For the original local run, only the saved split rules and aggregate reports were available. All 32,300 cells passed the initial QC. Of the 147 development labels, 140 were eligible. After excluding pilot labels, the 28th validation target must fall within the first 35 labels in the fixed 05 hash ordering. The code enumerates possible omissions and requires exactly one solution matching the four validation lane totals, minima and medians reported in 09. No expression outcomes enter that reconstruction. The resulting target-set checksum is pinned. With the original panels, all six baseline gaps must also reproduce within 0.000001. No holdout expression profiles are scored.

## Comparison

QC uses all 33,538 released features. Count nonzero genes and the fraction of counts from symbols beginning with MT-. The literal condition requires more than 2,000 genes and less than 0.15% mitochondrial counts. It leaves no cells. The alternative uses the same gene cutoff and less than 15% mitochondrial counts. The components table also shows each filter alone as a descriptive follow-up.

Keep the three panels from Notebook 10 fixed. Normalize on the 16,654 common genes before selecting scored genes. Each profile either pools counts before normalization or averages individually normalized log profiles. The gap is the average difference in Pearson correlation between matched and mismatched labels across six pairs of capture lanes, after centering within each lane.

Each of the 12 agreement tests uses 10,000 label permutations with 09's seed. Holm adjustment covers these tests together. The correction family differs from 10. These tests assess agreement within each condition. To describe the impact of sample size, 50 separate draws remove the same number of cells as QC in each lane and target, uniformly without replacement. Both methods and all panels use identical draws. Their empirical percentiles describe sampling variation conditional on these cells.

## Local results

All 112 groups remained represented after filtering, with at least 13 cells per group. The alternative retained 4,250 of 4,667 cells.

| Aggregation | Scored genes | Original gap | Filtered gap | Random removal median | Random draws at or below filtered gap |
| --- | --- | ---: | ---: | ---: | ---: |
| Pooled | All 16,609 | 0.002828 | 0.002865 | 0.002737 | 30/50 |
| Pooled | Detection | 0.004896 | 0.005030 | 0.004192 | 29/50 |
| Pooled | Covariance | 0.007242 | 0.007033 | 0.006703 | 28/50 |
| Cell mean | All 16,609 | 0.006674 | 0.002465 | 0.006132 | 1/50 |
| Cell mean | Detection | 0.004877 | 0.005101 | 0.004691 | 32/50 |
| Cell mean | Covariance | 0.007590 | 0.004209 | 0.007032 | 3/50 |

Pooled agreement was stable but weak. Cell-mean sensitivity differed across panels. No test passed the Holm threshold of 0.05. The four lanes do not establish independent donors. The analysis cannot separate technical artifacts from biological cell states or establish predictive performance.

The optional full-release analysis normalizes over all features and masks every observed target symbol before scoring. Its output is separate from the panel replay. The local full-release run also showed a drop in the cell-mean gap (0.007876 to 0.002126) and little change in the pooled gap (0.002298 to 0.002282).
