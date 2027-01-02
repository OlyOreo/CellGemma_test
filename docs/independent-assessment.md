# Can measurements identify the same target across batches?

[Notebook 09](../notebooks/09_independent_assessment.ipynb) checks how much of the measured expression pattern follows target identity across batches. It uses public neuronal measurements only. It fits no predictor and makes no claims about efficacy.

## Why check this separately?

[Wang et al., *Predicting Transcriptional Responses to Diverse Perturbations with CellGemma*, pp. 2–4](https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf#page=2) discuss weak replicate agreement and the strength of population averages. [Section M.3.1, pp. 33–34](https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf#page=33) defines a no-change control, split-dependent mean shifts and a split-half reference. [Equation M.13, p. 38](https://storage.googleapis.com/deepmind-media/gemma/cellgemma-report.pdf#page=38) scales performance between the control and that reference.

Two random halves can share a batch effect. Here we ask an additional question. After removing the average profile within a batch, does a target match itself in another batch more closely than it matches other targets? This is a measurement check. The resulting correlations, centered errors and the validation RMSE in 08 cannot be read as the paper's normalized recovery.

## Which data enter?

Use the [scPerturb release](https://zenodo.org/records/13350497) and the exact 05 audit `20261212T184107426630Z`. The notebook verifies the saved plan hash, common feature file, previous benchmark selections, HGNC snapshot, source checksums and per-group cell counts. It loads one study file at a time and selects treated rows by label before count QC.

| Source | Scope | Batch pairs | Use |
| --- | --- | ---: | --- |
| [GSE124703](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE124703) | 17 external_new targets, 10,183 cells | 1 | Primary measurement test |
| [GSE152988](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE152988) | 28 validation targets, 4,667 cells | 6 | Descriptive comparison |

The studies come from the same research group. The [harmonization notebook](https://github.com/sanderlab/scPerturb/blob/b69f72a070a92bcbaf41e7f9897b11598109ab48/dataset_processing/notebooks/data_processing_JS.ipynb) provides batch labels. These alone cannot establish independent donors. The study comparisons use different targets, sequencing depths and experimental settings. There is no paired comparison of identical targets across studies.

The 2019 study was already used for five pilots. Those five and the two targets shared with the primary study are excluded. The 17 external targets are evaluated regardless of their global hash partition and never used for fitting. Once section 3 runs, count this subset as examined for future model decisions. The manifest flags external access conservatively before loading that study. The original 05 files remain unchanged. All 36 primary holdout targets stay excluded.

## Fixed analysis

1. Apply the 05 threshold of 200 detected genes on each study's own aligned panel. Reorder the passing rows to the 16,654 common genes. Sum counts per target and batch, normalize to 10,000 and take log1p. Exclude the direct gene symbols of both evaluation groups from scoring. The common normalization and mask can change the 2021 numbers relative to [06B](reliability.md).
2. For each gene subtract the equally weighted target average in each batch. This cancels any single shared control profile exactly, so controls are unnecessary. It also removes real responses common to all targets.
3. Compute the Pearson correlation matrix across targets between batches. The primary statistic is the mean matched correlation for the external study using all passing cells. Report the gap from the mean mismatched correlation. For fixed grids the gap is a positive affine function of the matched mean. Test with 10,000 random target relabelings, keeping one mapping per batch across all its pairs. The one-sided Monte Carlo p-value includes ties and a plus-one correction. Target labels must be exchangeable under the null. Unequal precision across targets can weaken this assumption.
4. Repeat with 12 cells per target per batch, below the smallest audited group of 13. Separately, split each group into equal disjoint halves within batch, dropping an odd leftover. Average each set of eight correlation matrices before relabeling. Draws reuse cells. These checks, the top-match fraction with ties split evenly, and the 2021 results are descriptive. The chance fractions differ between studies.
5. Compare centered expression RMSE for copying the same target from one other batch, copying every mismatched target in turn and predicting zero deviation. Average per-target errors with equal weight, using both directions for the zero baseline. Positive gains favor the matched reference. Centered zero represents the observed batch average, which would be unavailable for a prospective prediction.

## Reading the output

Start with the external `cross_centered` row in `review.txt`. Compare its gap to `cross_equal_cells` and `within_halves`. Stronger within-batch agreement can coexist with weak cross-batch agreement. A positive gap with negative `gain_zero` means matching helps relative to a wrong target while copying the full deviation still loses to the batch average. A small gap or inconclusive test on one external batch pair leaves substantial uncertainty.

The notebook saves aggregate CSV tables, a manifest and `review.txt` under `brain_reference/supervised/independent/<run>/`. Repeated runs of these inputs reuse observations and do not constitute additional replication.
