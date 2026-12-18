# Measurement and preprocessing audit

[Notebook 10](../notebooks/10_measurement_audit.ipynb) asks whether the weak agreement in [09](independent-assessment.md) depends on the lane labels, gene panel, aggregation method or individual observations. These public neuronal cohorts have already been examined. Treat all results as exploratory.

## What a batch means

The original GEO series records and six sample titles agree with the numbered inputs in the [scPerturb processing notebook](https://github.com/sanderlab/scPerturb/blob/b69f72a070a92bcbaf41e7f9897b11598109ab48/dataset_processing/notebooks/data_processing_JS.ipynb). The processing code sets the batch to the input index within a named experiment before stacking matrices. These are 10x capture lanes. Their numbers do not identify individual donors, independent differentiations or independent sites.

| Dataset and source | scPerturb batch | GEO expression sample | Recorded condition |
| --- | --- | --- | --- |
| [GSE152988](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE152988) | 1 | [GSM4632022](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4632022) | Day 10 CRISPRi |
| GSE152988 | 2 | [GSM4632023](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4632023) | Day 10 CRISPRi |
| GSE152988 | 3 | [GSM4632025](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4632025) | Day 10 CRISPRi |
| GSE152988 | 4 | [GSM4632026](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4632026) | Day 10 CRISPRi |
| [GSE124703](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE124703) | 1 | [GSM3543622](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM3543622) | Day 7 neuron |
| GSE124703 | 2 | [GSM3543623](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM3543623) | Day 7 neuron |

The day-10 assignment comes from the GSE152988 overall design. Its separate activation and bulk RNA samples are outside the four-lane dataset. In GSE124703 the day-7 expression samples are distinct from undifferentiated cells, enrichment files and later bulk time points. Different days occur **between studies**. The metadata give no indication that the lanes within either analysis mix differentiation days. Protocol, target set and depth also differ between studies, so these data cannot isolate the effect of neuronal age.

## Original-count check

The 2021 processing code filters the count matrix and merges metadata by barcode. Notebook 10 checks whether the resulting expression rows agree with the original GEO files for a sample of training cells. It checks no held-out outcomes. The four GEO H5 files total about 301 MB. They are cached under `supervised/cache/geo10` and hashed on first download. The 2019 lane mapping is based on metadata only.

Within each 2021 lane, match unique 16-base barcodes and align gene symbols unique in the original file to the 05 common panel. Exclude ambiguous barcodes. Sample up to 64 shared barcodes without replacement using seeds 3101–3104. Compare the complete raw count vector on the aligned genes for each sampled barcode. A full pass requires at least 95% coverage of both eligible training barcodes and common genes, all sampled cells checked and exact count agreement. The coverage thresholds and sample size are audit choices.

- **Sample matched** supports row-to-barcode alignment for that sample. It does not independently establish perturbation labels or rule out rare errors.
- **Count mismatch** warrants review of feature identifiers, barcode processing, matrix transformations and input order before drawing conclusions. No automatic relabeling occurs.
- **Partial, insufficient, skipped or unverified** leaves the source check unresolved. Statistics can still be inspected provisionally. Check the notebook log for unavailable files.

## Fixed comparison

The notebook checks the 05 plan, reference revision, HGNC snapshot, file checksums, common gene list and per-group counts. It keeps the 200-gene study-level QC threshold. Only the primary training set uses the original minimum of 10 cells. The same 28 validation and 17 external targets from 09 enter evaluation. The 36 primary holdout treatments remain excluded.

The 09 mask excludes the 45 evaluation target symbols from 16,654 common genes. Two rankings use only the 112 training targets. They are frozen in `panels.csv` with a SHA-256 digest before any evaluation counts are read.

| Panel | Genes | Definition |
| --- | ---: | --- |
| all | 16,609 | Fixed 09 scoring panel |
| detected | 2,000 | Highest fraction of training cells with nonzero counts |
| covariance | 2,000 | Highest average cross-lane covariance of training pseudobulks |

For covariance, subtract each lane's mean across training targets for each gene. Average the product of corresponding residuals over targets and the six lane pairs. This favors genes with large, consistent variation and can retain technical variation as well. Both rankings break ties by sorted gene symbol. The smaller panel size is fixed for this comparison. No panel is chosen by validation performance.

All profiles use the complete common panel for normalization to 10,000 before log1p. The pooled method first sums raw counts per target and lane. The alternative normalizes each cell individually and then averages the transformed values. This changes both depth weighting and the order of the nonlinear transform. The full pooled analysis must reproduce the 09 cell totals and rounded correlation gaps within 0.000001.

## Reading the estimates

Center each gene over targets within a lane. For each lane pair, compare mean Pearson correlation for target matches with mean correlation for all mismatches. Average the difference equally over pairs. A positive gap favors correct matches. Reuse one random mapping per lane across pairs in each of 10,000 permutations. Holm adjustment covers the 12 study, panel and averaging combinations in this audit only. Unequal measurement precision can limit the exchangeability assumption. Neither the adjusted nor unadjusted p-values make these reused cohorts a new confirmation.

The jackknife deletes one target from every lane at once and recomputes centering. The reported standard error is the population standard deviation of these estimates times the square root of the number of targets minus one, i.e. `std(ddof=0) * sqrt(n - 1)`. The min and max are sensitivity bounds over these deletions. All are conditional on the observed lanes and frozen panels. Separately, omit each day-10 lane in turn and average the three surviving pair gaps. No lane can be omitted from day 7 while retaining a pair.

Start with the source status and replay. Check whether the gap persists across summaries and omitted lanes. A result confined to one lane or a single preprocessing choice is weak evidence for further modeling. These checks do not score CellGemma or demonstrate generalization to other donors.

The output folder `brain_reference/supervised/measurement_audit/<run>/` contains `review.txt`, the sensitivity plot, CSV tables and a manifest. The aggregate review excludes cell barcodes and gene lists.
