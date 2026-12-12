# Supervised validation on public neuronal data

[Notebook 06](../notebooks/06_supervised_baselines.ipynb) asks whether words in the published target descriptions add predictive information over an average response. Its scope is development on the healthy iPSC-derived neuron data for [GSE152988](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE152988) in the [scPerturb release](https://zenodo.org/records/13350497). This comparison cannot validate transfer to new donors, other cell types, infection or treatment efficacy.

## Locked inputs

Use a CPU runtime with Drive mounted. Notebook 06 expects the completed notebook 05 audit under `brain_reference/supervised/audits/20261212T184107426630Z/`. Its plan SHA-256 is `c34314bf10762e2785161c52b1d0c9b45b16fa4e7bf9657cfcddf0fac315c7d3`. Preserve that directory and the supervised cache. This is a project-specific benchmark. A fresh default run of notebook 05 selects the other study and creates a different plan.

The notebook checks the plan file, audit settings, development partitions, prior run selections, HGNC digest, public study checksum and per-comparison cell counts. Only the pinned CellGemma reference JSON files are needed. Local study files and the audit remain outside version control. Restore the original audit and matching cache if verification fails. Skipping the checks could silently change the evaluation.

| Group | Targets | Batches | Comparisons | Use |
|---|---:|---:|---:|---|
| Training | 112 | 4 | 448 | Vocabulary, regression and average response |
| Validation | 28 | 4 | 112 | Development evaluation |
| Holdout | 36 | 4 | 144 | Reserved |
| GSE124703 | 24 | 2 | 48 | External study, excluded |

The source matrix includes holdout cells. Filtering by permitted labels precedes count validation and aggregation. All four batches of a target stay together. Normalization uses the 17,148 unique coding features aligned in the primary study. For each target and batch, sum raw counts over cells with at least 200 detected aligned genes. Divide each group's vector by its total, multiply by 10,000 and apply log1p. Subtract the transformed control vector from the treated vector. The outcome is a change in normalized expression, different from the residual relative to the K562 shift in earlier notebooks.

## Controls and estimation

The primary analysis randomly divides each batch's control cells into two disjoint groups with seed 42. The first group defines training changes and the second defines validation changes. Within each split, all targets still use that batch's control group. Repeating the analysis with the full control pool shared across splits tests sensitivity to control handling. Using halves also reduces precision. The difference between the two analyses cannot isolate the effect of reuse alone.

- **No change** predicts zero for every outcome.
- **Training mean** averages the 112 training change vectors separately in each batch. Each target has equal weight.
- **Text ridge** uses lowercase alphanumeric tokens from the [pinned CellGemma reference](https://huggingface.co/google/cellgemma-e4b/tree/6212145e0131d3744171739ea5232afc6aaa7c76). Retain terms found in at least two training descriptions and fewer than all of them. Weight counts by `(1 + log(count)) × (1 + log((1 + n_train)/(1 + document_frequency)))` and normalize each nonempty row to unit length. Validation descriptions cannot alter the vocabulary or document frequencies. A zero row represents no recognized words. Its prediction is the fitted intercept. The dual linear ridge regression uses centered features, an unpenalized intercept and a fixed penalty of 1. Each target has one feature row and separate outputs per batch and gene. This model measures the value of word overlap. It uses no learned CellGemma embeddings.

## Reading the report

The primary metric is **gain_mean** for text ridge with split controls and masked genes. Mask every measured training and validation target symbol from all scoring vectors so the same panel applies to correct and shuffled matches. Masking occurs after normalization. The all-gene panel checks sensitivity to direct effects.

For each validation target and batch, compute RMSE across the scoring panel. Average the four batch scores per target, then average targets equally. Gains subtract model error from comparator error. A positive gain indicates lower error. Compare with both the mean and zero baselines. The 95% percentile intervals resample 28 validation targets with replacement 10,000 times, preserving all four batches and paired model scores for each target. These intervals condition on the training data and the chosen control cells. Missing donor and sample identifiers prevent an estimate of donor-level uncertainty.

Pearson and Spearman correlations compare predicted and observed changes within each case. Constant vectors have undefined correlation. The report counts finite Pearson comparisons. Batch agreement averages correlations over the six batch pairs within each target. High agreement can be generic across targets.

Signed hits count matching genes and directions. At depth 100 use 50 strictly positive and 50 strictly negative changes. At depth 200 use 100 of each. Stable sorting resolves ties by panel order. A missing direction or insufficient ranks leaves that comparison grid unscored. The zero baseline has no ranks.

For the assignment test, sum the signed hits for every predicted and observed target pairing across batches. Compare the diagonal total with 10,000 uniform random target permutations, applying one mapping to all four batches each time. The Monte Carlo tail fraction is `(1 + permutations tying or beating the observed total) / 10001`. The generic training mean should produce a tail fraction of 1. The main specificity diagnostic uses the masked top 100 with separate controls. These exploratory tests assume target labels are exchangeable under the null. Unequal cell counts and shared controls limit interpretation. A high hit count alone does not show target specificity.

## Outputs

Every run creates a new timestamped folder under `brain_reference/supervised/baselines/`. The manifest records the source revision, hashes, settings, environment, status and CSV checksums. Share the tables from sections 3–5 for review. The report includes only validation scores and aggregate diagnostics. No model checkpoint or raw cell data is exported.
