# Implementation plan and analysis notes

## 1. Establish the reference library

The notebook reads one study at a time. Source counts stay in each sample's H5AD X matrix. The original data downloads remain in the cache. The importers use counts and preserve source metadata where available. The analysis keeps only features shared across the selected samples, so differences in reference annotation can change the denominator. Confirm identifier type, reference genome, duplicated features and common gene coverage before comparison.

The initial QC rule retains cells with positive library sizes and at least 200 detected features. This is an editable exploratory filter. Inspect raw droplet quality, doublets, mitochondrial content and the effect of thresholds per assay. Marker suggestions require at least two detected panel genes and an untied highest average log-normalized panel score. The score gap is descriptive. Immature, mixed and unusual populations are particularly vulnerable to misclassification. Retain original author annotations when available and document label revisions.

**Identity contract**

| Field | Meaning |
|---|---|
| study, source | Accession and adult, prenatal or organoid compartment |
| unit | Donor ID for tissue or iPSC line for organoids |
| sample | Unique specimen, organoid or smallest resolved sample pool |
| batch, protocol | Differentiation or technical context |
| age_years | Adult donor age in years |
| day | Organoid culture age in days |
| stage | Documented developmental label, when supported |
| cell_type | Reviewed broad cell class or an explicitly provisional suggestion |

Keep unavailable ages blank. Never infer maturity from a cell label. Day and developmental stage are separate fields. Avoid inventing a new individual for every barcode, technical lane or aliquot. Keep the same sample ID across technical replicates of one specimen. Cells without assigned labels are excluded. For the two combined matrices, populate the template from study metadata and retain only documented identities. A blank unit or sample stops aggregation.

## 2. Construct and audit each profile

- Sum raw counts for each sample and cell type. Convert each sum to counts per million over shared features.
- For each requested subgroup, take the arithmetic mean across eligible samples within each unit. Average these unit means with equal weight. A donor with more cells does not dominate. Multiple lines from one person would require a further donor-level grouping before claiming population independence.
- Use broad groups and their narrower views side by side. Adult cut points default to 18, 40 and 60. A 39.9-year-old enters the first band. Unknown ages contribute only to compatible views such as the broad group. The dACC source table has two, seven and one donors respectively before cell filtering. Report actual coverage per label.
- An organoid line represented at multiple ages may have a different mix of samples than another line. Inspect membership, batch and protocol. For comparisons, check matched units and avoid interpreting composition differences as developmental effects.
- Study boundaries are the default. The optional Python argument `pooled=True` adds descriptive views for aligned inputs. Only use it after reviewing feature identity, comparable measurements, global identifiers and donor overlap. The notebook keeps studies separate.

## 3. Quantify uncertainty

Within a sample and label, compare two disjoint subsets of equal size, repeated five times at feasible sizes. Spearman correlation uses features detected on either side. Top-1,000 overlap is the fraction shared between the two lists. It remains undefined if either side detects fewer than 1,000 features. Ties use column order. The catalog also reports the lowest overlap between the full aggregate and any leave-one-unit-out aggregate. No independent-unit statistic is available for a single donor or line.

These are sampling diagnostics. No fixed cell count or correlation guarantees reliable perturbation predictions. Compare stability at increasing depths and inspect sensitivity to donors alongside batch effects. Neither resampled cells nor multiple model draws add independent donors.

## 4. Interpret the outputs

| File | Contents |
|---|---|
| profiles.csv | Profile selector, sizes, detected features and caveats |
| membership.csv | Exact member samples, raw count row, metadata and weight per profile |
| pseudobulk_counts.csv.gz | One summed raw count vector per sample and cell type |
| expression_cpm.csv.gz | Profile by feature table in balanced linear CPM |
| stability.csv | Split comparisons by sample, type, depth and repeat |
| used_metadata.csv.gz | Filtered observation metadata, including unassigned cells for auditing |
| run.json | Study, selected samples, settings and expression scale |

## 5. Next milestones

1. Validate each live download and review a small reference subset in Colab. Confirm sample counts, annotations and feature scales before increasing cohort size.
2. Assess baseline compatibility with the [CellGemma model card](https://huggingface.co/google/cellgemma-e4b#best-practices). Balanced CPM is a descriptive output. Model preprocessing requires matched protein-coding features, normalization, a compatible mean shift and an independently evaluated decoder.
3. Evaluate prediction performance separately against measured, non-infectious neuronal response data. Hold out independent units and report uncertainty against simple baselines. Keep knockdown, activation and knockout evidence separate. A reference atlas cannot substitute for these measurements.
