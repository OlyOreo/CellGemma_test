# Annotation and provenance of the 2021 neuronal data

[Notebook 11](../notebooks/11_annotation_provenance.ipynb) distinguishes three questions. Does a processed expression row match its original barcode? Do the fields in the processed file agree with one another? Is there independent evidence for the assignment on that cell? A correct count matrix and even perfect per-guide totals can coexist with switched labels.

## Source evidence

[Tian et al., Nature Neuroscience (2021)](https://www.nature.com/articles/s41593-021-00862-0) provide a [public manuscript](https://pmc.ncbi.nlm.nih.gov/articles/PMC8254803/), [GSE152988](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE152988) and [CRISPRbrain](https://crisprbrain.org/guide/). The manuscript says original analysis code is available upon request. The GEO expression records provide four filtered matrices. The public documentation reviewed did not establish a downloadable, independent lane-by-barcode assignment table. The portal describes single-cell visualizations and differential expression exports. The absence of a verified file here does not establish that the authors never released one.

The [scPerturb processing notebook](https://github.com/sanderlab/scPerturb/blob/b69f72a070a92bcbaf41e7f9897b11598109ab48/dataset_processing/notebooks/data_processing_JS.ipynb) uses separate mapped text files for the 2021 inputs. It merges metadata on barcode and selects expression rows using membership in the mapped set. Membership alone does not prove ordering. That is why the audit checks the resulting row contents. The same code derives the perturbation field from the guide name, truncates barcode suffixes and assigns batch numbers per input. The [QC notebook](https://github.com/sanderlab/scPerturb/blob/b69f72a070a92bcbaf41e7f9897b11598109ab48/dataset_processing/notebooks/quality_control_JS.ipynb) adds summary fields. See [10](measurement-audit.md) for the GEO accessions, source links and lane interpretation.

## What is comparable?

| Stage | Reference | Notebook check |
| --- | --- | --- |
| Detected CRISPRi neurons | Approximately 58,000 in the manuscript | Sum the four GEO filtered-matrix column counts |
| Median genes per detected cell | Approximately 4,341 | Median of all four lanes' per-cell detected feature counts together, before coding-gene restrictions |
| Single assignment | Approximately 35,000 in the manuscript | Attempt an exact count from Supplementary Table 5, first tab |
| Harmonized file | 32,300 rows in the 05 audit | Count metadata records, check lane-specific barcode matches and replay the naming rule |
| Project training and controls | 19,389 and 437 in 05 | Verify per-group counts and compare each unambiguous expression row with its original |

The approximate published numbers are descriptive anchors. Do not infer the exact count removed by any filter by subtracting one stage from another. The original authors describe additional QC and downstream classification. This notebook audits reported input summaries. It does not reproduce the authors' downstream biological results.

## Interpreting the checks

1. **Original expression.** Use the 05 plan and checksum-pinned [scPerturb release](https://zenodo.org/records/13350497). Reuse the original count files under `supervised/cache/geo10`. Match by lane and unique 16-base barcode. A repeated barcode across different lanes is allowed. Compare exact integer counts in blocks on unique shared symbols if at least 95% of the processed features align. Check the reported gene coverage. Whole-matrix totals have no label stratification. Only the training and control groups enter linked expression comparisons. The 36 holdout outcomes are never evaluated.
2. **Internal consistency.** Check the first underscore-delimited field against the stored label, treating the non-targeting prefix as control. Report missing or multi-valued rows through the replay denominator. Report the number of rows where one guide has conflicting labels. This checks related fields from one source.
3. **Published aggregates.** Try the [PMC workbook](https://pmc.ncbi.nlm.nih.gov/articles/instance/8254803/bin/NIHMS1710973-supplement-Supplemental_Table_5.xlsx) and then the [journal download](https://static-content.springer.com/esm/art%3A10.1038%2Fs41593-021-00862-0/MediaObjects/41593_2021_862_MOESM7_ESM.csv). The publisher labels its file CSV while describing two tabs. Inspect actual file format. Require overlap with at least half of observed single guide IDs and an unambiguous count column. Use case-insensitive identifiers, with no fuzzy matching. Check counts for shared identifiers and report unmatched IDs separately. An unmatched layout or unavailable download yields an unverified result. A local published copy can be supplied through `TABLE5`. The run logs source and digest. A discrepancy may reflect a different stage of processing.
4. **Independent mapping.** The optional `ASSIGNMENTS` field accepts a path to a separate 2021 CRISPRi TSV with header `lane`, `barcode`, `guide_id`. Use numbered lanes 1–4 with a unique key in each lane. The audit rejects duplicate or malformed source keys. It reports coverage and exact agreement on uniquely linked single annotations. The user must establish provenance of any supplied map. Re-exporting scPerturb labels would provide circular evidence. No new labels are assigned or saved.
5. **QC sensitivity.** The manuscript prints more than 2,000 genes and less than 0.15% mitochondrial transcripts for CRISPRi. For training and controls only, count nonzero features before the coding-panel restriction and use the share of total counts from MT-prefixed symbols (`MT-`). Apply the literal cutoff of 0.0015 as a fraction. Also show 0.15 as a fraction (15%) to illustrate unit sensitivity. The latter is an assumption for comparison. Neither interpretation changes the locked analysis. These statistics cannot establish which convention the original code used.

The report is `brain_reference/supervised/provenance/<run>/review.txt`. CSVs and the manifest preserve coverage, source checksums and incomplete checks. Completion means that the report was written. Read the warnings at the top before interpreting the tables. No per-cell source identifiers or gene rankings are exported.

## Candidate for a stronger replication design

[Ding et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC12999477/) report a 44-factor screen in primary cortical progenitor cultures from **four human individuals**. Their demultiplexing section explicitly describes assigning individuals and merging the same individual across lanes. [GSE284197](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE284197) lists processed H5AD files, including `GSE284197_screen.h5ad`. This is a stronger documented design for examining donor variation. The developmental context differs from day-10 iPSC-derived neurons.

Before using it, inspect the released observation fields to verify donor identity, developmental day, cell type, control coverage and the number of conditions shared across donors. Separate the 44-factor human 2D screen from the smaller lineage-tracing cohort, slice and nonhuman data. Never infer an independent donor from a lane number. This is a metadata recommendation only. Notebook 11 does not download the new study or inspect its outcomes.

| Additional public source | Evidence and limitation |
| --- | --- |
| [GSE250378](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE250378) | Human differentiation series with replicate labels across days 0, 2 and 4. Confirm biological independence before treating labels as donors. |
| [GSE272093](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE272093) | Neuronal monoculture and iAssembloid samples. Their distinct culture contexts require separate analyses. |
| [GSE253842](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE253842) | GEO explicitly describes one biological replicate split across two wells. It cannot address donor replication. |
