# Human host RNA evidence for Balamuthia encephalitis

Reviewed 12 December 2026 · [Study and specimen inventory (JSON)](../references/host_rna.json)

**Two studies describe four measurement groups.** One supplies an organoid-level comparison with individual expression columns. The clinical study supplies cell-level observations in cerebrospinal fluid (CSF). Neither establishes cell-type-specific expression in human brain lesions or validates how those cells respond to a drug.

## Cerebral organoid measurements

[Tongkrajang et al. (2024)](https://doi.org/10.1371/journal.pntd.0012274) report three biological replicates per group from a single human iPSC line. [Table S1](https://doi.org/10.1371/journal.pntd.0012274.s009) contains six bulk expression columns alongside statistics. [Table S2](https://doi.org/10.1371/journal.pntd.0012274.s010) covers 100 highly expressed features from the same samples. All 100 identifiers occur in S1. The tables provide no extra donors or single-cell barcodes.

| Published sample | Features above zero | Largest feature as % of column total |
|---|---:|---:|
| Control 2 | 25,115 | 3.08% |
| Control 3 | 28,116 | 1.03% |
| Control 7 | 29,371 | 22.69% |
| Coculture 2 | 23,646 | 1.61% |
| Coculture 3 | 23,374 | 1.64% |
| Coculture 7 | 19,945 | 37.79% |

### Quality and interpretation

- The two text exports inspected for S1 agree on the 62,700 distinct feature IDs and the six numeric columns. Across those columns, 22,986 rows are zero in every sample. All six columns are finite and nonnegative. Every positive value in the inspected exports has a fractional part. The exact normalization is unconfirmed.
- The largest feature accounts for over a fifth of the total in both samples labelled 7. This is a concentration measure. It does not by itself establish poor quality or justify discarding samples. The paper notes high variation across controls.
- Matching numeric suffixes do not establish paired observations. Confirm sample provenance, whether any organoids were pooled, and which batch each sample belongs to before describing independent replication.
- Keep these measurements separate from the Stage 1 single-cell count inputs. Rounding the values cannot recover documented raw counts. Whole-organoid expression can change when cell proportions change. It cannot specify how an individual astrocyte or neuron responded.

## Clinical observations

[Zhang et al. (2025)](https://doi.org/10.3389/fimmu.2025.1677014) describe overlapping specimens from one cohort. The following rows cannot be added to estimate the number of patients.

| Measurement | Cases | Interpretation |
|---|---|---|
| Bulk CSF | 7 specimens from 5 patients | Three serial samples came from one patient. The negative control was a pathogen-negative patient with epilepsy. |
| Single-cell CSF | 1 specimen from 1 of those patients | The late CSF sample was collected in a treatment context. The 24,840 reported cells include idiopathic intracranial hypertension and multiple sclerosis comparators. |
| Bulk blood | 3 samples from the same longitudinal patient | Peripheral observations. A matched healthy blood comparison was not verified. |

The paper states that underlying data are available from the corresponding author upon reasonable request. The [supplement section](https://www.frontiersin.org/journals/immunology/articles/10.3389/fimmu.2025.1677014/full#supplementary-material) lists a workbook. Its contents were not independently inspected. The paper gives two different dates for the second CSF collection, so this inventory uses the reported order only.

## Coverage and gaps

The review covered PubMed, GEO DataSets, BioProject, SRA and the two publishers. Search concepts included Balamuthia, Naegleria fowleri, amoebic encephalitis, human brain, organoid, transcriptome, single-cell and single-nucleus sequencing. This was a targeted search. No public human lesion single-cell or single-nucleus expression matrix was verified in the records reviewed.

- [GPL37067](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL37067) is a platform record. Its species labels alone do not demonstrate an expression study.
- The [2024 bulk](https://pubmed.ncbi.nlm.nih.gov/39735262/) and [2026 spatial](https://pubmed.ncbi.nlm.nih.gov/43100613/) Naegleria brain papers concern mice. They are outside this human Balamuthia inventory. Parasite-only RNA records are also excluded.
- A cell-specific human lesion reference would require authorized human tissue measurements, documented sample provenance, a defensible comparison group and treatment context. Tissue collected from a lesion does not establish infection of every cell.
- A disease observation alone cannot establish a treatment response. No record here supports a validated neural perturbation model.

This inventory contains study metadata and descriptive quality summaries only. It includes no patient-level expression matrices or model inputs.
