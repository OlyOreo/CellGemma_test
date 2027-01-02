# 13 · Donor coverage in human cortical cultures

[Notebook 13](../notebooks/13_donor_audit.ipynb) asks which parts of a public study have enough overlapping annotations to **measure** agreement between individuals. It reads metadata only. It cannot establish whether expression profiles agree.

## Source and scope

[Ding et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC12999477/) describe human prenatal cortical progenitor cultures from four individuals. [GSE284197](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE284197) contains several experiments. This audit uses only the authors' [UCSC TF Perturb-seq screen](https://cells.ucsc.edu/?ds=cortical-lineage-perturb-44tf+tf-perturb-seq). The lineage, clone, inhibitory-neuron-only, slice and nonhuman datasets are outside the audit. The IN row below comes from the main screen.

The [TSV](https://cells.ucsc.edu/cortical-lineage-perturb-44tf/tf-perturb-seq/meta.tsv) matched the [public dictionary](https://cells.ucsc.edu/cortical-lineage-perturb-44tf/tf-perturb-seq/dataset.json) on 137,317 cells, 27,241,727 bytes and the published MD5 prefix `effd0ceb4c`. The reader pins the locally measured SHA-256. This is a companion export. Barcode correspondence to the GEO H5AD remains unverified. Cite [Speir et al.](https://academic.oup.com/bioinformatics/article/37/23/4578/6318386) for the UCSC Cell Browser.

Use `individual` for people, `timepoint` for differentiation day, `batch_name` for the five capture batches and `supervised_name` for the supplied cell annotations. The field `batch` has only two levels corresponding to day. The same two people at D0 both occur at D7. Gestational stage and time in culture are separate attributes.

## Accounting for cells

| Day | Raw cells | People | Batches | Excluded WT | Excluded combined labels | Remaining Technical excluded | Retained, including controls | NT controls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D0 | 21,151 | 2 | 2 | 10,656 | 8,775 | 0 | 1,720 | 173 |
| D7 | 116,166 | 4 | 3 | 8,205 | 76,522 | 764 | 30,675 | 3,137 |

The exclusion columns are sequential. Use only explicit NT cells with the non-targeting annotation as controls. Keep WT separate, including the 404 rows with missing target annotations. Exclude comma-separated Gene_target values to avoid attributing a combination to any one condition. Retain single labels and NT in nontechnical classes. This choice narrows the population substantially. The released labels do not prove that a cell received only one guide or that its expression changed.

## Four-donor coverage at D7

Each entry counts conditions out of 44. The first two columns require at least 10 or 25 cells for the condition and as many NT control cells in each of four people, pooling batches within a day and annotation. Controls are shared within a stratum. The final two columns require at least ten of each **within a batch** in every person. Different people can qualify in different batches.

| Annotation | Pooled 10 | Pooled 25 | At least one qualifying batch | At least two qualifying batches |
| --- | ---: | ---: | ---: | ---: |
| All cell types | 44 | 44 | 44 | 43 |
| IN | 43 | 28 | 32 | 22 |
| RG_DIV | 32 | 7 | 18 | 8 |
| IPC_IN | 29 | 9 | 14 | 7 |
| RG-Astro | 19 | 0 | 4 | 0 |
| EN_ImN | 10 | 0 | 1 | 0 |
| EN | 5 | 0 | 1 | 0 |
| IPC_EN | 0 | 0 | 0 | 0 |
| OPC-Oligo | 0 | 0 | 0 | 0 |

No individual D7 batch contains all four people. The IN subset has 9,196 retained cells including 918 controls. Its four-donor count under the single matched batch rule drops from 32 to 7 when increasing the threshold from ten to 25. Counts at 1, 10 and 25 are descriptive sensitivity checks. None is an estimated sample size requirement.

D0 allows only a two-person comparison. In the D0 all-types summary, 25 conditions meet the ten-cell criterion in both people and nine meet the 25-cell criterion. Comparing D0 and D7 without matching individuals would mix differences in time and cohort composition. Pooling all cell types could also reflect compositional shifts. Cell types are annotated after perturbation, so conditioning on them can change which cells enter each group.

## Reuse

Run from the repository root with the project dependencies. Notebook 13 checks `brain_reference/supervised/cache/ucsc_tf_screen/meta.tsv` first. It can fetch the TSV or use a local META_FILE. DRIVE is optional in Colab. Outputs in `brain_reference/supervised/donor_audit/<run>` include a source manifest and six aggregate tables. The report replaces the individual IDs with consistent aliases. The raw metadata, cell IDs and condition names stay out of the report.

Before measuring expression, check cell IDs and expression units against the exact matrix release. Verify that each donor retains its controls after alignment. The donor is the biological replicate. Capture batches measure technical variation within this design. This dataset addresses a different developmental context from GSE152988.
