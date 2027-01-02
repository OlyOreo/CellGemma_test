# 29 · Do target-specific responses reproduce across donors?

[Notebook 29](../notebooks/29_lineage_replication.ipynb) · [Analysis](../brain_profiles/lineage_replication.py) · [Tests](../tests/test_lineage_replication.py) · [Prior design](objective-audit.md)

**Yes, for these three measured conditions.** In each of five new donors, every original profile correlated most strongly with its own label. The mean correlation across genes was 0.533 for matching targets and −0.259 for mismatches. The mean paired difference was +0.792. These are within-study results in uninfected, developing human cortical cultures.

**Decision.** Proceed to a separately specified test of a fixed predictor before spending GPU units on a larger QLoRA search. This experiment establishes a reproducible measurement for three known targets. It provides no estimate of CellGemma accuracy, transfer to new targets or infected tissue, or treatment effectiveness.

## Primary results

The reference is the mean of four original donors. Each new donor contributes equally. The gap is the mean of the three within-target differences between the matched correlation and the average of the two mismatches.

| New donor | Matched r | Mismatched r | Gap | Correct first choices |
| --- | ---: | ---: | ---: | ---: |
| L01 | 0.615 | −0.296 | 0.911 | 3/3 |
| L02 | 0.536 | −0.258 | 0.794 | 3/3 |
| L04 | 0.408 | −0.202 | 0.610 | 3/3 |
| L05 | 0.581 | −0.283 | 0.864 | 3/3 |
| L06 | 0.524 | −0.256 | 0.780 | 3/3 |

The correct mapping ranked first among the six global label assignments. The runner-up swapped NR2E1 and SOX2 and had a gap of +0.351. The exact fraction tying or beating the correct mapping was 1/6, the finest possible resolution. The 15 comparisons share donors, conditions and a common reference. Treating them as independent tests would exaggerate the evidence.

Omitting any one lineage donor left a gap of at least +0.762. Omitting one of the four original donors and rebuilding the reference left a gap of at least +0.756. The result survived removal of the previously influential original donor 3.

### Does one target drive the result?

Mean same-target r was 0.637 for ARX, 0.452 for NR2E1 and 0.510 for SOX2. Centering three profiles can induce negative correlations among mismatches. A separate comparison therefore uses the difference between two target profiles, which removes the third target and the common control.

| Difference compared across screens | Mean r | Minimum r | Maximum r |
| --- | ---: | ---: | ---: |
| ARX − NR2E1 | 0.578 | 0.479 | 0.640 |
| ARX − SOX2 | 0.624 | 0.532 | 0.680 |
| NR2E1 − SOX2 | 0.375 | 0.199 | 0.507 |

All three differences were positively correlated in every new donor. Agreement was weakest for NR2E1 versus SOX2. This comparison matters because the two stronger contrasts both include ARX.

## Data and sensitivity analyses

[Ding et al., Nature (2026)](https://doi.org/10.1038/s41586-025-09997-7) describe a separate day-7 lineage experiment in nine human donors. The authors transferred annotations from the initial screen. The two screens use distinct donor codes and share a research setting and annotation system. Independent replication in another laboratory remains untested.

The [Notebook 28 plan](objective-audit.md) fixed eligibility using annotations before scoring lineage expression. ARX, NR2E1 and SOX2 are the three shared conditions out of 22 in the original panel. Only the exact IN cell annotation was included. The same three targets and non-targeting controls had to be present in each of two qualifying captures per donor.

| Analysis | Donors | Cells including controls | Mean matched r | Gap | Weighting |
| --- | ---: | ---: | ---: | ---: | --- |
| clone5, primary | 5 | 3,809 | 0.533 | 0.792 | Equal weight for each eligible clone within a capture and condition |
| clean_cells5 | 5 | 3,809 | 0.550 | 0.815 | Equal weight for the cells of those same clones |
| cells5 | 5 | 6,110 | 0.591 | 0.874 | All cells with one target label or a control label in the same captures |
| cells6 | 6 | 6,748 | 0.561 | 0.830 | Same cell-level rule with L09 added |

The primary analysis included 2,440 distinct clones. There were 674 for ARX, 399 for NR2E1, 805 for SOX2 and 562 for non-targeting controls. The rule required at least ten distinct clones per arm in each capture after excluding clones that occurred in multiple captures or had inconsistent target labels anywhere in the release. The smallest eligible group contained 17 clones. The cell-level sensitivity analyses used the original ten-cell threshold. All codes follow Notebook 28. Captures, clones, genes and sensitivity analyses do not increase the biological donor count.

## Verification and scoring

1. Verify the original four-donor aggregate, both metadata files, lineage matrix and axes against recorded checksums. Join 129,003 unique barcodes to metadata IDs and require the original ordered gene panel.
2. Read the selected cells from the [UCSC lineage matrix](https://cells.ucsc.edu/cortical-lineage-perturb-44tf/lineage-resolved/matrix.mtx.gz). Verify nonnegative integer expression and the detected genes of each selected cell against the released **Expressed Genes** field. As in Notebook 16, normalize each cell using all 38,593 features to 10,000 counts and apply log1p. Exclude the 44 targets from the original screen, including all five lineage targets. Score the remaining 38,549 genes.
3. Subtract non-targeting controls within capture, then subtract the average response across the three targets in each capture. The shared control cancels algebraically. The result describes differences between targets and cannot establish restoration of a healthy state.
4. Average two captures equally per donor. Average the four original donors equally. For each new donor compute nine Pearson correlations across genes between the three original and three new profiles.
5. Compare matching and mismatched targets as above. Apply each of the six orders to all donors together, counting ties as at least as good. Recompute the reference for each original donor omission. For a new donor omission average over the remaining new donors.
6. Correlate the original pairwise differences with the corresponding differences in each new donor. Compute within-person agreement by applying the matching analysis to each donor's two captures.

A second calculation from the selected raw counts independently averaged the cells and clones, then used NumPy correlation matrices. All 189 correlations across the four analyses agreed within numerical tolerance. The original outer prediction test and the separate external study remained unscored.

## Local replay

Use a CPU checkout with the numerical dependencies of Notebook 28, Matplotlib and IPython. Open [Notebook 29](../notebooks/29_lineage_replication.ipynb) from the repository root or the notebooks directory. To view a completed report, extract it and set `report_dir` to the folder containing the CSVs. For a fresh run leave it at `None` and set these paths in section 1.

- `folder` contains the original `day7_aggregate_inputs.npz`, the [initial metadata](https://cells.ucsc.edu/cortical-lineage-perturb-44tf/tf-perturb-seq/meta.tsv) named `meta.tsv` and the [lineage annotations](https://cells.ucsc.edu/cortical-lineage-perturb-44tf/lineage-resolved/meta.tsv) under a second name ending in .tsv. The lineage file is located by content.
- `cache` contains the lineage matrix, [barcodes](https://cells.ucsc.edu/cortical-lineage-perturb-44tf/lineage-resolved/barcodes.tsv.gz) and [features](https://cells.ucsc.edu/cortical-lineage-perturb-44tf/lineage-resolved/features.tsv.gz). Keep these separate from the original screen, which uses the same filenames. Set `fetch_missing = True` for resumable transfers from UCSC.
- Test with `python -m unittest discover -s tests -p "test_lineage_replication.py"`.

Fresh runs create a timestamped folder under `brain_reference/supervised/replication29`. The manifest records source digests. Nine CSVs give summaries, donor and target results, pairwise differences, all correlations, omissions, within-donor agreement, the six assignments and per-arm support. The figure displays the primary results.
