# 15 · Cell count, annotation and capture sensitivity

[Open Notebook 15 on CPU](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/15_donor_sensitivity.ipynb) for a fresh session. Set DRIVE to match Notebook 14. FETCH enables missing downloads if needed. A new Colab session has a separate local disk.

## Continue in Notebook 14

If Notebook 14 is still connected, paste this into one new cell there. It uses the variables from sections 1 and 2, reads the existing cache without requesting UCSC downloads and verifies the previous run. The separate Python process avoids mixing versions of the project.

```python
from google.colab import files
repo15 = tempfile.mkdtemp()
dest15 = root14 / "donor_sensitivity" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
subprocess.check_call(["git", "clone", "--depth", "1", "-b", "stage1-brain-profiles",
                       "https://github.com/OlyOreo/CellGemma_test.git", repo15])
subprocess.check_call([sys.executable, "-u", "-m", "brain_profiles.donor_sensitivity",
                       str(root14), str(dest15), "--previous", str(dest14)], cwd=repo15)
files.download(str(dest15 / "review.txt"))
```

## Question and scope

The [Notebook 14 design](donor-agreement.md) is held fixed. In the same developmental culture, do relative differences between condition profiles recur across people when cell counts are equalized? IN is primary. The two other annotations are exploratory. These are follow-up checks chosen after viewing Notebook 14, using the same four individuals. The separate supervised benchmark is never read.

## Metadata checks

Within each donor and capture batch, compare the pattern across conditions for log group size, mean log total counts per cell, mean log detected genes per cell and proportions of each released `predictions` label. Center each feature across conditions and divide the full centered matrix by its Frobenius norm. The inner product between blocks is Pearson correlation across conditions for a scalar, or a normalized similarity for the composition table. Constant blocks contribute zero. Use only different donors in different batches. Average eligible batch comparisons within each donor pair, then weight the six pairs equally.

The local audit of 7,608 cells gave the following estimates. Parentheses contain Holm-adjusted permutation p-values across the 12 checks.

| Type | Log cell count | Log depth | Log genes detected | Composition |
| --- | ---: | ---: | ---: | ---: |
| IN | 0.708 (0.0012) | 0.058 (0.995) | 0.103 (0.355) | 0.001 (1.000) |
| RG_DIV | 0.531 (0.0022) | 0.000 (1.000) | 0.017 (1.000) | −0.070 (1.000) |
| IPC_IN | 0.262 (0.499) | −0.004 (1.000) | 0.049 (0.498) | 0.094 (0.499) |

Counts can reflect representation, biological differences or sample processing. They affect precision. These correlations alone cannot attribute expression agreement to any one cause. The released predictions may derive from the same expression measurements.

## Expression checks

All variants use the same barcode alignment, gene exclusions, normalization and within-block centering as Notebook 14. For a continuation, compare all four source hashes and replay the original observed statistics to within 1e-7 before releasing scores.

| Variant | Change from original |
| --- | --- |
| original | Recompute the full cohort for reference |
| balanced | Take ten cells per condition in every donor and batch, without replacement within a draw |
| qc | Remove linear associations with log total counts and log detected genes within each block |
| annotation | Account for the released prediction categories within each block |
| balanced_joint | Apply both adjustments to each of the same balanced draws |
| modal_only | Keep the most frequent prediction if all groups still have at least ten cells |

The modal restriction is feasible only for IN (5,334 of 5,361 cells). The smallest restricted group has four cells for IPC_IN and two for RG_DIV. No conditions are dropped to make these comparisons possible. Adjustments project cell expression off the centered covariates before taking means. These covariates may themselves reflect real biological changes.

For balanced variants average the 20 correlation matrices for each donor pair before scoring and testing. The subsample range shows sensitivity to cell selection. It is not a confidence interval. The lower cell count can attenuate agreement even in the presence of a real signal. For each unordered capture contrast, average over available orientations within donor pair, then over available pairs. Different contrasts cover different sets of people. Report donor pair counts in `batch_contrasts.csv`.

All tests use 10,000 randomizations with seed 1515. A donor gets one permutation of conditions per draw, shared across its batches and pair comparisons. The statistic is mean matched similarity. Report matched minus mismatched correlation as the expression gap. Holm adjustment covers all 13 new expression comparisons as a separate family. The original rows have blank adjusted p-values because they repeat the earlier analysis. Repeated draws, annotations and batch contrasts provide no additional biological donors. The analysis cannot validate model accuracy, transfer or clinical benefit.

## Output files

Each run creates a new directory under `brain_reference/supervised/donor_sensitivity`. Check `manifest.json` for completion. The small `review.txt` summarizes coverage, metadata, expression, capture contrasts and subsample ranges. Detailed tables are `coverage.csv`, `metadata.csv`, `sensitivity.csv`, `batch_contrasts.csv` and `subsamples.csv`. For offline metadata only, use `brain_profiles.donor_sensitivity.run(root, dest, metadata_only=True)` with the supervised directory and an unused output path.
