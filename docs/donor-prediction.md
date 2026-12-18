# 16 · Predicting expression changes for known conditions across donors

[Run on CPU in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/16_donor_prediction.ipynb) · [Source](../brain_profiles/donor_prediction.py) · [Previous sensitivity checks](donor-sensitivity.md)

## Question

For a condition already observed in three people, how much does knowing its identity improve the predicted expression change in the fourth? The four folds share training donors. The study and cell type were selected after examining the earlier agreement results. This is exploratory internal validation. No external study, locked supervised holdout or CellGemma checkpoint is used.

## Cohort and outcomes

Use the same day-7 inhibitory neurons, 22 conditions and eight donor–batch blocks as [Notebook 14](donor-agreement.md). The [UCSC screen](https://cells.ucsc.edu/?ds=cortical-lineage-perturb-44tf+tf-perturb-seq) contains the public developmental culture data from [GSE284197](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE284197). Add 861 non-targeting control cells to the original 5,361 condition cells. Verify source hashes, barcode alignment, integer counts and detected features. Normalize each cell to 10,000 counts, apply log1p and compute group means. Score 38,549 genes after excluding all 44 direct study symbols and ambiguous features.

Within each donor and capture batch, subtract the non-targeting control mean from each condition mean. Each control pool is shared across that block's outcomes. Held-out controls enter only the measured test outcome. No test expression, centering across test conditions or fitted test statistics enter training.

- **donor** averages the two batch differences equally for each person, then holds out each person in turn. The 88 profiles are 22 known conditions times four donors.
- **exclude_batch** evaluates each held-out batch separately. It removes all training blocks with that capture label, then averages the remaining blocks within each training donor. All three training donors remain. The 176 profiles are repeated observations from the same four people. This analysis changes the precision of both train and test measurements. Compare models within each analysis.

## Predictions

Each donor and condition has equal weight. Predictions are vectors of control-relative changes.

| Output name | Prediction |
| --- | --- |
| no_change | Zero across all genes |
| train_mean | Average over all training donors and conditions |
| condition_mean | Average for the same condition over training donors |
| shrunk_mean | Training mean scaled toward zero |
| ridge | Scaled training mean plus a separately scaled deviation of the condition mean from the training mean |

The regularized predictor is a two-component shrinkage estimator. With this balanced design the two scales are equivalent to separate ridge penalties on the shared response and centered condition indicators. This simple baseline has no gene embeddings or condition descriptors. For each component, hold out each of the three training donors in turn. Predict the component by averaging the other two. Estimate one scale as the sum of prediction times observation divided by the sum of squared predictions across the three inner folds and all entries. Clip to [0, 1] and use zero for a zero denominator. Use those scales on the full three-donor training means. The two components are orthogonal over conditions, so the shared scale is identical for shrunk_mean and ridge.

## Endpoints

The primary test statistic is the reduction in pooled mean squared error (MSE) from shrunk_mean to ridge in the donor analysis. Independently permute the 22 condition labels within each donor, keeping each donor's assignment fixed across its batches and all overlapping folds. Refit both scales under each permutation. The common component is invariant and cancels from the difference. The implementation uses inner products to evaluate the equivalent refits. The one-sided Monte Carlo p-value is (1 + ties or better) / 10,001 with seed 1616. This tests label correspondence under exchangeability. Unequal condition counts and other recurring technical patterns can affect that assumption.

Report pooled root MSE and mean profile-level Pearson and Spearman correlations. Signed hits count shared genes with matching sign in the top 100 or 200 by absolute change, with ties settled in stable file order. Constant predictions have undefined correlations and rankings. There is no separate significance test for the rankings, correlations or capture sensitivity analysis.

The exploratory breadth check was added after inspecting the pooled results. Average each condition's squared error across held-out observations before counting improvements. The largest-two share divides the two largest MSE gains by the total net gain when positive. It can exceed one if other conditions lose accuracy. The remaining mean uses the same predictions, with no model refit. This is a concentration diagnostic.

## Observed results

| Analysis | No change RMSE | Shrunken mean RMSE | Ridge RMSE | Donors improved vs no change | Conditions improved vs no change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Donor | 0.042323 | 0.042308 | 0.041502 | 4/4 | 11/22 |
| Exclude batch | 0.057777 | 0.057766 | 0.057366 | 4/4 | 10/22 |

In the primary test the MSE reduction over shrunk_mean was 0.00006761. None of 10,000 random assignments reached it (p ≈ 0.00010). Two conditions accounted for 72.3% of net MSE improvement over no change. The median condition had slightly worse MSE than no change. Prediction for an unseen condition, disease transfer and therapeutic efficacy remain untested.

## Reproduce

From a repository checkout use a CPU runtime with NumPy, SciPy, pandas and requests. In Colab set DRIVE to match the cache location. Enable FETCH if the cache lacks files. The compressed matrix is 1.61 GB. Offline use requires all four files in the supervised directory under `cache/ucsc_tf_screen`.

```python
from pathlib import Path
from brain_profiles import donor_prediction
root = Path("brain_reference/supervised")
tables = donor_prediction.run(root, root / "donor_prediction" / "new_run", fetch=False)
```

Use a fresh destination each time. Check the completed manifest and source hashes. The output includes summary, donor, coverage, inner weight, concentration and permutation tables plus a text review. Keep derived tables and data outside the Git repository.
