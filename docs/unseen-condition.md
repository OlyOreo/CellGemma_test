# 17 · Prediction for a withheld donor and condition

[Open Notebook 17 in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/17_unseen_condition.ipynb) · [Implementation](../brain_profiles/unseen_condition.py) · [Notebook 16](donor-prediction.md)

## Question

Can a condition's published graph description improve on a condition-blind predictor when the study provides no training responses for that condition? This is a retrospective test within the same developmental culture and cell annotation explored in Notebooks 14–16. The graph reference is available at prediction time. The conditions are unseen during response fitting only. Their identities, eligibility and aggregate results have been examined in earlier analyses.

## Data and separation

Reuse the public [UCSC TF screen](https://cells.ucsc.edu/?ds=cortical-lineage-perturb-44tf+tf-perturb-seq) from [GSE284197](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE284197). The day-7 inhibitory neuron cohort contains 5,361 condition cells and 861 non-targeting control cells. The 38,549 scored genes exclude all 44 direct study symbols and duplicate or empty symbols. The outcome is the difference between condition and control means within each donor and capture batch after per-cell normalization to 10,000 and log1p.

1. Hold out one person and all their measurements. For the primary analysis average the two capture batches per donor equally.
2. For each of 22 conditions, exclude that condition from every training donor. Each of the 88 predictions uses the remaining 21 conditions in three people. The other responses in the held-out person are never prediction inputs. Their controls only enter outcome measurement.
3. For a sensitivity check, repeat the analysis for each held-out capture batch separately, excluding that batch label across all training people. The 176 resulting profiles share donors. Within each analysis, compare models on exactly the same observations.

## Frozen descriptions and predictions

Use the pinned [CellGemma graph sentences](https://huggingface.co/google/cellgemma-e4b/blob/6212145e0131d3744171739ea5232afc6aaa7c76/kg_sentences.json). The module verifies the file's SHA-256. Each entry becomes a set of distinct endpoint symbols from all functional triples in the entry, excluding its own symbol. An entry can include edges between other nodes. Direction, repetition and path length are discarded. Treat membership as a binary vector and use cosine similarity. This requires no fitted vocabulary. A description without any overlap contributes zero additional prediction. It remains in every reported metric.

The primary comparison is between the last two models below. All averages and scales are recomputed separately for every withheld donor and condition.

| Model | Prediction |
| --- | --- |
| no_change | Zero difference from controls |
| train_mean | Average change over the training donors and training conditions |
| shrunk_mean | Training mean scaled toward zero |
| kg_ridge | Shrunken mean plus a regularized estimate from graph similarity |

Compute separate reliability scales for the common and condition-specific components as in Notebook 16, using only inner splits of the three training donors and only the 21 training conditions. For the graph component, fit kernel ridge regression with fixed penalty 1 to deviations of training condition means from their training grand mean. In symbols, with training similarity matrix K, held-to-training similarities k, and deviation matrix D, the estimate is kᵀ(K + I)⁻¹D. Multiply by the condition-specific scale and add the shrunken common mean. Align by the same deterministic sorted metadata labels in both the reference and response arrays. No language model weights, generated responses or earlier supervised holdout data are used.

## Assessment

The primary statistic is pooled MSE of shrunk_mean minus pooled MSE of kg_ridge. Positive favors the graph description. Reassign complete descriptions to labels 10,000 times (seed 1717). Use one common reassignment across all donor and condition folds on each draw. Both axes of the leave-one-out weight matrix undergo the same permutation. The fixed penalty and per-entry encoding make this equivalent to fitting every reassigned kernel from scratch. The response-only scales and means stay unchanged. A unit test compares the calculation with direct refits.

Report the upper-tail Monte Carlo p-value using (1 + ties or better) / 10,001. This tests exchangeability of descriptor assignments conditional on this sample and method. Correlated measurement quality or uneven cell counts can weaken that assumption. The other metrics are descriptive. RMSE is pooled. Pearson and Spearman correlations and signed top-100 and top-200 overlaps are averaged across profiles. Constant predictions have undefined correlation and ranking. Breadth counts compare condition-level MSE averaged over held-out observations.

The four people contribute overlapping folds. Statistical evidence for this particular graph representation cannot by itself establish generalization to an independent study, other cell classes or disease states. This is a comparison of statistical baselines. It does not evaluate CellGemma inference.

## Reproduce

Run on CPU using NumPy, SciPy, pandas and requests. Choose the same cache location as Notebook 16. With FETCH off, the supervised directory needs `cache/ucsc_tf_screen/` containing the four verified UCSC files and `cache/kg_sentences.json`. With FETCH on, missing files are downloaded, including the 1.61 GB compressed matrix if absent. Use a fresh destination.

```python
from pathlib import Path
from brain_profiles import unseen_condition
root = Path("brain_reference/supervised")
tables = unseen_condition.run(root, root / "unseen_condition" / "first_run", fetch=False)
```

The manifest records source checksums, coverage, randomization settings and completion. The report includes summary, donor, condition breadth, control coverage, fitted scale and permutation tables. No cell-level data or named condition rankings are written.
