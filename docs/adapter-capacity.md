# 31–35 · Does a larger adapter improve transfer?

[Representation audit](../notebooks/31_representation_audit.ipynb) · [Hosted comparison](../notebooks/32_adapter_capacity.ipynb) · [Expression decoder](../notebooks/33_expression_decoder.ipynb) · [Graph correction](../notebooks/34_graph_residual.ipynb) · [Validation review](../notebooks/35_validation_review.ipynb) · [Ubuntu experiment runner](ubuntu-research.md)

**The four-block adapter lowered development RMSE in all four folds.** Its pooled advantage was 0.010477% over the one-block adapter, 0.012291% over frozen NF4 and 0.014669% over the shifted four-block control. These changes are small. When grouped by validation donor the wider adapter lost to all three comparators for donor 4. It placed the correct label first in 11 of 38 rows, compared with 12 for the smaller adapter. It merits an independent check for continuous error. The evidence does not support an improvement in label ranking.

## Results on public day-7 cultures

The three lineage targets from Notebook 30 were removed. The remaining 19 conditions are evaluated in two donors each. In this table, gain is the percentage reduction in pooled RMSE relative to predicting the same response for every label after centering. Negative values favor that zero-deviation reference.

| Predictor | Gain on 38 rows | Gain on 27 remaining rows | First choices on 38 | Mean matched minus mismatched r |
| --- | ---: | ---: | ---: | ---: |
| Functional graph | −0.004295% | +0.003231% | 9 | −0.01520 |
| Cached frozen layer 42 | +0.009205% | +0.002340% | 9 | +0.02540 |
| Rank-four expression decoder | +0.007062% | +0.000617% | 8 | +0.02375 |
| Graph with residual correction | +0.001195% | +0.005126% | 7 | +0.00581 |
| Frozen NF4 in the GPU run | +0.025394% | +0.018798% | 12 | +0.03855 |
| Last-block rank 2 | +0.027208% | +0.020870% | 12 | +0.03974 |
| Four-block rank 8 | **+0.037682%** | **+0.030947%** | **11** | **+0.04029** |
| Four-block rank 8 with shifted labels | +0.023017% | +0.010273% | 11 | +0.03422 |

**Data reuse.** Within each fold, the validation donors and condition labels are both excluded from training. Across earlier notebooks, however, these donors and labels have been inspected repeatedly. Eleven of the 38 evaluated donor–condition pairs coincide with earlier outer-test assignments. We did not run the original outer protocol. Those assignments can no longer serve as untouched evidence. The 27-row sensitivity drops these combinations and re-centers each remaining group before scoring. It cannot restore independence. The different group sizes also affect the difficulty of a first-choice match. No inferential significance is claimed.

[Notebook 30](lineage-prediction.md) asked a different question about three labels in a different donor cohort. Scores from the two experiments should not be subtracted. The current study used uninfected cultures and provides no validation on disease data or clinical outcomes.

## Design and controls

- **31** compares cached mean-pooled description kernels from layers 14, 28, 38 and 42 using the same centered ridge rule. The layer-42 gain was highest among these four. Agreement between the two training donors determines a scale between 0.050 and 0.108. A diagnostic optimal multiplier uses validation responses and is excluded from every prediction.
- **32** compares two fresh NF4 adapters with frozen and circularly shifted controls. Rank two on the final attention output updates 13,312 scalars. Rank eight updates 327,680 scalars across the query and output projections of blocks 38–41, numbered from zero. The pinned model reuses values here, so no local value projection was adapted. The change combines rank, depth and placement. It cannot isolate their separate effects.
- Both architectures use one seed, 2301 plus the fold index, a scale of two for each low-rank update, dropout 0.10, AdamW at 0.0001, 64 updates and the earlier cross-donor leave-one-condition-out objective. One training control rotates condition assignments before fitting. Both predictions use the aligned outcome rows at inference. The wider model decreased normalized training loss by 0.000987 on average, versus 0.000961 with shifted labels. Lower training loss alone is a poor reason to enlarge it again.
- **33** learns four expression axes by PCA on the training donors' centered condition means. Ridge predicts coordinates in that basis from frozen descriptions. A closed-form linear decoder maps them back into gene space. The compact calculation is equivalent to fitting this decoder explicitly, as checked against an SVD. This experiment did not train a neural generative decoder.
- **34** fits graph ridge first and uses the frozen kernel to predict its training residuals. The sum is scaled once. This improved on the graph alone on 38 rows but trailed frozen layer 42. Its advantage reversed on the restricted comparison. The best of 48 exploratory CPU configurations by worst-case gain was the rank-four layer-42 decoder at penalty 0.5, with +0.007628% pooled gain. This reuses development scores and is not a new test.
- **35** is a retrospective readiness review. It checks gains over the named references in both panels, positive gain over zero after each donor omission, and positive gain over zero in at least three folds. Only the wider adapter passed. No independent cohort was scored. A confirmation run needs previously unexamined donor and condition data with compatible measurements. Fix the architecture, preprocessing and endpoint before accessing those outcomes. Report continuous error and ranking separately. If the goal is ranking, the current result alone does not justify replacing the simpler model.

## Reproducibility

The four splits use condition index modulo four in the verified 19-label order. Fold f trains on donors f and (f + 1) modulo four, then scores the other two. For each validation donor, center the predicted and measured vectors across held conditions. Sum squared errors over all coordinates before taking the square root. Donor omission removes validation rows only. Omitted donors may still supply training outcomes in other folds.

One hosted L4 finished all 16 fits. Peak allocated GPU memory during fits reached 11.92 GiB. Cached and full passes agreed exactly. Each earlier checkpoint matched the final report prefix. The final archive has SHA-256 `6f6edb350eec9994d16ca76e610014e1cf40057f8db5f4389b33f92b42ea95df`. Adapter weights were temporary. The export contains readouts, run settings and training checks. There is no deployable checkpoint.

The CPU summary cache stores inner products divided by the number of genes and gene means, together with the five kernels. Correlations subtract the outer product of the gene means. We independently checked the compact RMSE gains and first-choice counts against direct gene-space calculations for all 15 models in both panels.

1. To inspect the results, point `report_dir` in any CPU notebook at the extracted report directory. Read `summary.csv`, `without_prior_assignments.csv`, `donor_folds.csv`, `review.csv` and `training.csv`. The plot shows both groupings of the same scores.
2. For a fresh CPU replay use `day7_aggregate_inputs.npz` and `layers_396683a8936926cc2e09_15.zip` from the earlier notebooks. Use `gpu_report` for the downloaded `CellGemma_32_report.zip`. A replay from these files needs no GPU. Run `python -m unittest discover -s tests -p "test_development_suite.py"` for offline checks.
3. To regenerate the GPU readouts, [open Notebook 32 on Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/32_adapter_capacity.ipynb) in a clean hosted runtime. Running this notebook spends compute units. No Drive mount or Hub credentials are needed.
4. For the separate lightweight search follow the [Ubuntu instructions](ubuntu-research.md). The full offline search takes 48 trials. The optional Codex planner is limited to 12 attempted calls per output directory and can choose only from an enumerated set.
