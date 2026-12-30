# 30 · Can CellGemma predict the differences that reproduced across donors?

[CPU notebook](../notebooks/30_lineage_prediction.ipynb) · [Hosted QLoRA notebook](../notebooks/30b_qlora_transfer.ipynb) · [Scoring code](../brain_profiles/lineage_prediction.py) · [Tests](../tests/test_lineage_prediction.py)

**Graph regression gave the best predictions, but even its absolute advantage was small.** The fixed QLoRA adapter lowered error relative to its frozen NF4 base in each of five new donors. The two models both placed the correct label first in only 3 of 15 comparisons. The graph model did so in 11. For comparison, [Notebook 29](lineage-replication.md) used the actual measured responses in the original donors and got 15 of 15. That result describes reproducibility when the correct target response is already known.

## Primary results

| Model | Pooled RMSE | Gain vs zero | Matched r | Gap | First choices | Ties or better |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero deviation | 0.033385296 | +0.000000% | — | — | — | — |
| Graph regression | 0.033381991 | +0.009898% | +0.03449 | +0.05138 | 11/15 | 1/6 |
| Frozen BF16 | 0.033385803 | -0.001519% | -0.00556 | -0.00807 | 2/15 | 3/6 |
| Shifted frozen | 0.033382813 | +0.007439% | +0.00472 | +0.01013 | 8/15 | 4/6 |
| Frozen NF4 | 0.033385468 | -0.000516% | +0.00067 | +0.00169 | 3/15 | 4/6 |
| QLoRA, mean of both seeds | 0.033384973 | +0.000966% | +0.00483 | +0.00795 | 3/15 | 3/6 |
| Shifted QLoRA, mean of both seeds | 0.033385625 | -0.000985% | -0.00043 | -0.00002 | 3/15 | 4/6 |
| QLoRA, seed 2301 | 0.033384988 | +0.000922% | +0.00464 | +0.00767 | 3/15 | 3/6 |
| QLoRA, seed 2302 | 0.033384959 | +0.001010% | +0.00502 | +0.00822 | 3/15 | 3/6 |

The graph model improved RMSE over zero deviation in all five donors. QLoRA did so in three. Removing L04 changed QLoRA's gain from +0.000966% to −0.000836%. The corresponding worst case for graph regression after dropping any donor was +0.008440%. Both methods predicted very small differences. The amplitude of the graph predictions was 0.282% of the observed RMS across donors, and QLoRA reached 0.329%. These ratios include noise in the measured profiles.

QLoRA reduced pooled RMSE by 0.001482% relative to frozen NF4 and by 0.001951% relative to shifted QLoRA. Its RMSE was 0.008933% higher than graph regression. Graph regression also beat QLoRA on all three alternative measurement panels. The measured replication gap was +0.792. The predictive gaps were +0.051 for graph regression and +0.008 for QLoRA.

**Decision.** Keep graph regression as the baseline. A larger adapter search on these three labels would risk tuning to the benchmark. Before another GPU experiment, use the original training donors to test whether the regression scale or the representation limits performance. Reserve a separate set of conditions for confirmation. These results do not establish treatment efficacy or performance in infected tissue.

## Run verification

One hosted NVIDIA L4 completed all 24 fits on 30 December 2026. Each of five partial archives agreed with the corresponding prefix of the final export. Full evaluation and cached replay agreed exactly in all fits. Training loss fell in every fit, including the 12 shifted controls. The mean decrease in normalized loss was 0.000144 for the aligned fits and 0.000122 for the shifted fits. Training progress alone therefore supplies weak evidence for generalization.

The final GPU export has SHA-256 `80413446247bac61607ce7b724871ebaf4044603abb0ea86623469f549ef612c`. The CPU replay reproduced all four measurement panels from the raw matrix exactly.

## What the models could see

This is a retrospective, within-study benchmark of relative responses in uninfected day-7 inhibitory neurons. The original four donors contribute two captures each. Only 19 condition profiles per donor enter the fits. We removed ARX, NR2E1 and SOX2 together from all training responses and used their descriptions to compute the three query readouts. The original archive includes their measurements, and Notebook 29 already reported their replication. Neither those measurements nor any lineage outcomes enter the weight estimates, calibration or model selection here. No claim is made about the base model's pretraining exposure.

The external measurements follow [Notebook 29](lineage-replication.md). Average normalized expression within each clean clone, weight clones equally, then center the three target profiles within each capture. Subtracting the same non-targeting profile from each label cancels in this contrast. Average both captures per donor. The primary panel uses five new donors and 38,549 genes after excluding all 44 directly targeted symbols. Three sensitivities use the same clean cells weighted individually, all cells in those five donors, and all cells in the six eligible donors. They overlap and do not provide three independent replications.

Each model predicts a single profile per target. It receives no information about the new donor's expression. These predictions test transfer of a common pattern across donors. They cannot predict individual donor variation or a shared shift of all three labels. The earlier outer evaluation stays separate.

## Fixed comparison

- **Zero** assigns every label the same effect. On this centered scale the prediction is zero. Pearson correlation is undefined.
- **Graph** uses the cosine similarity of the sets of functional neighbors in the supplied descriptions. The three queries share neighbors with 0, 6 and 11 training conditions, respectively. Centering a query against the training set and then against the three predictions allows a nonzero ARX contrast even without a direct match.
- **Frozen BF16** uses the cached final-layer mean-pooled CellGemma description kernel. **Shifted frozen** circularly shifts its training outcomes by one label before applying the readout.
- **Frozen NF4** uses the same quantized base and descriptions as the adapters with zero update. This isolates the effect of tuning at fixed precision.
- **QLoRA** updates only the rank-two adapter on the final attention output projection. Each donor pair and seed starts from a fresh zero-output adapter. The 64 training steps use a cross-donor leave-one-condition-out loss over the other 19 conditions. The paired negative control shifts the training labels by one before fitting the adapter and uses the same aligned outcomes at prediction. This differs from the shifted frozen diagnostic. With two seeds, six pairs and two label assignments the design requires 24 completed fits. Seeds are averaged with equal weight, with both also reported individually.

Each regression uses a cosine kernel centered on the 19 training representations, renormalized to unit length, with unit ridge penalty and a zero-sum row of weights. Each of six original donor pairs has its own fixed shrinkage factor. For the two donors' condition-centered training matrices A and B this is twice their inner product divided by their summed squared norms, clipped to [0, 1]. Here the scales range from 0.060 to 0.101. Multiply the readout by the pair's mean training profiles and scale, then average over all pairs. Subtract the mean over the three predictions before scoring. The six overlapping pairs are not six independent trials.

## Reading the report

RMSE pools squared errors over donors, labels and genes before taking the square root. Percentage gain equals 100 times one minus model RMSE divided by reference RMSE. Positive values favor the model. Amplitude is predicted RMS divided by observed RMS. The gap is the mean across all donor–target rows of the assigned Pearson correlation minus the mean of the other two correlations. A first choice requires a strictly larger assigned correlation. Assignment ranks permute the three labels together across all donors, so the finest possible fraction is 1/6. These 15 rows share labels, donors and the same predictions.

The training-label rotation audit was added after the CPU comparison. It repeats each CPU model across all 19 circular shifts including the correct alignment. The graph's correct alignment ranked first for error and gap, but one wrong rotation yielded 12 first choices. For frozen BF16, 9 of 19 alignments tied or beat the correct RMSE gain and 13 of 19 tied or beat its gap. The rotations describe sensitivity to the training labels. They do not yield calibrated significance tests.

## Replay

1. For a quick review, extract the report ZIP and set `report_dir` in [Notebook 30](../notebooks/30_lineage_prediction.ipynb) to the folder containing `summary.csv` and `manifest.json`.
2. For a full CPU replay use the [Notebook 29 source files](lineage-replication.md) and add `layers_396683a8936926cc2e09_15.zip` to the same folder as `day7_aggregate_inputs.npz`. Leave `report_dir` empty. The model itself is never downloaded by the CPU notebook.
3. For the adapter comparison, supply `gpu_report` pointing to `CellGemma_30_report.zip`. To regenerate it, use [Notebook 30b](../notebooks/30b_qlora_transfer.ipynb) on a fresh hosted Colab L4 with 20 GiB free or A100 with 28 GiB free. This consumes compute units. Do not mount Drive or supply Hub credentials. Upload only the verified Notebook 18 aggregate. The notebook checks the seven pinned files, disables remote model code and exports small regression matrices with metadata. These matrices are sufficient for CPU replay. They are not a trained checkpoint.
4. Run `python -m unittest discover -s tests -p "test_lineage_prediction.py"` for the offline tests. New reports go to a fresh directory under `brain_reference/supervised/prediction30`.
