# 27 · Generalization across day-7 donors

[Notebook](../notebooks/27_generalization_audit.ipynb) · [CPU module](../brain_profiles/generalization_audit.py) · [Tests](../tests/test_generalization_audit.py) · [Experiment 26](donor-rotation.md)

The question is whether the step-64 adapter improves on the frozen model across validation donors, precision settings and random seeds. This retrospective audit reuses the existing uninfected developmental cultures. It cannot establish performance in disease or identify treatments.

## Replay

Run the notebook from a local checkout of this branch with the numerical dependencies for Notebooks 21–25, IPython and Matplotlib. Set `folder` to the directory with the original `day7_aggregate_inputs.npz`, `layers_396683a8936926cc2e09_15.zip` and UCSC `meta.tsv`. The default is Downloads. The downloaded `CellGemma_26_report.zip` may be elsewhere by setting `report_file`. The analysis requires no accelerator, Hub access or model weights.

The audit checks the three source digests, the model and split manifest, and the 96 curves. It rebuilds all three report tables and checks every row against the archived CSVs before retaining step 64. It checks the zero errors independently against the original expression aggregate. It accepts reports from different devices when the experimental settings match. The output includes the GPU name reported in the archive. It does not attest where the source run executed.

## Comparisons

Each of the 22 conditions is evaluated in three validation donors. Each development split uses two donors for fitting and the third for validation. One donor and a disjoint condition group stay excluded within each fold. The 66 observations per mode and seed are correlated. Repeated measurements, genes and seeds do not supply independent donor replication. Omission analyses remove validation scores only. A donor omitted from scoring may still contribute to fitting in another split.

The primary gain is `100 × (1 − sqrt(sum(matched MSE) / sum(frozen MSE)))`. Positive values indicate a reduction in pooled RMSE. Pair each adapter with its recorded frozen start at the same precision. The shifted control uses one fixed circular shift. The zero baseline predicts the validation donor's mean over the training conditions. The archived BF16 kernel replay can differ numerically from the recorded frozen model. Compare each with the same zero reference.

The statistical baselines use the functional annotation graph from the aggregate. The first uses penalty-one ridge with training weights centered to sum to zero. The second uses the centered, unit-length kernel from Notebook 25's readout applied to the graph. Both use the two training donors to set the calibration scale. The graph stack adapts Notebook 22's nonnegative combination of penalties 0.1, 1 and 10 to the current splits. Each training donor predicts the other with the query condition withheld. The inner predictions determine the mixture coefficients. Unused weight predicts zero. No outer labels enter calibration or selection. Scores from different split designs should not be compared directly.

## Measurement checks

For each held donor, subtract the same capture's mean over training conditions from its validation profile. For deviations a and b across the two captures, compute the mean squared magnitude of (a+b)/2 as energy E and of (a−b)/2 as disagreement D. Report (sum E − sum D)/(sum E + sum D). Compare each donor with the two other validators for those same conditions. This is a descriptive agreement coefficient. Low agreement can reflect technical noise, biology or both.

The cell-count sensitivity uses weights proportional to the inverse of the expected variance of the two-capture average under independent cells with constant variance. For each capture sum 1/n for the query and the sum of training-condition reciprocal counts divided by the squared number of training conditions. The weight is four divided by the sum of those two capture variances. Common controls cancel in the within-capture difference. This is a measurement model for sensitivity only. It does not correct for donor or batch confounding.

Two other summaries take the mean of the 12 fold-by-donor percentage gains or divide each pair's squared errors by its own frozen error before pooling. These summarize different questions. Preserve the original pooled estimate and report the alternatives alongside it. Donor 3, fold 1 and the alternative weights were investigated after reviewing the report.

## Files and interpretation

The timestamped output under `brain_reference/supervised/audit27` contains the following.

| File | Contents |
| --- | --- |
| endpoint.csv | All four runs and their sensitivity summaries |
| quality.csv | Counts, agreement, peer comparison and error shares |
| rotation.csv | The 12 arrangements per run and score omissions |
| baselines.csv | Model comparisons with all donors, single donors and single omissions |
| condition_detail.csv | Condition-specific gains, wins and omissions |
| consistency.csv | Agreement across seeds, precisions and donors |
| validation_pairs.csv | Aligned endpoint errors, support, graph coefficients and measurement checks |
| run.json | Input hashes, versions and scope |
| sensitivity.png | Comparison of six ways to summarize adapter gains |

A large change under omission is evidence of sensitivity. It does not identify a cause or justify removing a donor. Treat any individual condition pattern as exploratory. Keep the current test set closed when considering new methods.
