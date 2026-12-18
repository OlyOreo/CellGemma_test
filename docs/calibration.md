# Calibrating response magnitudes on training data

[Notebook 08](../notebooks/08_statistical_calibration.ipynb) investigates whether the frozen representation adds useful variation beyond a calibrated average response. The motivation comes from the [07B magnitude comparison](representation-checks.md). The same 28 validation targets have informed earlier decisions. The results are exploratory even though the numerical coefficients use training data alone.

## Inputs and study boundary

Use the Drive containing the original [05 audit](../notebooks/05_supervised_data_audit.ipynb), its cached inputs and the [07 frozen vectors and report](frozen-probe.md). The default source folder is `20261212T192544964165Z`, the one recorded in 07B. RUN_ID also accepts a different completed 07 timestamp. The cached batch order, checkpoint, digests and roles must agree with the locked plan. No GPU model or 07B predictions are loaded. The public reference JSON files may download again.

The analysis uses only GSE152988 development rows. It keeps all four batches of each target in the same role. It uses the existing normalized group expressions and the fixed scoring panel, which removes the measured genes corresponding to training and validation target names. The final 36 holdouts and the external study remain unscored. The shared preprocessing and lack of verified independent donors limit generalization.

## Why use two weights?

For each batch, let M be the mean measured change over fitting targets. Let D be a model's predicted departure from M. We calibrate predictions as

```
prediction = a × M + b × D
```

All coefficients are constrained to [0, 1]. First choose a to minimize mean per-case RMSE with b set to zero. Keep a fixed across all calibrated models. Then choose separate values of b for text ridge and frozen ridge using the same objective. This separates how much to trust the average response from whether the model adds target information. There are three fitted numbers in total. The unscaled benchmarks remain available. The ridge penalty, feature encoders and checkpoint remain fixed.

The one-dimensional bounded search includes both endpoints. If the objective is flat to numerical tolerance, zero is preferred. A zero b means the predictor equals the calibrated mean. A zero a and a zero b together mean no change. The procedure permits shrinkage only and does not estimate sign reversals or amplification.

## Training and controls

1. Sort the 112 training names by the hash of a fixed prefix and the name. Divide them into four balanced folds. Each training target receives predictions from the other 84 targets. All four batch outcomes travel together.
2. Fit the TF-IDF vocabulary and IDF within the fitting fold. Center the cached vectors using the fitting fold only. Recompute both ridge systems. The fold being scored supplies descriptions as inputs and outcomes only for computing the loss.
3. Reconstruct the original training controls for each batch. Verify their pooled expression. Only those cells enter the inner control splits. In each of eight seeded splits, give equal-sized disjoint halves to fitting and scoring, omitting one cell when needed. Swap roles to give 16 rotations. The original validation controls stay separate.
4. For each target, batch and rotation compute the gene-average dot products among the observed change Y, the mean M and the departure D. The common fitting control cancels when forming D. For every candidate coefficient pair, the case loss is the square root of
   `mean(Y²) + a² mean(M²) + b² mean(D²) − 2a mean(YM) − 2b mean(YD) + 2ab mean(MD)`.
   Average those case losses with equal weight. The control rotations share cells and do not add independent replicates.
5. Fit the three weights across all training folds and rotations. Save them in the manifest and coefficient table before validation scoring. The sensitivity table repeats this calculation per control split with both directions. It does not select a split. Inner error describes the calibration fit and is optimistic as an estimate of performance on new data.

The inner halves are smaller than the final control groups. Extra sampling noise and smaller fitting folds may favor stronger shrinkage. Results are specific to this measurement setup.

## Reading the validation report

Refit both ridge systems with all 112 training targets and the original disjoint controls. Reproduce the four unscaled notebook 07 scores for every case. Then apply the saved coefficients to the 28 validation targets.

- **Primary contrast** compares scaled_frozen with scaled_mean. A positive gain means lower RMSE for the calibrated frozen prediction. Compare it with no change and scaled_text as well. Improvement over uncalibrated frozen ridge alone can come from shrinking noisy predictions.
- **Paired intervals** resample whole validation targets with replacement 10,000 times. The four batches for each target stay together. The limits condition on the fitted weights, model and controls. Wins, ties and losses compare mean errors per target with a tolerance of 1e-12.
- **Assignment** compares each calibrated model's validation RMSE with 10,000 random assignments of its predictions to targets, using the same permutation across batches. Positive advantage favors correct assignment. The lower-tail Monte Carlo fraction includes ties and a plus-one correction. If there is no target variation, every assignment ties and the tail fraction is one. The test assumes exchangeability and does not establish clinical utility.
- **Batch results** describe consistency across the four groups. They share the same validation targets.

The timestamped output folder includes `review.txt`, the manifest, training fold hashes, control counts, sensitivity estimates, replay and validation tables. The review contains aggregate summaries only. Earlier reports and caches remain in place.
