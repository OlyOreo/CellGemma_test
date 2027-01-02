# 24 · Measuring adapter learning on a hosted A100

[Open Notebook 24](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/24_qlora_diagnostics.ipynb) · [Notebook source](../notebooks/24_qlora_diagnostics.ipynb) · [Implementation](../brain_profiles/qlora_diagnostics.py) · [Pilot design](qlora-pilot.md)

## Run once

1. Read the notebook and use a fresh **Google-hosted Colab A100**. The earlier 80 GB A100 is suitable. Confirm the connection is hosted. Keep Drive disconnected. The notebook needs no account secrets or custom Hub code.
2. Click **Run all**. Select the original `day7_aggregate_inputs.npz` when prompted. Only the verified, uninfected public day-7 aggregate is accepted. No Notebook 23 output file is required.
3. Wait for both precision runs to finish. The session downloads `CellGemma_24_report.zip` before plotting. If the browser blocks the download, repeat section 7 alone. The report contains JSON settings, individual fitting curves and aggregate summaries. It excludes input profiles and all tensors.
4. Check the report is saved before choosing **Runtime → Disconnect and delete runtime**. The VM holds all temporary files. A disconnect can lose the run. The diagnostic produces no deployable model.

The resource check requests 28 GiB free as a conservative allowance for the BF16 pass. Actual peak usage and elapsed time for each precision are recorded in the report. A fresh GPU run is required to measure these. The two copies of the backbone are loaded sequentially from one verified download.

## Why run this comparison?

In the initial Notebook 23 run, all twelve fits reverted to the initial frozen model after just two updates. Observing nonzero gradients did not establish a meaningful change in predictions. This experiment separates four questions.

| Question | Evidence in the report |
| --- | --- |
| Did the optimizer make an update? | Gradient norm, clipping count, movement of both factors and norm of the effective update |
| Did the output representation change? | Relative norm of the change in pooled training representations and fraction of changed entries |
| Did the fitting objective improve? | Training RMSE ratio with dropout disabled, recorded at ten fixed steps |
| Did validation improve? | Validation RMSE relative to the same precision's frozen model and a zero-deviation predictor |

## Controls and measurement

Use the archived day-7 panel, the same four donor and condition splits, seeds 2301 and 2302, and the original final attention output projection. Keep the rank at 2, alpha at 4, adapter dropout at 0.10, learning rate at 0.0001, weight decay at 0.01 and gradient norm cap at 0.5. There are 13,312 trainable parameters. Neither the language head nor the numeric expression decoder is trained. The task is to predict within-donor expression deviations from condition descriptions through a fixed ridge rule.

Compare a double-quantized NF4 base with BF16 computation against the same unquantized BF16 checkpoint. Both use FP32 adapter parameters. For each precision, fit each fold and seed with matched training labels and with a one-position circular shift across training conditions. This makes **32 fits of 64 full training updates**. Reinitialize both the optimizer and adapter for each fit. Only the fitting labels change in the shifted run. The validation readout always uses the original paired training profiles. This changes how the shifted control is scored compared with Notebook 23. Its step-zero predictions must now agree with the matched run.

Record steps 0, 1, 2, 4, 8, 16, 24, 32, 48 and 64. The diagnostic follows each curve to the preselected endpoint of 64. The pilot margin of 0.0001 is retained only as a fold count. Validation never determines when training stops or which state to save. A large generalization gap is a reason to stop further development of that configuration. Avoid picking a favorable checkpoint retrospectively.

Two donors and 10–12 conditions supply the training objective in each fold. A separate donor and five or six unseen conditions supply validation. No outer test measurements enter the calculation for that fold. Labels and donors rotate between folds, so these are dependent development estimates. Earlier CPU exploration and Notebook 23 have already used these day-7 data. The separate study's 36 reserved conditions remain outside this notebook.

## Runtime checks

The self-contained notebook embeds the shared definitions from Notebook 23 and the new diagnostic implementation. It reuses the hosted runtime checks, disables remote model code, and allows only the original four JSON and three Safetensors files. It checks the shard digests against both the pinned Hub metadata and the previous run before loading either model. These checks reduce exposure. They cannot guarantee runtime isolation or the integrity of every software dependency.

The only trainable module is in the last transformer block. For each split the notebook saves the inputs to that block in GPU memory, including the shared attention keys and values. It calls the original block and final normalization, then pools the description tokens. Replaying these inputs avoids rerunning the preceding 41 frozen blocks on every update. It verifies the pooled outputs against full forward passes at initialization and at the end of every fit, separately for training and validation. A mismatch halts the comparison.

## Interpretation

The fixed endpoint table reports the average percentage training gain across folds and the pooled percentage validation gain relative to each run's own step zero. Validation pooling weights each of the 22 conditions equally. Positive values indicate lower RMSE. The validation RMSE itself is needed to compare different base precisions. A larger relative gain can still leave a model with larger absolute error.

* Near-zero change in the effective update and representations suggests limited optimization progress.
* Measurable weight movement with very little representation change suggests weak sensitivity of the readout. Compare the two precision runs.
* Falling training error with flat or worsening validation error suggests overfitting or poor transfer.
* Similar gains under shifted assignments weaken evidence for condition-specific learning. The two seeds are repeat checks, and a single shift is a diagnostic without a permutation p-value.
* Consistent validation gains over the frozen and zero baselines across folds and both seeds merit independent replication. The experiment alone cannot establish a clinical effect or a general advantage for one precision.
