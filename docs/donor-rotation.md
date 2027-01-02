# 26 · Does the adapter improve prediction across donors?

[Open Notebook 26 in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/26_donor_rotation.ipynb) · [Review source](../notebooks/26_donor_rotation.ipynb) · [Analysis code](../brain_profiles/donor_rotation.py) · [Notebook 25](validation-sensitivity.md)

The earlier BF16 result changed sign when fold 1 was excluded. Notebook 24 saved totals per fold and paired each validation group with one donor. This experiment measures how stable the result is to the donor assignment and identifies the individual validation errors behind each total. All data come from the same four previously reviewed donors in the uninfected day-7 culture dataset.

## Run in hosted Colab

1. Select a **fresh Google-hosted A100**. A 40 GB A100 is suitable for the planned comparison. The notebook checks for 28 GiB free. Leave Drive disconnected and keep credentials out of the session. Use the hosted runtime, even if a local machine has CUDA.
2. Review the self-contained cells and choose **Runtime → Run all**. Select only the original `day7_aggregate_inputs.npz` from Notebook 18. The notebook checks its SHA-256 and layout, then checks all 12 calibration values before downloading weights. It requires no earlier adapter, results ZIP or Hugging Face token.
3. Section 6 runs 96 fits. Each completed fit is written atomically to the temporary VM. If interrupted, rerun Section 6 with the same VM, temporary folder and session variables. Already completed fits with matching settings are validated and reused. An incomplete fit restarts. Losing the VM loses its files.
4. Section 7 checks the full grid, generates the report and requests the download. Repeat that section alone if needed. Confirm **CellGemma_26_report.zip** is saved before selecting **Runtime → Disconnect and delete runtime**. Section 8 displays the endpoint and trajectories.

The loader retains the [Notebook 24 checks](qlora-diagnostics.md). Both precisions use the same pinned revision of Google CellGemma E4B. Three safetensors shards and four configuration or tokenizer files are checked before use. Hub code execution is disabled. No Drive mounts, Hub writes, adapter files, raw expression profiles or credentials are required for the report. The hosted runtime checks are safeguards against common configuration errors. They cannot prove isolation.

## Fixed experiment

| Design choice | Value |
| --- | --- |
| Original folds | 0, 1, 2, 3 |
| Donor assignments per fold | Original validation donor and two alternative development donors |
| Base | NF4 QLoRA and BF16 LoRA, run sequentially |
| Adapter | Last attention output projection, rank 2, alpha 4, dropout 0.10, 13,312 trainable scalars |
| Optimization | AdamW, learning rate 0.0001, weight decay 0.01, gradient norm limit 0.5 |
| Seeds | 2301 and 2302, with the same fold offset as Notebook 24 |
| Mappings | Matched and a fixed one-position circular shift of training labels |
| Recorded steps | 0, 1, 2, 4, 8, 16, 24, 32, 48, 64 |
| Endpoint | Step 64, fixed before fitting |

The original four condition partitions remain fixed. In each fold one donor and one condition group stay excluded. For each of the three remaining donors in turn, use that donor for validation and the other two for fitting. The training and validation conditions never overlap within a split. The descriptions are identical across rotations of a fold, so cached inputs to the final transformer block can be reused. Every fit starts with a reset adapter and fresh optimizer. Replayed features are compared with the full backbone at initialization and after fitting.

Only the two fitting donors supply the calibration and training objective. Validation outcomes enter scoring only. The held validation donor supplies the centering reference from its training-condition measurements. The shifted arm deliberately breaks the training assignment while retaining the same validation task and original labels for the readout. A single fixed shift is a diagnostic control. It cannot provide a permutation p-value.

## Reading the report

- **settings.json** records the exact split plan, condition labels, model identity, file hashes, environment and hyperparameters. Split arrays, fold IDs and condition IDs are zero-based. Donors in the output tables and individual records are one-based.
- **curves.json** contains 96 complete fits with ten recorded steps each. Each point includes training diagnostics and the individual validation mean squared errors across the 38,549 scored genes. Their sum must reproduce the stored fold total.
- **paired_errors.csv** aligns the matched and shifted results, both frozen starts and the zero-deviation reference for the same observation. There are 2,640 rows from 22 conditions × 3 donor assignments × 2 precisions × 2 seeds × 10 steps.
- **comparisons.csv** reports gains and absolute RMSE for all, original and additional donor assignments at every checkpoint. At step 64 it also gives each fold, validation donor and fold–donor combination, single omissions of folds, donors and conditions, the joint SOX2 and ARX omission, and single omissions within fold 1.
- **endpoint.csv** has one row per precision and seed. The four win counts use 12 donor arrangements, four donor omissions, four fold omissions and 22 single condition omissions. A win requires strictly lower pooled RMSE than both the corresponding frozen model and the shifted model.
- **timings.json** records elapsed time, number of newly completed fits and peak allocated GPU memory for each completed precision pass. Interrupted partial passes are excluded from timing.

For a given comparison, sum the matched condition errors, divide by the summed reference errors on those same observations and take the square root. Subtract that ratio from one and multiply by 100. A positive percentage means the matched adapter reduced RMSE. Compare absolute RMSE when comparing precisions. The `shift_gain_frozen_pct` column uses the shifted arm as the numerator and its own frozen start as reference.

## Interpretation limits

Read the new rotations separately from the original assignments. Compare both seeds and both training mappings. Check especially whether excluding fold 1, SOX2 or the SOX2 and ARX pair reverses a gain. Small changes near zero require caution even if the sign agrees across many subsets. The fixed endpoint avoids choosing an attractive step retrospectively.

Omissions remove all relevant validation rows from the score. They leave the trained weights fixed. A donor omitted from scoring can still supply fitting measurements in another rotation. A donor rotation changes the fitting pair as well as the validation donor. Neither comparison isolates a causal donor effect. Conditions and donors recur across fits. Seeds, rotations and omissions are sensitivity checks on the same cohort, so the 96 fits do not represent 96 independent samples.

This experiment does not evaluate an outer test prediction, use the 36 reserved conditions in the other study, estimate efficacy or produce a deployable adapter. No ranks, targets or model settings are selected from validation performance.
