# 23 · A hosted QLoRA pilot

[Open in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/23_qlora_pilot.ipynb) · [Notebook source](../notebooks/23_qlora_pilot.ipynb) · [Implementation](../brain_profiles/qlora_pilot.py) · [Prior CPU comparisons](nested-readout.md)

## Run on a Google-hosted GPU

1. Read the notebook. Start a fresh **Google-hosted** Colab runtime and choose an A100 with 40 GB or more. Avoid the local runtime option. Keep Drive disconnected and deny access to secrets.
2. Choose **Run all**. Upload only the original `day7_aggregate_inputs.npz` from Notebook 18. The notebook checks the exact SHA-256. Use the original archive if you get a hash mismatch. No individual patient records or restricted data belong here.
3. Let the notebook finish. It downloads `CellGemma_23_report.zip` containing settings, learning curves and aggregate scores in JSON. The last cell can be rerun to retry a blocked download. Avoid rerunning the training cell on the same session.
4. After saving the report, choose **Runtime → Disconnect and delete runtime**. All temporary files including any selected fold adapters disappear. The pilot produces no deployment checkpoint. A disconnect before completion can lose the run.

## Execution and trust

The self-contained notebook has runtime checks before installation, upload, model access and training. They check ordinary hosted Colab markers and reject common local configurations, mounted Drive and common Hub credential variables. These checks are safeguards against mistakes. They cannot authenticate the computer or guarantee perfect isolation. Verify the runtime selection in the Colab UI. See [Colab's local runtime guidance](https://research.google.com/colaboratory/local-runtimes.html).

The notebook installs version-pinned direct dependencies from PyPI using wheels. It uses Colab's PyTorch and has no clone, external notebook import, Hub login, Drive mount or tracking service. Transitive dependencies and the hosted runtime can change. Stop on unexpected requests to enter credentials, grant permissions, run custom code or bypass verification.

The only checkpoint is [google/cellgemma-e4b at the pinned revision](https://huggingface.co/google/cellgemma-e4b/tree/6212145e0131d3744171739ea5232afc6aaa7c76). The loader allows four specific JSON files and three Safetensors weight shards. It checks committed JSON digests, the weight map, resolved revision and each shard against LFS SHA-256 metadata for that revision. This detects mismatches and corruption. The shard metadata comes from the same provider. The model and tokenizer use local verified files inside the remote VM with `trust_remote_code=False`. Weight loading requires `use_safetensors=True`. The [Safetensors format](https://huggingface.co/docs/safetensors/index) avoids pickle deserialization. These precautions reduce risk without eliminating software supply-chain risk.

## What is being fitted

This experiment studies uninfected neuronal cultures in the public day-7 screen. It tests whether adapting the final attention output improves prediction of a held-out condition's expression deviation from a training-condition mean. It does not train the original language-generation objective or the numeric expression decoder. No infected sample or reserved GSE152988 outcome is scored.

Quantize eligible linear layers on the remote GPU using [NF4, double quantization and BF16 computation](https://huggingface.co/docs/peft/developer_guides/quantization). Freeze the entire base. Attach two FP32 low-rank matrices to the output projection in block 42. The residual is `(alpha/rank) * up(down(dropout(x)))`. The up matrix starts at zero. Only those two matrices can receive updates. Their tensors use project-specific keys, not a PEFT package. The run checks the quantization state, gradient norm and first update.

| Choice | Fixed setting |
| --- | --- |
| Rank and alpha | 2 and 4 |
| Adapter dropout | 0.10 |
| Optimizer | AdamW with learning rate 0.0001 and weight decay 0.01 |
| Gradient norm cap | 0.5 |
| Inputs | Full reference descriptions, BOS and padding excluded from mean pooling |
| Readout | Unit-centered cosine ridge with penalty 1 and training-only scale |
| Updates per split and seed | Up to 6 full training objectives, encoding two descriptions at a time |
| Stop rule | Keep the frozen model unless validation RMSE relative to zero improves by more than 0.0001. Stop after two consecutive misses. |

These are conservative pilot choices. They do not guarantee that overfitting will be avoided.

## Evaluation

Average the two capture batches for each of four donors. Partition 22 conditions into four deterministic groups without using their outcomes. Rotate donors and groups together. Each fold trains on two donors and 10–12 conditions. Validation and test each use their own donor and five or six separate conditions. This design scores each condition once across the four outer folds. It does not produce 88 independent observations. Prior CPU exploration used these data, so this remains a development experiment.

Within the two training donors, predict each training condition from the others across donors in both directions. Differentiate through the fixed ridge equation. Scale by a training-only cross-donor coefficient. Minimize the resulting squared error divided by the zero-deviation error. For validation and final scoring, form the deviation relative to the mean of the training conditions measured in the same held donor. That donor contributes to scoring only. Its measurements never enter predictions.

Fit seeds 2301 and 2302 plus a deliberately shifted mapping of training conditions as a negative control. Reset the adapter and optimizer between fits. Select each checkpoint using validation alone. All selections are written before any outer scores. Report each seed separately and pool errors by condition. A single shifted mapping is a diagnostic and supplies no permutation p-value.

## Reading the report

* Check that the settings list the expected checkpoint and only the two small adapter matrices are trainable.
* Check training and validation together. A lower training ratio with worsening validation suggests overfitting. Step zero retains the frozen baseline.
* Read both percentage columns. Positive values indicate lower pooled RMSE relative to zero deviation or the same quantized frozen model. A useful follow-up requires consistent improvement across seeds and folds beyond the shifted control. Equal or negative results are reasons to pause.
* Do not select a winning seed on the final scores or repeatedly tune against these four folds. Seek replication with more independently measured conditions and donors before treating gains as evidence of transfer. The 36 reserved outcomes stay locked.
