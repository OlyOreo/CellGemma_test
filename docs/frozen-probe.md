# Frozen description representations

[Notebook 07](../notebooks/07_frozen_representations.ipynb) tests whether frozen CellGemma features improve the supervised description baseline on public GSE152988 neuronal measurements. The study, targets, normalized changes and code for scoring come from [06](supervised-baselines.md). The [06B control analysis](reliability.md) motivated the exclusive use of disjoint controls for this comparison.

## Run

Use a new Colab BF16 GPU runtime with the Google Drive that contains the locked 05 audit. An A100 with 40 GB is the intended first-run setup. Keep the batch size at eight to start. The optional Colab secret `HF_TOKEN` must have notebook access to be available to the Hugging Face client. The notebook never prints or saves the token.

The first run verifies the original plan, study and HGNC fingerprints, checks benchmark history and rebuilds the earlier six masked RMSE values. If the original 06 report is present, a mismatch stops the run before loading weights. When the report is absent the run records this and uses the reconstructed scores. Only one public study is loaded. The extraction input contains 112 training and 28 validation descriptions in the order used for the regression. The 36 holdout targets and external study stay outside the evaluation.

## Fixed comparison

The [pinned checkpoint](https://huggingface.co/google/cellgemma-e4b/tree/6212145e0131d3744171739ea5232afc6aaa7c76) receives the stripped KG description for each target and a beginning-of-sequence token. Each input uses the same source text as TF-IDF. The model sees no expression vectors, target outcomes, cell-line prompts or appended gene names. This tests description encoding only. It cannot establish how well a cell-conditioned generative prompt works.

The code calls the frozen backbone in BF16 inference mode, passes an attention mask and disables KV caching. It pools the final hidden states of the description tokens in FP32, excluding beginning and padding positions. No token generation or expression decoder is involved. The feature matrix is centered using the training mean, then each row is divided by its Euclidean norm. The training-centered matrix must have nonzero row lengths. The same linear ridge implementation and penalty of 1 are used for word counts and frozen features. No validation outcome selects a layer, pooling strategy or penalty.

The measured response is a normalized change in each batch, with separate groups of controls for training and validation. The common scoring panel excludes all measured training and validation target genes. The three reference rows in section 4 correspond to the original split-control, masked-gene comparison. No model weights are updated beyond fitting the separate ridge regressions.

## Read the evidence

The primary contrast is the frozen row's **gain_text**, calculated as TF-IDF RMSE minus frozen RMSE. Positive values favor frozen vectors. Report the paired 95% interval from 10,000 resamples of the 28 validation targets, keeping each target's four batch scores together. Inspect gains over the generic training mean and zero change separately. A reduction relative to the weaker text model alone is insufficient to establish useful prediction. The interval conditions on the fixed training data and control groups.

Signed top-100 and top-200 tests follow 06. As a secondary diagnostic, center the predicted and observed changes separately across validation targets per batch after fitting. For each predicted and observed target pair, average its Pearson correlation over the four batches. Compare the correct pairs to other pairs, and report average best-match accuracy in both directions with fractional credit for ties. A zero-variance prediction leaves this diagnostic undefined. The null uses 10,000 random target assignments with one mapping shared across all four batches. The reported tail fraction includes a plus-one correction. This centered diagnostic uses validation outcomes to describe relative differences and never changes the fitted predictors.

Repeated inspection of these validation targets, shared controls within a split, limited measurement reliability and unverified donor independence limit interpretation. These analyses are exploratory. They establish neither transfer to new donors or disease states nor treatment efficacy.

## Resuming and reports

Each completed batch is written under `brain_reference/supervised/frozen_cache/`. Cache identity includes the plan, model ID, revision, encoding method, precision, Torch, Transformers and Tokenizers versions, and ordered target-description pairs. Cache files contain numeric vectors, lengths, checksums and extraction metadata. A damaged batch is recomputed. Reusing the same settings and package versions maximizes cache hits. If memory runs out, use a fresh runtime and a smaller batch size. Regrouping descriptions can require new extraction.

Each run writes a timestamped folder under `brain_reference/supervised/frozen_probe/`. The manifest records the environment, status, split and output hashes. The extraction log records source device and cache reuse. The aggregate `review.txt` is sufficient for discussion. The case CSV stays in Drive. No raw cell records, per-gene predictions or fitted weights are included in the report.
