# 20 · Depth and order sensitivity

[Notebook 20](../notebooks/20_layer_audit.ipynb) reuses the [crossed evaluation](frozen-decoder.md) on public uninfected neuronal cultures. All experiments are exploratory. Earlier work on the same data motivated the contrasts. They cannot establish effectiveness in disease or on a new patient.

## GPU and CPU separation

The GPU workload uses frozen BF16 CellGemma E4B at revision `6212145e0131d3744171739ea5232afc6aaa7c76`. A single forward pass per input yields all 42 block representations. The last state uses the model's final normalization. The output preserves the cosine matrices for these tests, without raw text or cell-level records. It cannot recover every hidden vector or support model training.

The first archive holds 15 groups of 22 inputs. The 12 contextual groups correspond to four held donors and eight held donor-batch pairs. Source expression always comes from the other donors and excludes the test batch for the strict analysis. Plain descriptions and label-only texts receive BOS, which is excluded from pooling. The contextual comparison uses the same chat prompt as Notebook 18 and its last position or last 32 positions. The initial full run checked all 13 overlapping layer-42 groups against the live Notebook 18 arrays. The other groups reverse the fact order or use only the label.

For CPU evaluation, use Notebook 17's fixed ridge and training-only shrinkage. Compute per-condition squared errors by expanding the residual norm using donor-fold Gram products. Tests check equality with direct predictions. Score pooled RMSE across the same 88 primary and 176 sensitivity profiles as before. Gain is baseline RMSE minus model RMSE. Positive favors the model. Percentage gain divides by the no-change baseline. The all-layer average kernel applies uniform weights before fitting. Test each of seven average kernels with 10,000 shared descriptor permutations against the shrunken mean and correct the seven tests together by Holm. Individual layer comparisons are descriptive. Selecting the best layer in this table would reuse evaluation outcomes.

## Ordering controls

The first line is always fixed. Shuffle all remaining lines separately in each description for 64 runs, preserving the exact facts. A separate follow-up uses the fact that each graph text starts with a contiguous group of statements whose first symbol is the named condition. Remaining lines describe relations among other symbols. Compare the original, exchange of intact groups, shuffling only the first group, shuffling only the second and independently shuffling both groups. Reuse the same permutation of each group across variants within each of 16 draws. Check lengths with the actual tokenizer. All orders are repeated measurements of the same inputs. No permutation p-value for biological generalization is assigned to these draws.

The post hoc sensitivity table averages the 16 cosine matrices in each shuffled variant before fitting, and retains each single fixed order. It compares the five resulting kernels to the shrunken mean via the same 10,000 coupled reassignments with Holm correction across these five tests. This is distinct from the median over separately fitted orderings. The adjustment does not cover selection across previous experiments. Neither analysis gives an independent confirmation.

## Second development cohort

Use the checksum-locked Notebook 05 plan for GSE152988. Encode only the 28 previously examined validation labels. The 36 reserved outcomes stay closed. Check all 112 batch and condition cell counts against the plan. Normalize 4,667 cells individually over all released features, average log1p profiles by condition and capture lane, and omit direct study symbols before scoring. The secondary analysis uses 33,357 features. Lanes need not correspond to different donors.

Within each study average the symmetrized expression inner products over all six distinct replicate pairs. Remove the diagonal, U-center the off-diagonal entries and compute normalized Frobenius similarity with each centered descriptor matrix. Common additive expression profiles within one replicate cancel in this statistic. It measures agreement in between-condition similarities, not prediction RMSE. Shuffle descriptor assignments 10,000 times within each study. Correct the four representation tests in each of two studies as one eight-test family. The matched-group follow-up is exploratory.

## Replay

1. Start at the repository root with the numerical requirements used for Notebook 18. Notebook 20 defaults to CPU replay. Set DRIVE off for local use. Place the four original GPU files directly in `brain_reference/supervised/phase20/`. Use exactly one set of matching filenames. GPU mode recreates the files and requires BF16 CUDA.
2. Supply the verified day-7 aggregate archive or choose the raw study input. The reference shift and KG assets use the same verified cache as Notebook 18. Enable FETCH for missing assets.
3. SECOND_STUDY requires the original `audits/20261212T184107426630Z/plan.csv` under the supervised directory. The comparison reads the checksum-verified local validation cache or rebuilds validation rows from the pinned Notebook 12 H5AD under `cache/` with anndata. GPU collection for this study only needs the plan and descriptions. Turn SECOND_STUDY off to replay the primary layer and full-shuffle analyses alone.
4. The output folder includes all fold summaries, aggregate order results, provenance and corrected tests. Keep study matrices, caches and outputs outside Git. No autoregressive generations or checkpoint updates are involved.
