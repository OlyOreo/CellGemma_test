# Approach A · Frozen neuronal transfer

[Open notebook 02 in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/02_zero_shot.ipynb) · [Google model card](https://huggingface.co/google/cellgemma-e4b) · [Stage 1 profiles](stage1.md)

**Question.** How well does the released CellGemma checkpoint predict expression changes measured in public human iPSC-derived neurons under CRISPR interference? No parameters are trained. Here zero-shot refers to using the released weights without fitting on these studies. Some interventions may already be familiar to the checkpoint.

## Running the notebook

1. Run all cells with `MODE="demo"`. The demonstration uses two batches of simulated observations and a mock predictor. The error chart tests the reporting pipeline and has no scientific interpretation.
2. For a data preview select `MODE="benchmark"`, leave `RUN_MODEL=False`, and run again. This retrieves the selected study, HGNC symbols, knowledge-graph descriptions and K562 decoder. Review the counts and alignment before requesting inference.
3. For actual inference use a fresh Colab GPU runtime supporting BF16, such as a 40 GB A100. Set `RUN_MODEL=True`. Start with one development target. A target can have multiple batches. Each example and seed needs a generation of up to 8,192 tokens. Small pilots test compatibility only. Multiple seeds measure sampling variation, not donor replication.
4. To check an atlas profile instead, run notebook 01 with reviewed public annotations, then use `MODE="atlas"` and the same Drive setting. Set ATLAS_STUDY and copy a profile identifier from the catalog into PROFILE. A blank identifier selects the first broad profile. This runs the original MYC knockdown example as a compatibility probe. No paired measurement exists, so performance scores are suppressed.
5. Results appear under `brain_reference/approach_a/` in runtime storage or Drive. Enable Drive to keep the cache and results after a runtime reset. If a model revision changes, set REVISION to the previous commit to reproduce its asset selection. Hardware, library and kernel changes can still affect sampling.

Local use requires Python 3.11 or 3.12, a compatible CUDA installation for actual generation and the packages in `requirements-zero-shot.txt`. The CPU demo needs only the lightweight analysis dependencies. For an offline test, run `python -m unittest discover -s tests -v` from the project root.

## Data and assumptions

The [scPerturb RNA release](https://zenodo.org/records/13350497) supplies harmonized AnnData files. Both downloads are checked against their published MD5 checksums. The benchmark excludes CRISPR activation, knockout comparisons, combination labels and disease material.

| Study | Released H5AD | Download |
|---|---|---:|
| [Tian et al., 2019](https://doi.org/10.1016/j.neuron.2019.07.014) · GSE124703 | TianKampmann2019_day7neuron.h5ad | 268.9 MB |
| [Tian et al., 2021](https://doi.org/10.1038/s41593-021-00862-0) · GSE152988 | TianKampmann2021_CRISPRi.h5ad | 289.4 MB |

The loader expects integer counts, symbols, batch and perturbation metadata. It retains unique approved [HGNC](https://www.genenames.org/download/statistics-and-files/) protein-coding symbols shared with the K562 mean shift. Inspect coverage and discarded labels. Sparse or poorly aligned inputs can change the apparent results. Initial QC settings of 200 detected aligned features per cell and ten cells per matched arm are editable pilot filters. They are not power calculations.

- For measured comparisons, sum counts separately for each eligible single condition and its controls within the same batch. Controls may be reused. Batches may be technical and should not be counted as donors.
- In atlas mode the source is the exported donor- or line-balanced linear CPM profile. This is a different aggregation from a measured batch. In both modes normalize over retained genes to 10,000 and take log1p. The scale is a project assumption. Verify it against preprocessing of the intended decoder before interpreting magnitudes.
- The fixed K562 mean shift and ExpressionDecoder form an out-of-domain reference. Google cautions about assay transfer. A failure can reflect the source profile, mean shift, decoder or backbone. This benchmark cannot validate neural model calibration on its own.

## What the scores measure

The model receives the ranked baseline and mean-shift reference plus a description of the condition. Observations enter only during evaluation. Generation uses temperature 0.7. The decoder receives valid signed symbols in ranked order, keeping the first occurrence per feature. Review ignored token counts. Empty responses or token-budget truncations generate status rows only.

| Output | Meaning |
|---|---|
| run.json | Settings, dataset and reference identifiers, versions, resolved model revision and coverage |
| scores.csv | One row per example and seed, including status, model IDs, generation cache key and vector filename |
| prediction_*.csv.gz | Source, shifted reference, decoded expression and change per aligned gene, plus observed change if available |
| summary.csv | Only for scorable comparisons. Average seeds within batch, batches within target, then targets equally |
| generations/*.json | Shared cache of ranked raw responses, keyed by generator identity, exact prompt, seed and token limit |

Pearson and Spearman compare changes from control. Constant vectors yield undefined correlations. RMSE compares each change vector with the measured change, including zero change and the reference mean shift. Positive RMSE gain means the prediction improved on the reference. The residual hit fraction compares the first 50 entries of each sign with measured residuals relative to the shifted baseline. Missing predictions count as misses. Interpret this diagnostic alongside coverage and the number of complete runs. These are project metrics, not a reproduction of Google's published benchmarks.

## Keeping B and C comparable

The evaluation interfaces are in [zero_shot.py](../brain_profiles/zero_shot.py). The target name determines a stable SHA-256 split across batches and both studies. About one fifth of names fall in the holdout partition. For future development, fit and tune only on development data and reserve the holdout for final comparisons. This split does not establish independence across donors or prior foundation-model training.

| Approach | Change | Keep fixed |
|---|---|---|
| A | Released generator and reference decoder | Study release, labels, feature intersection, seeds, filters and scoring |
| B | Replace Bundle.decoder with a separately identified decoder | For a decoder-only comparison keep the mean shift fixed and reuse cached ranked responses |
| C | Replace Bundle.generator with a distinct checkpoint or adapter identity | Retain the evaluation cases and chosen decoder. New generator identity invalidates old generations |

A changed mean shift can change the prompt. Report it as a different experimental condition. Decoder implementations must return nonnegative expression in the same feature order. Generators return a signed ranked response and whether generation completed. Give every revised component a unique identity. No B or C training code runs in this notebook.

The original [Google notebook](notebooks/cellgemma-inference.ipynb) remains unchanged. The preamble and decoder implementation derive from Google LLC's 2026 example under the [Apache 2.0 license](licenses/Apache-2.0.txt). The new adapters add revision pinning, frozen inference, checkpoint reuse and separate outcome evaluation.
