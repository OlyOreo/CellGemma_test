# Brain profile explorer for CellGemma

Build a library of **baseline expression profiles** for adult human tissue, prenatal cortex and brain organoids. Inspect broad cell classes alongside narrower age, stage, sample and donor or iPSC-line groups. All groups are derived from the same source rows, so a broad group and its subgroups are correlated.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/01_brain_profiles.ipynb)
[View the notebook on GitHub](notebooks/01_brain_profiles.ipynb) · [Methods and implementation plan](docs/stage1.md) · [Original inference demo](docs/notebooks/cellgemma-inference.ipynb)

## Approach A · Frozen CellGemma

[Open the zero-shot notebook in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/02_zero_shot.ipynb) · [Review the benchmark design](docs/zero-shot.md)

Start with the simulated CPU demo. Use **benchmark** for measured public neuronal CRISPRi studies or **atlas** for an unscored transfer check on a reviewed Stage 1 profile. Set `RUN_MODEL=True` on a BF16 GPU for real generation. The reference decoder comes from K562, so neural effect sizes remain experimental. Approach A leaves the model and decoder frozen.

## Inspect saved runs

[Open notebook 03 in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/03_transfer_diagnostics.ipynb) · [View the notebook on GitHub](notebooks/03_transfer_diagnostics.ipynb)

Use **Run all** for the GSE124703 development pilot in Drive with seed 42 and an 8,192-token limit. This CPU analysis inventories readable cache keys across retries and picks one run by coverage, then recency. It verifies the original study and reference inputs and checks the reconstructed prompt hashes before scoring. It may download public data and reference JSON files. No model weights are needed.

Reports under `brain_reference/approach_a/diagnostics/` separate exploratory truncated rankings from completed outputs. The RMSE table compares no change with the K562 reference shift. The batch agreement and input sparsity tables help interpret these results. Existing notebook 02 runs and caches remain unchanged.

## Controlled transfer checks

[Open notebook 04 in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/04_controlled_transfer.ipynb) · [View notebook 04](notebooks/04_controlled_transfer.ipynb)

Use the saved notebook 02 development run (seed 42, 8,192-token cap). Notebook 04 checks the saved keys and uses one run for all comparisons. Choose a mode in section 1, then **Run all**. For the five-target GSE124703 pilot, leave the other settings unchanged.

| Mode | Work performed | New generations |
|---|---|---:|
| `replay` (default) | Rebuild the signed hit matrices at 50 and 100 per direction, assess batch agreement and compare the K562 shift with no change | None |
| `probe` | Repeat sampled seed 42 and greedy decoding, compare seed 43 and check 64-token prefixes under three generation budgets | Seven fresh calls on the first case |
| `panel` | Compare seeds 42 and 43 with greedy decoding on each case at 10 and 25 ranks per direction | Three calls per case, up to 256 tokens each, with cache reuse |

Use a BF16 GPU for probe and panel. The probe stops after at most 64 generated tokens per call even for the 8,192 and 11,520 budget settings. It tests reproducibility of the prefix only. An identical prefix gives no evidence about termination later in the sequence.

The assignment test applies one target permutation to every batch. The tail fraction counts assignments that tie or exceed the correct total, including the original assignment. The reported range describes the shuffled scores. It cannot establish independent biological replication. A missing pair or too few signed entries leaves the comparison unscored. All prefix results are exploratory.

Each run creates a timestamped report under `brain_reference/approach_a/controlled_transfer/`. The manifest, selected cases and CPU tables are saved before GPU work. GPU runs add individual call files with generated token IDs, stop reasons, settings and timing. A resumed panel can include several sessions. Clear **REUSE_PANEL** for a fresh panel. Existing notebook 02 and 03 results remain unchanged.

## Supervised data audit

[Open notebook 05 in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/05_supervised_data_audit.ipynb) · [View notebook 05](notebooks/05_supervised_data_audit.ipynb)

Use **Run all** on CPU with Drive enabled. The notebook inventories both public neuronal CRISPRi datasets from [scPerturb](https://zenodo.org/records/13350497) and checks coverage at multiple cell-count cutoffs. Review the [upstream processing notes](https://github.com/sanderlab/scPerturb/blob/b69f72a070a92bcbaf41e7f9897b11598109ab48/dataset_processing/notebooks/data_processing_JS.ipynb) before interpreting batch or sample IDs. A target observed in two batches is still one target. Shared control pools and unverified donor metadata limit claims about independence.

The default plan keeps GSE152988 separate from GSE124703. Within the primary study, each target stays in one split across batches. Existing holdouts retain their partition. The five pilot targets, previous benchmark selections and any names in `EXTRA_SEEN` are excluded from validation and test. Previously seen holdouts go into quarantine. Review the history warnings before adopting any split.

Each run saves tables and a manifest under `brain_reference/supervised/audits/`. Compare sections 3–5 before deciding whether the available targets support supervised evaluation. The audit uses CellGemma reference JSON files, leaves previous runs untouched and performs no model fitting or generation.

## Supervised baselines on GSE152988

[Open notebook 06 in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/06_supervised_baselines.ipynb) · [View notebook 06](notebooks/06_supervised_baselines.ipynb) · [Methods and interpretation](docs/supervised-baselines.md)

Run all on CPU with the Drive that contains the locked GSE152988 audit from notebook 05. The study choice changed after the coverage review. The earlier GSE124703 plan and the default notebook 05 settings do not match this benchmark. Notebook 06 checks the original split and fits three baselines on the 112 training targets. It scores only the 28 validation targets, with all four batches kept together per target. The 36 holdout targets and the external study remain unscored.

Read the split-control, masked panel first. Positive `gain_mean` indicates lower error than the batch-specific training mean. Check the assignment test for evidence of target specificity. The text baseline uses public description words without loading CellGemma weights. Each run writes a new report in `brain_reference/supervised/baselines/`.

## Measurement reliability

[Open notebook 06B in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/06b_measurement_reliability.ipynb) · [View notebook 06B](notebooks/06b_measurement_reliability.ipynb) · [Methods and interpretation](docs/reliability.md)

Run all on CPU with the same Drive as notebook 06. The notebook reuses the locked GSE152988 audit and checks the original six masked RMSE values if that report is present. It compares equal-sized control groups, estimates agreement between halves of the same sample and checks whether repeated targets can be matched across batches. Read the `cross_centered` result first. The repeated-measurement comparison uses the same targets across batches and cannot measure prediction accuracy on unseen targets.

The timestamped folder under `brain_reference/supervised/reliability/` contains a compact `review.txt` with the aggregate tables. No GPU, model weights or new generations are required.

## Frozen CellGemma representations

[Open notebook 07 in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/07_frozen_representations.ipynb) · [View notebook 07](notebooks/07_frozen_representations.ipynb) · [Methods and interpretation](docs/frozen-probe.md)

Use a fresh BF16 GPU runtime, preferably an A100, and the Drive with the locked GSE152988 audit. Run all. Notebook 07 compares a single frozen vector per description against the word-count model and the two simpler baselines from 06. It reuses the 112 training and 28 validation targets, disjoint controls and masked scoring panel. Only the regression coefficients are fitted. The other 36 primary targets and the external study remain unscored.

Read the frozen row's `gain_text` first, then check its gains over the training mean and no change. Section 5 tests target matching. The compact report is `brain_reference/supervised/frozen_probe/<run>/review.txt`. Completed extraction batches are cached separately for resuming after a disconnect.

## Representation checks

[Open notebook 07B in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/07b_representation_checks.ipynb) · [View notebook 07B](notebooks/07b_representation_checks.ipynb) · [Methods and interpretation](docs/representation-checks.md)

Use a fresh CPU runtime with the same Drive as notebook 07. Leave `RUN_ID` blank for the latest completed run. Notebook 07B verifies the saved vectors, replays the individual validation errors and checks whether the original assignment beats shuffled assignments. It compares the frozen model with text ridge at equal prediction magnitude, random features and shuffled training descriptions. Read the paired gains, uncertainty and representation geometry alongside the simpler baselines. The aggregate report is `brain_reference/supervised/representation_checks/<run>/review.txt`.

## Statistical calibration

[Open notebook 08 in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/08_statistical_calibration.ipynb) · [View notebook 08](notebooks/08_statistical_calibration.ipynb) · [Methods and interpretation](docs/calibration.md)

Use a fresh CPU runtime with the same Drive as notebook 07 and run all. The default source is the 07 run reviewed in 07B. Notebook 08 fits three shrinkage weights using only the 112 training targets and their training controls. It saves those weights before comparing seven predictors on the 28 validation targets. The main comparison asks whether the calibrated frozen prediction beats a calibrated batch mean.

Check the first contrast, the gain over no change and the target assignment results together. A zero target weight makes the model identical to the calibrated mean. The report is `brain_reference/supervised/calibration/<run>/review.txt`. No GPU, new CellGemma inference or holdout scoring is required.

## External measurement check

[Open notebook 09 in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/09_independent_assessment.ipynb) · [View notebook 09](notebooks/09_independent_assessment.ipynb) · [Methods and interpretation](docs/independent-assessment.md)

Run all on CPU with the Drive from notebook 05. This examines the 17 reserved external targets in GSE124703 for cross-batch repeatability. Treat those targets as reviewed afterward. GSE152988 contributes its 28 previously reviewed validation targets for comparison. The 36 primary holdout outcomes stay unscored. The aggregate report is `brain_reference/supervised/independent/<run>/review.txt`.

## Measurement and preprocessing audit

[Open notebook 10 in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/10_measurement_audit.ipynb) · [View notebook 10](notebooks/10_measurement_audit.ipynb) · [Methods and GEO lane mapping](docs/measurement-audit.md)

Run all on a fresh CPU runtime with the Drive from 05. The optional GEO source check is on by default and caches about 301 MB. The notebook verifies the 09 aggregate results, compares fixed gene panels and aggregation methods, and measures sensitivity to omitting individual lanes and targets. Only the 112 training targets inform the gene rankings. The 36 primary holdout outcomes remain excluded. Read `review.txt` and `sensitivity.png` under `brain_reference/supervised/measurement_audit/<run>/`.

## Annotation and provenance audit

[Open notebook 11 in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/11_annotation_provenance.ipynb) · [View notebook 11](notebooks/11_annotation_provenance.ipynb) · [Source evidence and replication candidates](docs/annotation-provenance.md)

Run all on CPU with the Drive from 05 and 10. Leave both file fields blank for the public-data audit. It checks the 2021 release against GEO count matrices and attempts to reconcile the published aggregate annotation counts. Cell-level assignment verification requires a separate source. No model is fitted or evaluated. The aggregate report is `brain_reference/supervised/provenance/<run>/review.txt`.

## QC sensitivity in day-10 neurons

[Open Notebook 12 in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/12_qc_sensitivity.ipynb) · [Methods and local results](docs/qc-sensitivity.md)

Use CPU with the cached GSE152988 file and the original Notebook 10 panel. Compare lane agreement before and after filtering and check the effect of removing the same number of cells at random within each group. No model weights or new holdout scores are needed.

## Donor coverage in primary cortical cultures

[Open Notebook 13 in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/13_donor_audit.ipynb) · [Coverage tables and methods](docs/donor-audit.md)

Check the public UCSC TF Perturb-seq metadata for donor, day, cell type and control coverage. The day-7 screen includes four individuals. Only two are present at day 0. This CPU notebook requires no expression matrix or model weights.

## Cross-donor expression agreement

[Open Notebook 14 in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/14_donor_agreement.ipynb) · [Design, download recovery and limitations](docs/donor-agreement.md)

Run on CPU. The notebook can fetch UCSC files directly into the runtime. Section 1 needs only metadata. Section 2 needs the expression matrix and matching axes. A completed design check alone says nothing about agreement.

## Sensitivity to cell counts, annotation and capture batch

[Open Notebook 15 in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/15_donor_sensitivity.ipynb) · [Continue in the existing Notebook 14 session](docs/donor-sensitivity.md#continue-in-notebook-14)

Reuse the UCSC cache on CPU. Check metadata agreement, equalize cell counts and compare results across quality adjustments and capture batches. [Methods and limitations](docs/donor-sensitivity.md)

## Known-condition prediction across held-out donors

[Open Notebook 16 in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/16_donor_prediction.ipynb) · [Design and benchmark results](docs/donor-prediction.md)

Compare simple baselines with a regularized condition mean in day-7 inhibitory neurons. The CPU run uses the UCSC cache, four donor folds and a second analysis excluding shared capture batches.

## Withholding both a donor and a condition

[Open Notebook 17 in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/17_unseen_condition.ipynb) · [Protocol and limitations](docs/unseen-condition.md)

Evaluate whether pinned CellGemma graph descriptions improve predictions when no training donor contributes the test condition. This CPU benchmark includes a separate test excluding the held-out capture batch.

## Frozen representations and decoder comparisons

[Run both phases in Notebook 18](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/18_frozen_representations.ipynb) · [Replay Notebook 19](notebooks/19_decoder_benchmark.ipynb) · [Design and input options](docs/frozen-decoder.md)

Compare frozen CellGemma features with the crossed donor and condition baselines. Evaluate decoder calibration separately from the quality of the predicted ordering. Choose raw for the public study download or aggregate for the verified input archive. Full mode uses a BF16 GPU. First-block mode runs a smaller CPU experiment.

## Frozen layer and order audit

[Open Notebook 20 in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/20_layer_audit.ipynb) · [Inputs, methods and limitations](docs/layer-audit.md)

Replay the layer and order comparisons on CPU from cached similarities. The optional GPU run regenerates those matrices for the two reviewed development cohorts.

## Supervised readout on CPU

[Notebook 21](notebooks/21_readout_geometry.ipynb) · [Notebook 22](notebooks/22_nested_readout.ipynb) · [Replay and methods](docs/nested-readout.md)

Use the archived Notebook 20 matrices to measure repeatability and test normalization. Fit constrained layer and ridge weights inside nested splits. Compare predictions on unseen conditions with a separate check of repeat measurements. Both notebooks run independently on CPU.

## Hosted QLoRA pilot

[Open Notebook 23 in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/23_qlora_pilot.ipynb) · [Review the code](notebooks/23_qlora_pilot.ipynb) · [Safety, design and interpretation](docs/qlora-pilot.md)

Use a fresh Google-hosted A100 with no Drive mount or account secrets. Run all and select the original day-7 aggregate NPZ. This exploratory representation test compares small adapters with a frozen 4-bit baseline. Only a summary ZIP downloads automatically.

## Hosted adapter learning curves

[Open Notebook 24 in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/24_qlora_diagnostics.ipynb) · [Review the code](notebooks/24_qlora_diagnostics.ipynb) · [Design and interpretation](docs/qlora-diagnostics.md)

Use a fresh Google-hosted A100 and the same day-7 aggregate as Notebook 23. Compare NF4 and BF16 through 64 updates. The notebook records weight changes, representation changes and validation performance without scoring the outer test folds. It requires no prior Colab session or mounted Drive.

## Validation sensitivity on CPU

[Notebook 25](notebooks/25_validation_sensitivity.ipynb) · [Inputs, methods and limitations](docs/validation-sensitivity.md)

Audit the step-64 adapter results by fold. Reuse the day-7 aggregate and frozen description kernel to study donor rotations, individual condition omissions and agreement across captures. This analysis runs offline and does not score outer test predictions.

## Donor rotations on a hosted A100

[Open Notebook 26 in Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/26_donor_rotation.ipynb) · [Source](notebooks/26_donor_rotation.ipynb) · [Design and report guide](docs/donor-rotation.md)

Use a fresh Google-hosted A100 with Drive disconnected. Choose **Run all** and upload the original `day7_aggregate_inputs.npz` from Notebook 18. The 96 fits rotate the validation donor within each development split, record errors per condition and compare the step-64 adapter against frozen and shifted controls. Section 7 downloads the report. No outer test predictions or weights are exported.

## Donor generalization audit on CPU

[Notebook 27](notebooks/27_generalization_audit.ipynb) · [Replay guide](docs/generalization-audit.md)

Run locally with the Notebook 26 report, original day-7 aggregate, frozen layer archive and UCSC metadata. The audit verifies all saved comparisons, examines agreement between captures and compares the step-64 adapters with graph regression and frozen baselines on the same validation pairs. It keeps the outer evaluation sealed.

## Alternative fitting objectives and donor coverage on CPU

[Notebook 28](notebooks/28_objective_audit.ipynb) · [Results and methods](docs/objective-audit.md)

Compare four fitting losses and a one-coefficient sensitivity analysis on the existing development pairs. Audit a separate lineage screen for donor overlap, per-capture controls and clone reuse. The audit reads only metadata from the new cohort. No GPU or model download is required.

## Day-7 lineage replication on CPU

[Notebook 29](notebooks/29_lineage_replication.ipynb) · [Replication results and methods](docs/lineage-replication.md)

Compare three measured target responses between four original donors and five new donors. Each target matched its own label most strongly in all five donors. The notebook checks clone weighting, all six label assignments, individual donor omissions and a sixth donor under the cell-count rule. Model prediction remains a separate test.

## Cross-donor prediction on CPU and hosted Colab

[Notebook 30](notebooks/30_lineage_prediction.ipynb) · [Notebook 30b on Colab](https://colab.research.google.com/github/OlyOreo/CellGemma_test/blob/stage1-brain-profiles/notebooks/30b_qlora_transfer.ipynb) · [Results and methods](docs/lineage-prediction.md)

Fit on 19 original conditions and compare predictions for three targets in five new donors. Notebook 30 scores graph regression, cached frozen representations and optional adapter readouts. Notebook 30b exports the fixed 24-fit NF4 comparison from a hosted L4 or A100. Keep the earlier outer evaluation separate.

## Adapter capacity, expression decoding and the CPU experiment runner

[Notebooks 31–35 and results](docs/adapter-capacity.md) · [Hosted L4 comparison](notebooks/32_adapter_capacity.ipynb) · [Ubuntu 24.04 runner](docs/ubuntu-research.md)

A four-block adapter lowered development RMSE in every fold. First-choice matching did not improve. The CPU notebooks assess frozen representations, a low-rank expression decoder, graph residual correction and readiness for independent validation. A separate NumPy runner explores 48 fixed CPU configurations with optional Codex experiment selection.

## Try the Stage 1 selector

1. Run all cells with the default **demo** on CPU. It generates simulated cells and 42 overlapping profiles. No medical or patient observations are in this demo.
2. Choose a profile in section 4. For example, compare `SIM/organoid/neuron/all/all` with `SIM/organoid/neuron/age/D60`. Inspect the member weights before interpreting a group change.
3. For a small real-data pilot, choose **GSE205642** or **GSE292169** and rerun from section 1. Keep the sample field blank for the two day-60 controls in the latter. Enter `all` for both ages. Enable Drive in section 1 if results should survive a runtime reset.
4. Inspect the retained cells and tentative annotations in section 2. Section 3 pauses on public data until a review file is present or you explicitly opt into provisional labels. A review file can reuse the template's columns and cell IDs. Enter `unclassified` to explicitly exclude a suggested cell.
5. Review the stability table and output directory in section 6. Keep the sample list, settings and metadata with exported profiles. Repeating a run in the same study and review mode updates its output files.

## Reference inputs

| Study | Measurement | Default subset | Metadata note |
|---|---|---|---|
| [GSE205642](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE205642) | Orbitofrontal cortex nuclei | Two control donors | Ages from GEO when present |
| [GSE296731](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE296731) | Anterior cingulate cortex nuclei | Ten neurotypical adult donors | [Author demographics](https://github.com/LieberInstitute/spatialdACC/blob/922537b6dce0951a27f70ea5fcf88f6fe48ff3a6/raw-data/sample_info/demographicInfo_Geo.csv) joined by donor ID |
| [GSE292169](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE292169) | Cerebral organoid cells | Two unedited day-60 controls | Both come from 409-B2. Day 30 is optional |
| [GSE253889](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE253889) | Forebrain organoid cells | Combined Parse matrix | Map time, protocol and sample using the cell metadata before grouping |
| [GSE104276](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE104276) | Developing prefrontal cortex cells | UMI counts | Review barcode workbook and supply sample and donor mapping |

Raw files are cached with their source URL and local SHA-256 digest. The first download establishes a cache fingerprint. Public data adapters are experimental until their live downloads and field mappings have been checked. If a source does not resolve individual donors or samples, leave it out of donor-level comparisons.

## Run locally

Use a fresh Python 3.11 or 3.12 environment at the repository root.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The notebook runs in Colab or a local Jupyter session launched at the repository root. The optional embedding uses a maximum of 15,000 filtered cells. Working memory is predominantly system RAM. Start with a single sample when resources are limited.

## Scope

Stage 1 describes public baseline transcriptomes. These aggregates are computational references, not immortalized cell lines. No perturbation effects, knockout outcomes, therapeutic benefit or clinical predictions have been established. The Stage 1 notebook runs without a model checkpoint or decoder. Keep downloaded data, derived matrices, reviewed metadata and notebook outputs outside this public repository.
