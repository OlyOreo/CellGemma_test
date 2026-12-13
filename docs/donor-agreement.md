# 14 · Do measured expression profiles agree across donors?

[Notebook 14](../notebooks/14_donor_agreement.ipynb) extends the [metadata audit](donor-audit.md) of [Ding et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC12999477/). The design was checked locally using the actual 137,317-row UCSC metadata. [Notebook 15](donor-sensitivity.md) replays the expression scores and checks sensitivity to group size, annotation and capture batch.

## Running without a laptop download

Use a CPU runtime in Colab and choose **Run all**. No model weights, API keys or private files are used. The runtime fetches the UCSC files directly. Colab may still encounter a server-side throttle. With DRIVE off, files last for the current runtime. To keep progress across runtimes, enable DRIVE before starting. The notebook then writes under `My Drive/brain_reference/supervised`.

The transfer checks the public [UCSC file sizes and MD5 prefixes](https://cells.ucsc.edu/cortical-lineage-perturb-44tf/tf-perturb-seq/dataset.json). Complete files are reused. Incomplete files keep a .part suffix. Rerun section 2 after an interruption. A matching HTTP partial response continues from the saved offset. A full response starts over. A rate limit stops the transfer so it can be retried later. Parsing restarts from the beginning of the verified compressed file if interrupted.

For local use, place meta.tsv, barcodes.tsv.gz, features.tsv.gz and matrix.mtx.gz in `brain_reference/supervised/cache/ucsc_tf_screen/`. To prevent network access call `brain_profiles.donor_agreement.run(root, dest, offline=True)` with the supervised directory and a fresh output directory. For each run check manifest.json before interpreting review.txt. Only a complete run produces scores. The manifest records full SHA-256 digests for local reuse. The published checks are shorter than full-file hashes.

## Design fixed from metadata

Use D7 because only two donors appear at D0. Retain the single-condition and non-targeting annotations defined in 13. Within each cell type, select two distinct capture batches per individual. Of the possible sets, choose the one maximizing the number of conditions shared across all eight donor-batch combinations, breaking ties by sorted order. A qualifying combination has at least ten cells with the condition and ten non-targeting controls. Require at least four common conditions for an exploratory comparison. These descriptive design choices do not guarantee power.

| Cell type | Conditions in a common set of batches | Condition cells before alignment | Cells per donor-batch-condition |
| --- | ---: | ---: | ---: |
| Inhibitory neurons (IN), primary | 22 | 5,361 | 10–77 |
| Dividing radial glia (RG_DIV) | 8 | 1,400 | 10–41 |
| Inhibitory intermediate progenitors (IPC_IN) | 5 | 847 | 10–46 |

Notebook 13 allowed a different pair of batches for each condition. Holding the pair fixed reduces IPC_IN from seven to five conditions. Other annotations have fewer than four eligible conditions. The 7,608 selected cells exclude controls. A control profile subtracted from each condition in one block cancels when that block's mean over conditions is removed. Controls establish eligibility. This analysis estimates relative agreement between labels, not absolute changes against controls.

## Matrix and statistical checks

Use the [UCSC TF Perturb-seq screen](https://cells.ucsc.edu/?ds=cortical-lineage-perturb-44tf+tf-perturb-seq). Require unique barcodes, the same ID set as the metadata, matching feature and cell dimensions and the 44 study symbols. Parse the sparse file in bounded chunks. Check detection counts for each selected cell against a released metadata column. Check for nonnegative integers, constant-sum values or a compatible natural-log transformation. These are scale checks and cannot prove processing history. Stop on ambiguous or unsupported input. Normalize to 10,000 per cell and apply log1p once on the linear scale. Exclude duplicate feature symbols and the direct study symbols from scoring.

Compute cell means within each donor, batch and condition. Center each gene across conditions within each block. For each pair of people, average correlation matrices over different capture batches only. Report the mean matched correlation minus the mean mismatched correlation, weighting each of six donor pairs equally. The six comparisons share people. Report the range of gaps after leaving out each donor.

Use 10,000 permutations, seed 1414. Each individual receives a single label permutation per draw shared across both batches and every comparison involving that individual. The null assumes exchangeable condition identities within donors. Holm adjustment covers three cell-type tests. These tests assess label agreement conditional on the observed sample and annotation choices. Unequal cell counts, shared technical effects and post-perturbation cell classifications may influence the results. No expression result here validates prediction accuracy or generalization to other populations.
