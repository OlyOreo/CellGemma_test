# What explains the frozen representation result?

[Notebook 07B](../notebooks/07b_representation_checks.ipynb) investigates the difference between the [frozen representation and text probes](frozen-probe.md) on the existing GSE152988 validation panel. The comparisons were chosen after inspecting notebook 07. Treat them as exploratory. The held-out targets and external study stay outside this analysis.

## Restore a completed run

Choose a fresh CPU runtime and mount the Drive used for 07. Keep the original audit, public study cache, the 07 report directory and the sibling `frozen_cache` folder. A blank `RUN_ID` selects the latest completed run. To select another run, use its timestamp folder name. The analysis stops on an incompatible completed run or failed data verification. It never loads checkpoint weights. The two public reference JSON files may download again.

The notebook checks the 05 plan, the study and HGNC digests, and the 07 settings and report checksums. It derives each cache key from the ordered descriptions, checkpoint, extraction method and original GPU package versions. It checks the saved vector payload and ordering. Missing chunks require restoring the original files or resuming 07. The current CPU environment can differ from the original GPU environment.

Each of the four models contributes 28 validation targets × four batches, giving 448 case errors. Each RMSE must agree with the original within an absolute tolerance of 1e-7. The direct target genes remain masked. Each target stays in the same role across batches, with disjoint training and validation controls.

## Assignment and signed hits

The main diagnostic freezes all predictions and randomly reassigns validation targets 10,000 times. Every batch uses the same mapping within a draw. Positive advantage means the correct assignment has lower RMSE than the mean of the shuffles. The one-sided Monte Carlo tail uses the number of draws at or below observed error, with one added to both numerator and denominator.

The signed comparison uses the same permutations for both models. Its statistic is the frozen minus text hit total, counting matching directions. Top 100 uses 50 increases and 50 decreases, and top 200 uses 100 of each. For each depth, compare this difference with the distribution obtained under joint reassignment. A small tail fraction for one model alone does not establish an advantage over the other. This test assumes exchangeable validation assignments and cannot establish equivalence between models. The two depths and previously reviewed outcomes limit confirmatory interpretation.

## Magnitude and alignment

Let d be a model's predicted departure from the batch training mean and r the observed departure. Then the reduction in mean squared error relative to that mean is

```
2 × average(d × r) − average(d²)
```

The table labels the two terms alignment_credit and size_cost. This identity applies to MSE. Other tables report the mean of the per-case RMSE values, which is a different quantity. The matched version of each model scales its departures by a single factor to match the frozen model's root mean square departure across all scored genes and validation cases. The factor uses predictions alone. It is a diagnostic on this panel, with no outcome fitting. If the frozen advantage disappears after this adjustment, differences in prediction size are a plausible explanation.

## Two feature controls

- **Gaussian** uses 256 independent draws of standard normal vectors with the same number of coordinates as the original embeddings. Each draw uses training-only centering, row normalization and the original ridge penalty. Gaussian vectors give a dimension-matched reference. They cannot isolate pretraining from differences in feature geometry or architecture.
- **Shuffled training** uses 1,000 random permutations of the correspondence between training vectors and outcomes. The validation embeddings stay fixed. The original ridge weights can be permuted along their training axis because permuting training rows leaves the training mean and ridge system invariant up to relabeling. Tests compare this shortcut with explicit refitting.

The raw and size-matched control rows use the same draws. Their fractions describe how often control RMSE ties or beats frozen RMSE. The percentile ranges reflect the simulated controls, not biological uncertainty. Compact matrices of inner products reproduce each draw's case errors without materializing thousands of target-by-gene prediction arrays.

## Target sensitivity and geometry

The paired summary averages each target's four batch errors before taking differences. Positive gains favor frozen ridge. The 95% limits resample targets in pairs 10,000 times. Omission limits summarize the mean gain after leaving each validation target out of scoring in turn. No model is refitted for this check. The vocabulary table separates targets with zero retained TF-IDF terms from the others.

Geometry uses only training features. For frozen vectors the input is the raw cached representation before the probe's normalization. Effective rank is the exponential of the entropy of the positive, normalized eigenvalues of the centered Gram matrix. The centered rank is at most 111 for 112 training rows. Mean cosine uses nonzero uncentered rows. High dimensionality, effective rank or variance alone cannot establish predictive value.

The timestamped output directory contains aggregate CSV tables, simulation scores, a manifest with hashes and seeds, and **review.txt**. The review omits individual cell records, expression vectors, target names and simulation draws. No result here establishes generalization to new donors or clinical benefit.
