"""Sensitivity analysis for the fixed Notebook 14 cohort. No model fitting."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from . import donor_agreement as a, donor_audit as da, reliability as rel, screen_files as files
from .measurement_audit import holm

SEED = 1515
REPEATS = 20
PAIRS = list(combinations(range(4), 2))
QC = ["total_counts", "n_genes_by_counts"]


def cohort(root):
    raw, frame, _, plans = a.load_metadata(root)
    cells = a.select(raw, frame, plans)
    extra = pd.read_csv(da.source(root), sep="\t", keep_default_na=False,
                        usecols=["cellId", "predictions", *QC]).set_index("cellId")
    cells = cells.join(extra, validate="one_to_one")
    if (cells.predictions.eq("").any() or cells.isna().any().any()
            or not np.isfinite(cells[QC]).all().all() or cells[QC].le(0).any().any()):
        raise ValueError("Missing or invalid cell metadata")
    return raw, frame, cells, plans


def strata(cells, blocks, labels):
    groups = cells.groupby(["donor", "batch", "condition"]).indices
    rows = [[groups[d, b, label] for label in labels] for d, b in blocks]
    flat = [idx for block in rows for idx in block]
    if min(map(len, flat)) < 10 or not np.array_equal(np.sort(np.concatenate(flat)), np.arange(len(cells))):
        raise ValueError("The full Notebook 14 cohort is required")
    return rows


def grids(vectors, blocks):
    """One grid per donor pair. Retain each unordered batch contrast separately."""
    people = sorted({d for d, _ in blocks})
    indexes = [[i for i, (d, _) in enumerate(blocks) if d == donor] for donor in people]
    if len(people) != 4 or len(set(blocks)) != 8 or any(len(ix) != 2 for ix in indexes):
        raise ValueError("Expected four people with two distinct batches each")
    all_pairs, contrasts = [], defaultdict(list)
    for i, j in PAIRS:
        by_batch = defaultdict(list)
        for left in indexes[i]:
            for right in indexes[j]:
                b, c = blocks[left][1], blocks[right][1]
                if b != c:
                    by_batch[tuple(sorted([b, c]))].append(vectors[left] @ vectors[right].T)
        all_pairs.append(np.mean([v for group in by_batch.values() for v in group], axis=0))
        for contrast, group in by_batch.items():
            contrasts[contrast].append(np.mean(group, axis=0))
    return np.stack(all_pairs), contrasts


def metadata_audit(cells, plans, draws=a.DRAWS):
    """Test whether metadata alone has recurring condition patterns across donors."""
    counts, diagnostics = [], []
    for kind, (blocks, labels) in plans.items():
        part = cells.loc[cells.cell_type == kind]
        rows = strata(part, blocks, labels)
        mode = part.predictions.mode().iloc[0]
        modal = part.predictions.eq(mode).to_numpy()
        sizes = np.array([[len(i) for i in block] for block in rows])
        restricted = [modal[i].sum() for block in rows for i in block]
        counts.append(dict(cell_type=kind, cells=len(part), conditions=len(labels),
                           min_n=sizes.min(), max_n=sizes.max(), modal_label=mode,
                           modal_cells=int(modal.sum()), modal_min=min(restricted),
                           below_ten=sum(x < 10 for x in restricted)))
        features = np.column_stack((np.log(part[QC].to_numpy(float)),
                                    pd.get_dummies(part.predictions, dtype=float).to_numpy()))
        means = np.array([[features[i].mean(0) for i in block] for block in rows])
        for name, values in [("log_cells", np.log(sizes[..., None])),
                             ("log_depth", means[:, :, :1]), ("log_detected", means[:, :, 1:2]),
                             ("composition", means[:, :, 2:])]:
            # Frobenius-normalized, centered condition matrices. With one feature
            # this is Pearson r across conditions. Constant blocks contribute zero.
            z = values - values.mean(axis=1, keepdims=True)
            length = np.linalg.norm(z, axis=(1, 2), keepdims=True)
            v = np.divide(z, length, out=np.zeros_like(z), where=length > 1e-12)
            g, _ = grids(v * np.sqrt(len(labels)), blocks)
            test = rel.permutation_test(g, PAIRS, draws, SEED)
            diagnostics.append(dict(cell_type=kind, feature=name,
                                    agreement=g.diagonal(axis1=1, axis2=2).mean(),
                                    constant_blocks=int((length <= 1e-12).sum()), **test))
    table = pd.DataFrame(diagnostics)
    table["p_holm"] = holm(table.p_mc)
    return pd.DataFrame(counts), table


def mean_profiles(x, part, rows, adjustment=None, restrict=None, rng=None):
    """Group means after optional within-block projection, without dense cell matrices."""
    result = []
    for block in rows:
        chosen = [i if restrict is None else i[restrict[i]] for i in block]
        if min(map(len, chosen)) < 10:
            raise ValueError("Subset would change the eligible conditions")
        if rng is not None:
            chosen = [rng.choice(i, 10, replace=False) for i in chosen]
        idx = np.concatenate(chosen)
        sizes = np.array(list(map(len, chosen)))
        w = sparse.csr_matrix((np.repeat(1. / sizes, sizes), np.arange(len(idx)),
                               np.r_[0, sizes.cumsum()]), shape=(len(block), len(idx)))
        values = x[idx]
        means = (w @ values).toarray()
        if adjustment is not None:
            meta = part.iloc[idx]
            cov = []
            if adjustment in ("qc", "joint"):
                cov.append(np.log(meta[QC].to_numpy(float)))
            if adjustment in ("annotation", "joint"):
                cov.append(pd.get_dummies(meta.predictions, dtype=float).to_numpy())
            design = np.column_stack(cov)
            design -= design.mean(axis=0)
            u, s, _ = np.linalg.svd(design, full_matrices=False)
            basis = u[:, s > 1e-10]
            if basis.shape[1]:
                # Remove numerical leakage of the intercept for correlated covariates.
                basis -= basis.mean(axis=0)
                means -= (w @ basis) @ (values.T @ basis).T
        result.append(rel.unit(rel.centered(means)))
    return result


def expression_audit(x, cells, plans, repeats=REPEATS, draws=a.DRAWS):
    """Pool repeated similarity matrices before permutation. Never count draws as donors."""
    if x.shape[0] != len(cells) or not cells.index.is_unique or repeats < 1:
        raise ValueError("Check alignment or repeat count")
    results, batches, resamples = [], [], []
    for kind, (blocks, labels) in plans.items():
        keep = cells.cell_type.eq(kind).to_numpy()
        part, sub = cells.loc[keep], x[keep]
        rows = strata(part, blocks, labels)
        modal = part.predictions.eq(part.predictions.mode().iloc[0]).to_numpy()
        variants = [("original", None), ("balanced", None), ("qc", "qc"),
                    ("annotation", "annotation"), ("balanced_joint", "joint")]
        if all(modal[i].sum() >= 10 for block in rows for i in block):
            variants.append(("modal_only", None))
        for variant, adjustment in variants:
            print(kind, variant, flush=True)
            balanced = variant.startswith("balanced")
            # Reset so balanced and balanced_joint use exactly the same cells.
            rng = np.random.default_rng(SEED) if balanced else None
            restrict = modal if variant == "modal_only" else None
            sampled = []
            contrasts = defaultdict(list)
            for rep in range(repeats if balanced else 1):
                vectors = mean_profiles(sub, part, rows, adjustment, restrict, rng)
                grid, split = grids(vectors, blocks)
                sampled.append(grid)
                for key, values in split.items():
                    contrasts[key].append(values)
                if balanced:
                    resamples.append(dict(cell_type=kind, variant=variant, repeat=rep+1,
                                          gap=np.mean([rel.summarize_grid(g)["gap"] for g in grid])))
            pooled = np.mean(sampled, axis=0)
            pair_stats = pd.DataFrame([rel.summarize_grid(g) for g in pooled])
            test = rel.permutation_test(pooled, PAIRS, draws, SEED)
            for (b, c), values in sorted(contrasts.items()):
                g = np.mean(values, axis=0)
                batches.append(dict(cell_type=kind, variant=variant, batch_a=b, batch_b=c,
                                    donor_pairs=len(g), gap=np.mean([rel.summarize_grid(v)["gap"] for v in g])))
            n_cells = 10 * len(labels) * len(blocks) if balanced else (
                int(modal.sum()) if restrict is not None else len(part))
            results.append(dict(cell_type=kind, variant=variant, cells_per_draw=n_cells,
                                **pair_stats.mean().to_dict(), positive_pairs=int((pair_stats.gap > 0).sum()),
                                min_pair_gap=pair_stats.gap.min(), repeats=len(sampled), **test))
    table = pd.DataFrame(results)
    new = table.variant.ne("original")
    table.loc[new, "p_holm"] = holm(table.loc[new, "p_mc"])
    return table, pd.DataFrame(batches), pd.DataFrame(resamples)


def check_replay(previous, current):
    """Check the observed statistics independently of the permutation seed."""
    cols = ["gap", "same_r", "other_r", "top1"]
    old = previous.set_index("cell_type").sort_index()
    new = current.loc[current.variant.eq("original")].set_index("cell_type").sort_index()
    if (not old.index.equals(new.index) or not old.index.is_unique
            or not np.array_equal(old.cells, new.cells_per_draw)
            or not np.allclose(old[cols], new[cols], rtol=0, atol=1e-7)):
        raise ValueError("Notebook 14 replay disagrees. Review the cohort and source files.")


def run(root, dest, *, fetch=False, metadata_only=False, previous=None):
    """Read only the UCSC cache. No downloads unless explicitly requested."""
    root, dest = Path(root), Path(dest)
    folder = root / "cache" / "ucsc_tf_screen"
    if not fetch and not (folder / "meta.tsv").is_file():
        raise FileNotFoundError("Notebook 14 cache missing. Check root or enable download.")
    raw, frame, cells, plans = cohort(root)
    dest.mkdir(parents=True, exist_ok=False)
    record = dict(status="metadata", sha256={"meta.tsv": da.SHA}, seed=SEED,
                  repeats=REPEATS, draws=a.DRAWS, cells=len(cells))

    def save(status):
        record["status"] = status
        (dest / "manifest.json").write_text(json.dumps(record, indent=2), encoding="utf8")

    counts, diag = metadata_audit(cells, plans)
    counts.to_csv(dest / "coverage.csv", index=False)
    diag.to_csv(dest / "metadata.csv", index=False)
    lines = ["15 | Day 7 sensitivity checks, four donors", counts.to_string(index=False),
             "Metadata only, Holm across 12 tests",
             diag[["cell_type", "feature", "agreement", "constant_blocks", "p_mc", "p_holm"]]
             .round(6).to_string(index=False)]
    (dest / "metadata.txt").write_text("\n".join(lines)+"\n", encoding="utf8")
    save("metadata only")
    if metadata_only:
        return counts, diag
    save("checking cache")
    for name in ("barcodes.tsv.gz", "features.tsv.gz", "matrix.mtx.gz"):
        path = folder / name
        if not path.is_file():
            if not fetch:
                raise FileNotFoundError(f"{name} is missing from {folder}. No download attempted.")
            files.fetch(folder, name)
        record["sha256"][name] = files.verify(path, files.FILES[name])
    if previous is not None:
        previous = Path(previous)
        prior = json.loads((previous / "manifest.json").read_text(encoding="utf8"))
        if prior["status"] != "complete" or prior["sha256"] != record["sha256"]:
            raise ValueError("Notebook 14 is incomplete or used different files")
        reference = pd.read_csv(previous / "agreement.csv")
        record["previous"] = previous.name
    ids, mask, masked = files.axes(folder, raw, set(frame.condition) - {da.CONTROL})
    if (len(ids), masked) != a.EXPECTED:
        raise ValueError("Unexpected feature or cell axis")
    save("reading matrix")
    keep = ids.isin(cells.index)
    order = ids[keep]
    mat = files.read_matrix(folder / "matrix.mtx.gz", len(mask), keep)
    mat, units = files.normalized(mat, raw.set_index("cellId").loc[order])
    record.update(units, masked_symbols=masked, scored_genes=int(mask.sum()))
    save("scoring")
    table, contrasts, repeats = expression_audit(mat[:, mask], cells.loc[order], plans)
    if previous is not None:
        check_replay(reference, table)
        lines.append("Notebook 14 source hashes and observed scores match.")
        record["replay_verified"] = True
    table.to_csv(dest / "sensitivity.csv", index=False)
    contrasts.to_csv(dest / "batch_contrasts.csv", index=False)
    repeats.to_csv(dest / "subsamples.csv", index=False)
    by_batch = contrasts.pivot(index=["cell_type", "variant"], columns=["batch_a", "batch_b"], values="gap")
    ranges = repeats.groupby(["cell_type", "variant"]).gap.agg(["min", "median", "max"])
    lines.extend(["", "Expression agreement. Adjusted p covers new tests only. Original is a replay.",
                  table[["cell_type", "variant", "cells_per_draw", "gap", "positive_pairs",
                         "min_pair_gap", "p_mc", "p_holm"]].round(6).to_string(index=False),
                  "", "Gaps by capture contrast. Donor coverage varies.",
                  by_batch.round(6).to_string(), "", "Subsample gaps, descriptive ranges",
                  ranges.round(6).to_string(), "Shared donors. No independent validation."])
    (dest / "review.txt").write_text("\n".join(lines)+"\n", encoding="utf8")
    save("complete")
    return table, contrasts, repeats


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    run(args.root, args.dest, previous=args.previous, fetch=args.fetch)
    print((args.dest / "review.txt").read_text(encoding="utf8"))
