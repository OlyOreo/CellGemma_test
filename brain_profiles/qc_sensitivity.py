"""Notebook 12. Within-lane QC sensitivity on the reviewed day-10 validation set."""
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import json

import numpy as np
import pandas as pd

from . import measurement_audit as m, supervised as s
from .core import check_counts

STUDY_SHA = "7ea6689359964e23da78f93bb54c4eb08d9cd95c16ee769375fc5ac7edb62fa9"
PANEL_SHA = "d01a830f4537c56b668901bcd07dcdc906cf196fa3003f7df24a3e90679ce19c"
VALIDATION_SHA = "a4466c442d711cfd0b020d34a8f8997b3ceadcfc5ccd8651ca31f9d1f3b0e09e"
# Rounded validation gaps reported by Notebook 10, in all/detected/covariance order.
REPLAY = {"pooled": (.002828, .004896, .007242), "cell_mean": (.006674, .004877, .007590)}
REPEATS = 50
SEED = 1212


def groups(meta, keep):
    return meta.loc[keep].reset_index(drop=True).groupby(["batch", "target"]).indices


def filters(x, genes):
    """Apply both mitochondrial conventions on the full released feature set."""
    mt = pd.Index(genes).str.startswith("MT-")
    depth = np.asarray(x.sum(axis=1, dtype=float)).ravel()
    if not mt.any() or (depth <= 0).any():
        raise ValueError("Missing mitochondrial annotations or empty cell")
    detected = np.diff(x.indptr)
    pct = 100 * np.asarray(x[:, mt].sum(axis=1, dtype=float)).ravel() / depth
    return {"baseline": np.ones(len(depth), bool), "literal": (detected > 2000) & (pct < .15),
            "alternative": (detected > 2000) & (pct < 15),
            "genes_only": detected > 2000, "mito_only": pct < 15}


def quick_gap(values):
    z = [m.rel.unit(m.rel.centered(v)) for v in values]
    return np.mean([m.gap(z[i] @ z[j].T) for i, j in combinations(range(len(z)), 2)])


def matched(x, meta, keep, panels, repeats):
    """Sample without replacement within each lane and target. Same samples for both methods."""
    orig = groups(meta, np.ones(len(meta), bool))
    filtered = groups(meta, keep)
    if set(orig) != set(filtered):
        raise ValueError("QC emptied a group")
    keys = sorted(orig)
    n = meta.batch.nunique()
    if len(keys) != n * meta.target.nunique():
        raise ValueError("Incomplete grid")
    rng = np.random.default_rng(SEED)
    depth = np.asarray(x.sum(axis=1, dtype=float)).ravel()
    if np.any(depth <= 0):
        raise ValueError("Empty normalized cell")
    log = x.multiply((10000. / depth)[:, None]).tocsr()
    log.data = np.log1p(log.data)
    sizes = np.array([len(filtered[k]) for k in keys])
    def sums(a, rows):
        return np.stack([np.asarray(a[r].sum(axis=0, dtype=float)).ravel() for r in rows])
    total = [sums(a, [orig[k] for k in keys]) for a in (x, log)]
    for i in range(repeats):
        # Only sum omitted cells again. This keeps repeated downsampling inexpensive.
        removed = [rng.choice(orig[k], len(orig[k])-size, replace=False)
                   for k, size in zip(keys, sizes)]
        for method, a, base in zip(REPLAY, (x, log), total):
            v = base - sums(a, removed)
            if method == "pooled":
                v = np.stack([s.n.expression(row) for row in v]).astype(float)
            else:
                v /= sizes[:, None]
            for name, cols in panels.items():
                yield dict(draw=i, method=method, panel=name,
                           gap=quick_gap(v[:, cols].reshape(n, -1, len(cols))))


def evaluate(x, meta, masks, panels, *, replay=False, repeats=REPEATS):
    if repeats < 1:
        raise ValueError("Expected positive number of matched draws")
    coverage, estimates, omissions, components = [], [], [], []
    for rule, keep in masks.items():
        rows = groups(meta, keep)
        for lane in sorted(meta.batch.unique()):
            sizes = [len(r) for (b, _), r in rows.items() if b == lane]
            coverage.append(dict(rule=rule, lane=lane, targets=len(sizes), cells=sum(sizes),
                                 min_cells=min(sizes, default=0)))
        if rule == "literal":
            if keep.any():
                raise ValueError("Literal QC differs from verified source")
            continue
        if len(rows) != meta.batch.nunique()*meta.target.nunique():
            raise ValueError("QC emptied a group")
        for method in REPLAY:
            values = m.profiles(x[keep], rows, method)
            for j, (name, cols) in enumerate(panels.items()):
                settings = dict(rule=rule, method=method, panel=name, genes=len(cols))
                if rule in ("genes_only", "mito_only"):
                    components.append(dict(**settings, cells=int(keep.sum()),
                                           gap=quick_gap(values[:, :, cols])))
                    continue
                result, drops = m.measure(values[:, :, cols], sorted(meta.batch.unique()))
                if replay and rule == "baseline" and abs(result["gap"]-REPLAY[method][j]) > 1e-6:
                    raise ValueError("Notebook 10 replay mismatch")
                estimates.append(dict(**settings, **result))
                omissions.extend(dict(**settings, **drop) for drop in drops)
    stats = pd.DataFrame(estimates)
    stats["p_holm"] = m.holm(stats.p_mc)
    random = pd.DataFrame(matched(x, meta, masks["alternative"], panels, repeats))
    change = []
    for (method, name), block in stats.groupby(["method", "panel"], sort=False):
        base, alt = block.set_index("rule").gap.loc[["baseline", "alternative"]]
        ref = random.loc[(random.method == method) & (random.panel == name), "gap"]
        change.append(dict(method=method, panel=name, baseline=base, alternative=alt,
                           change=alt-base, random_median=ref.median(), random_p05=ref.quantile(.05),
                           random_p95=ref.quantile(.95), random_at_or_below=int((ref <= alt).sum()),
                           repeats=len(ref)))
    return dict(coverage=pd.DataFrame(coverage), agreement=stats, omit_lane=pd.DataFrame(omissions),
                sensitivity=pd.DataFrame(change), random_removals=random,
                components=pd.DataFrame(components))


def recover(sizes):
    """Reconstruct the unique validation cohort using metadata only, from 05 and 09."""
    # All 32,300 cells passed 05. Seven of 147 development labels were outside
    # the 140 eligible development labels. Prior pilot labels cannot be validation.
    dev = {t for t in sizes.index if t != "CONTROL" and s.zs.partition(t) == "development"}
    if len(dev) != 147 or list(sizes.columns) != list(s.BATCHES):
        raise ValueError("Unexpected release labels or lanes")
    order = sorted(dev - s.audit.PILOT, key=lambda t: (s.zs.fingerprint("validation-v1|" + t), t))
    a = sizes.loc[order].to_numpy()
    total = np.array([1213, 1158, 900, 1396])
    minimum = np.array([23, 14, 13, 22])
    results = []
    for k in range(28, 36):
        # k-1 must be the last included label in the validation ordering.
        force = np.flatnonzero(np.any(a[:k] < minimum, axis=1))
        cost = k - 28 - len(force)
        if cost < 0 or k-1 in force:
            continue
        missing = a[:k].sum(axis=0) - total - a[force].sum(axis=0)
        if (missing < 0).any():
            continue
        pool = [i for i in range(k-1) if i not in force]
        extras = np.array(list(combinations(pool, cost)), dtype=int)
        for extra in extras[np.all(a[extras].sum(axis=1) == missing, axis=1)]:
            keep = np.setdiff1d(np.arange(k), list(force)+list(extra))
            v = a[keep]
            if (np.array_equal(v.sum(axis=0), total) and np.array_equal(v.min(axis=0), minimum)
                    and np.array_equal(np.median(v, axis=0), [39, 40.5, 30.5, 50])):
                results.append(sorted(order[i] for i in keep))
    if len(results) != 1 or sha256("\n".join(results[0]).encode()).hexdigest() != VALIDATION_SHA:
        raise ValueError("No unique match to the review metadata")
    return results[0]


def prepare(counts, labels, batch, symbols):
    labels = np.char.upper(np.asarray(labels, dtype=str))
    batch = np.asarray(batch, dtype=str)
    genes = np.char.upper(np.asarray(symbols, dtype=str))
    if (counts.shape != (32300, 33538) or counts.shape != (len(labels), len(genes))
            or len(np.unique(genes)) != len(genes)):
        raise ValueError("Unexpected study dimensions or gene names")
    target = recover(pd.crosstab(labels, batch))
    use = np.flatnonzero(np.isin(labels, target))
    if len(use) != 4667 or any(s.zs.partition(t) != "development" for t in target):
        raise ValueError("Invalid validation selection")
    meta = pd.DataFrame(dict(target=labels[use], batch=batch[use]))
    x = check_counts(counts[use])
    x.eliminate_zeros()
    return x, meta, genes, np.unique(labels[labels != "CONTROL"])


def panel_inputs(x, genes, excluded, path):
    if path is None:
        # Normalize on every released symbol. Mask all study target symbols when scoring.
        return x, {"full_masked": np.flatnonzero(~np.isin(genes, excluded))}
    if s.digest(path) != PANEL_SHA:
        raise ValueError("Expected the exact panels.csv from the reviewed Notebook 10 run")
    table = pd.read_csv(path, keep_default_na=False)
    loc = pd.Index(genes).get_indexer(table.gene)
    if len(loc) != m.ind.COMMON or (loc < 0).any() or table.gene.duplicated().any():
        raise ValueError("Panel alignment failed")
    return x[:, loc].tocsr(), {k: np.flatnonzero(table[k]) for k in ("all", "detected", "covariance")}


def run(path, dest, panel_path=None, plan_path=None, *, reader=None):
    """Perform all comparisons offline on the checksum-pinned scPerturb release."""
    path, dest = Path(path), Path(dest)
    if s.digest(path) != STUDY_SHA:
        raise ValueError("The local study file differs from the reviewed release")
    if reader is None:
        import anndata as ad
        def reader(p):
            a = ad.read_h5ad(p)
            return prepare(a.X, a.obs.perturbation, a.obs.batch, a.var_names)
    x, meta, genes, excluded = reader(path)
    if plan_path is not None:
        if s.digest(plan_path) != s.PLAN_SHA:
            raise ValueError("Notebook 05 plan checksum mismatch")
        plan = pd.read_csv(plan_path, dtype={"batch": str}, keep_default_na=False)
        valid = plan.loc[(plan.study == s.STUDY) & (plan.role == "validation")]
        if valid.set_index(["batch", "target"]).treated.to_dict() != meta.groupby(["batch", "target"]).size().to_dict():
            raise ValueError("Validation groups differ from Notebook 05")
    masks = filters(x, genes)
    scored, panels = panel_inputs(x, genes, excluded, panel_path)
    tables = evaluate(scored, meta, masks, panels, replay=panel_path is not None)
    dest.mkdir(parents=True, exist_ok=False)
    s.audit.write_tables(dest, tables)
    info = dict(study=s.STUDY, study_sha256=STUDY_SHA, validation_sha256=VALIDATION_SHA,
                plan_sha256=s.PLAN_SHA if plan_path else None, panel_sha256=PANEL_SHA if panel_path else None,
                permutation_seed=m.ind.SEED, permutations=s.DRAWS, removal_seed=SEED, repeats=REPEATS,
                tables={k: s.digest(dest / (k+".csv")) for k in tables})
    lines = ["12 | Day-10 neuronal validation QC sensitivity",
             "Notebook 05 plan checked." if plan_path else "Validation set reconstructed from 05 and 09 lane summaries.",
             "Replayed six Notebook 10 gaps." if panel_path else "Full released gene set. No exact Notebook 10 panel replay.",
             "Exploratory variation across capture lanes. Donor independence is unverified.",
             "No holdout outcomes scored. Literal QC retained zero cells.",
             "Holm correction covers the agreement tests in this report. These do not test QC changes.",
             "Random removals match each group size. Their range is descriptive."]
    for key in ("coverage", "sensitivity", "agreement", "components", "omit_lane"):
        lines.extend(["", key, tables[key].round(7).to_string(index=False)])
    (dest / "review.txt").write_text("\n".join(lines)+"\n", encoding="utf8")
    (dest / "manifest.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    return tables
