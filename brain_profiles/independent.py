"""Notebook 09. Assess measured target identity within each public neuron study."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from . import reliability as rel, supervised as s
from .core import check_counts

EXTERNAL = "GSE124703"
EXTERNAL_SIZE = 17
EXTERNAL_PANEL = 16656
COMMON = 16654
CELLS = 12
REPEATS = 8
SEED = 2099


def cohorts(root):
    """Recheck 05 and expose only two complete, non-overlapping evaluation grids."""
    root = Path(root)
    state, dev = s.locked_plan(root)
    folder = root / "supervised" / "audits" / s.AUDIT_ID
    path = folder / "common_features.csv"
    if s.digest(path) != state["common_features_sha256"] or s.digest(folder / "plan.csv") != s.PLAN_SHA:
        raise ValueError("Audit plan or common panel changed")
    genes = pd.read_csv(path, keep_default_na=False).gene.tolist()
    if len(genes) != COMMON or genes != sorted(set(genes)):
        raise ValueError("Expected the ordered common panel from 05")
    plan = pd.read_csv(folder / "plan.csv", dtype={"batch": str}, keep_default_na=False)
    external = plan.loc[(plan.study == EXTERNAL) & (plan.role == "external_new")].copy()
    seen, _, warnings = s.audit.prior_runs(root / "approach_a")
    excluded = set(plan.loc[plan.study == s.STUDY, "target"]) | seen | set(state["seen"])
    if warnings or set(external.target) & excluded:
        raise ValueError("External targets overlap primary or previously exposed targets")
    if (external.target.nunique() != EXTERNAL_SIZE or set(external.batch) != {"1", "2"}
            or external.duplicated(["target", "batch"]).any()
            or not external.groupby("target").size().eq(2).all()):
        raise ValueError("Incomplete external grid")
    validation = dev[dev.role == "validation"].copy()
    return state, {s.STUDY: validation, EXTERNAL: external}, genes


def _load(study, plan, common, ref, coding, cache, state, *, training_ids=None):
    # Notebook 10 also uses this reader for the train-only feature selection step.
    training = set(plan.role) == {"train"}
    if training_ids is not None and not training:
        raise ValueError("Barcode audit requires primary training rows only")
    if training and (study != s.STUDY
                     or not plan.target.map(s.zs.partition).eq("development").all()):
        raise ValueError("Barcode audit requires primary training rows only")
    counts, obs, symbols, checksum = s.n.public_study(study, cache)
    if checksum != state["studies"][study]["checksum"]:
        raise ValueError("Study checksum differs from 05")
    batch = obs.batch.astype("string").str.strip()
    if (counts.shape != (len(obs), len(symbols)) or batch.isna().any()
            or pd.MultiIndex.from_arrays([batch, obs.index]).has_duplicates):
        raise ValueError("Check matrix dimensions, batches and cell identifiers")
    cols, genes = s.n.align(symbols, ref, coding)
    order = pd.Index(genes).get_indexer(common)
    if len(genes) != (EXTERNAL_PANEL if study == EXTERNAL else s.PANEL_SIZE) or (order < 0).any():
        raise ValueError("Expected the audited panel in each study")
    label = obs.perturbation.astype("string").fillna("").str.strip().str.upper()
    idx = np.flatnonzero(label.isin(set(plan.target)).to_numpy())
    # Filter labels first. Use the whole study-specific aligned panel for 05 QC.
    x = check_counts(sparse.csr_matrix(counts, copy=False)[idx][:, cols])
    del counts
    x.eliminate_zeros()
    keep = np.diff(x.indptr) >= 200
    groups = pd.DataFrame(dict(batch=batch.iloc[idx].to_numpy(), target=label.iloc[idx].to_numpy()))
    groups = groups.loc[keep].reset_index(drop=True)
    rows = groups.groupby(["batch", "target"]).indices
    planned = plan.set_index(["batch", "target"]).treated.to_dict()
    minimum = state["min_cells"] if training else CELLS
    if {k: len(v) for k, v in rows.items()} != planned or min(planned.values()) < minimum:
        raise ValueError("Treated cell counts differ from 05 or are below the fixed budget")
    if training_ids is not None:
        training_ids.extend(obs.index[idx[keep]].astype(str))
    return x[keep][:, order].tocsr(), rows


def _metrics(study, x, rows, mask):
    batches = sorted({b for b, _ in rows})
    names = sorted({t for _, t in rows})
    pairs = list(combinations(range(len(batches)), 2))
    sizes, totals, detail, errors = [], [], [], []
    for b in batches:
        ids = [rows[b, t] for t in names]
        lengths = list(map(len, ids))
        sizes.append(dict(study=study, batch=b, targets=len(names), cells=sum(lengths),
                          min_cells=min(lengths), median_cells=np.median(lengths),
                          median_detected=np.median(np.diff(x.indptr)[np.concatenate(ids)]),
                          common=x.shape[1], scored=int(mask.sum())))

    def profiles(groups):
        return rel.centered(np.stack([rel.pooled(x[g])[mask] for g in groups]))

    def report(analysis, grids, edges):
        scores = [rel.summarize_grid(grid) for grid in grids]
        for (a, b), score in zip(edges, scores):
            pair = batches[a//2] if analysis == "within_halves" else f"{batches[a]} vs {batches[b]}"
            detail.append(dict(study=study, analysis=analysis, pair=pair, **score))
        primary = study == EXTERNAL and analysis == "cross_centered"
        totals.append(dict(study=study, analysis=analysis, primary=primary, pairs=len(edges),
                           **pd.DataFrame(scores).mean().to_dict(),
                           **rel.permutation_test(grids, edges, s.DRAWS, SEED)))

    def cross(values):
        z = [rel.unit(v) for v in values]
        return [z[a] @ z[b].T for a, b in pairs]

    full = [profiles([rows[b, t] for t in names]) for b in batches]
    report("cross_centered", cross(full), pairs)
    for a, b in pairs:
        # Error of using a single measured batch to estimate a second centered profile.
        u, v = full[a], full[b]
        zero = np.mean(np.sqrt(np.mean(np.vstack((u, v))**2, axis=1)))
        same = np.mean(np.sqrt(np.mean((u-v)**2, axis=1)))
        wrong = np.mean([np.sqrt(np.mean((u - np.roll(v, k, axis=0))**2, axis=1)).mean()
                         for k in range(1, len(names))])
        errors.append(dict(study=study, pair=f"{batches[a]} vs {batches[b]}",
                           centered_zero=zero, same_target=same, other_target=wrong,
                           gain_zero=zero-same, gain_other=wrong-same))

    rng = np.random.default_rng(SEED)
    within, budget = [], []
    for _ in range(REPEATS):
        halves, sampled = [], []
        for b in batches:
            groups = [rng.permutation(rows[b, t]) for t in names]
            left = rel.unit(profiles([g[:len(g)//2] for g in groups]))
            right = rel.unit(profiles([g[-(len(g)//2):] for g in groups]))
            halves.append(left @ right.T)
            sampled.append(profiles([g[:CELLS] for g in groups]))
        within.append(halves)
        budget.append(cross(sampled))
    # Average repeated grids before relabeling. These draws reuse the same cells.
    report("cross_equal_cells", np.mean(budget, axis=0), pairs)
    report("within_halves", np.mean(within, axis=0), [(2*i, 2*i+1) for i in range(len(batches))])
    return dict(coverage=sizes, agreement=totals, pairs=detail, reference_error=errors)


def run(root, dest, environment=None):
    root, dest = Path(root), Path(dest)
    state, plans, genes = cohorts(root)
    direct = set().union(*(set(p.target) for p in plans.values()))
    mask = ~pd.Index(genes).isin(direct)
    dest.mkdir(parents=True, exist_ok=False)
    record = dict(audit=s.AUDIT_ID, plan_sha256=s.PLAN_SHA, revision=s.REVISION,
                  common_features_sha256=state["common_features_sha256"], studies=state["studies"],
                  hgnc_sha256=state["hgnc_sha256"], environment=environment or {},
                  seed=SEED, draws=s.DRAWS, repeats=REPEATS, cells=CELLS,
                  primary_test=EXTERNAL + " external_new cross_centered", external_inspected=False)

    def save(status):
        record["status"] = status
        (dest / "manifest.json").write_text(json.dumps(record, indent=2), encoding="utf8")

    save("checking inputs")
    cache = root / "supervised" / "cache"
    coding, hgnc = s.n.coding_genes(cache)
    if hgnc != state["hgnc_sha256"]:
        raise ValueError("Use the HGNC snapshot from 05")
    ref, _ = s.diagnostics.reference(s.REVISION, controls=False)
    results = []
    for study, plan in plans.items():
        print(study, plan.role.iloc[0], plan.target.nunique(), "targets", flush=True)
        if study == EXTERNAL:
            record["external_inspected"] = True
        save("assessing " + study)
        x, rows = _load(study, plan, genes, ref, coding, cache, state)
        results.append(_metrics(study, x, rows, mask))
        del x, rows
    tables = {name: pd.DataFrame(results[0][name] + results[1][name]) for name in results[0]}
    s.audit.write_tables(dest, tables)
    record["tables"] = {k: s.digest(dest / (k + ".csv")) for k in tables}
    primary = tables["agreement"].loc[lambda f: f.primary].iloc[0]
    lines = ["09 | Measured neuronal profiles across batches", "Plan " + s.PLAN_SHA,
             "Code " + str(record["environment"].get("commit", "local")),
             f"Primary {EXTERNAL} cross_centered | gap {primary.gap:.6f} | p_mc {primary.p_mc:.5f}",
             f"{s.DRAWS} permutations, {REPEATS} repeated splits, {CELLS} cells in equal-cell analysis.",
             "All other analyses are descriptive. Batches do not establish donor independence.",
             "The external_new set has now been examined. Primary holdout outcomes remain unscored.",
             "Centered zero predicts the batch average. This measures repeatability only."]
    for name, frame in tables.items():
        lines.extend(["", name, frame.round(6).to_string(index=False)])
    review = dest / "review.txt"
    review.write_text("\n".join(lines) + "\n", encoding="utf8")
    record["review_sha256"] = s.digest(review)
    save("complete")
    return tables
