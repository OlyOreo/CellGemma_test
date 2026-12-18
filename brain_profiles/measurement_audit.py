"""Exploratory lane reproducibility checks for two previously examined cohorts."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import independent as ind, lane_sources as sources, reliability as rel, supervised as s

K = 2000
# Notebook 09 aggregate replay anchors, rounded to six decimals.
REPLAY = {s.STUDY: (4667, .002828), ind.EXTERNAL: (10183, -.000632)}


def profiles(x, rows, method):
    """Return lane x target x gene. Normalize before scoring or selecting columns."""
    lanes = sorted({b for b, _ in rows})
    names = sorted({t for _, t in rows})

    def summarize(idx):
        block = x[idx]
        if method == "pooled":
            return rel.pooled(block)
        if method != "cell_mean":
            raise ValueError("Unknown aggregation")
        depth = np.asarray(block.sum(axis=1, dtype=np.float64)).ravel()
        if np.any(depth <= 0):
            raise ValueError("Empty cell on the common panel")
        normalized = block.multiply((10000. / depth)[:, None])
        normalized.data = np.log1p(normalized.data)
        return np.asarray(normalized.mean(axis=0)).ravel()

    return np.stack([[summarize(rows[b, t]) for t in names] for b in lanes]).astype(float)


def select(x, rows, mask):
    """Rank once from the primary training rows. Stable ties follow sorted symbols."""
    values = profiles(x, rows, "pooled")
    values -= values.mean(axis=1, keepdims=True)
    covariance = np.mean([(values[i] * values[j]).mean(axis=0)
                          for i, j in combinations(range(len(values)), 2)], axis=0)
    detected = np.bincount(x.indices, minlength=x.shape[1]) / x.shape[0]
    full = np.flatnonzero(mask)
    if len(full) < K:
        raise ValueError("Insufficient common features")
    panels = {"all": full}
    for name, scores in (("detected", detected), ("covariance", covariance)):
        panels[name] = np.sort(full[np.argsort(-scores[full], kind="stable")[:K]])
    return panels


def gap(grid):
    n = len(grid)
    return (n*np.trace(grid) - grid.sum()) / (n*(n-1))


def jackknife(values):
    """Recenter the surviving targets on every deletion via lane-pair Gram matrices."""
    lanes, n, _ = values.shape
    z = values - values.mean(axis=2, keepdims=True)
    pairs = list(combinations(range(lanes), 2))
    gram = {(i, j): z[i] @ z[j].T for i, j in pairs + [(i, i) for i in range(lanes)]}
    estimates = []
    for omit in range(n):
        keep = np.flatnonzero(np.arange(n) != omit)
        def recenter(i, j):
            m = gram[i, j][np.ix_(keep, keep)]
            return m - m.mean(axis=1, keepdims=True) - m.mean(axis=0) + m.mean()
        norms = [np.sqrt(np.maximum(0., recenter(i, i).diagonal())) for i in range(lanes)]
        if any((den == 0).any() for den in norms):
            raise ValueError("Constant profile after deleting a target")
        estimates.append(np.mean([gap(recenter(i, j) / np.outer(norms[i], norms[j]))
                                  for i, j in pairs]))
    return np.array(estimates)


def measure(values, labels):
    z = [rel.unit(rel.centered(v)) for v in values]
    pairs = list(combinations(range(len(z)), 2))
    grids = [z[i] @ z[j].T for i, j in pairs]
    scores = pd.DataFrame([rel.summarize_grid(g) for g in grids]).mean().to_dict()
    perm = rel.permutation_test(grids, pairs, s.DRAWS, ind.SEED)
    deleted = jackknife(values)
    se = deleted.std() * np.sqrt(len(deleted)-1)
    drops = []
    if len(z) > 2:
        for k, lane in enumerate(labels):
            kept = [gap(grid) for pair, grid in zip(pairs, grids) if k not in pair]
            drops.append(dict(omit=lane, remaining_pairs=len(kept), gap=np.mean(kept)))
    return dict(**scores, **perm, jack_se=se, delete_min=deleted.min(), delete_max=deleted.max()), drops


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    result = np.empty_like(p)
    result[order] = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return result


def run(root, dest, environment=None, *, verify_geo=True):
    root, dest = Path(root), Path(dest)
    audit, plans, genes = ind.cohorts(root)
    _, dev = s.locked_plan(root)
    train = dev.loc[dev.role == "train"].copy()
    mask = ~pd.Index(genes).isin(set().union(*(set(p.target) for p in plans.values())))
    cache = root / "supervised" / "cache"
    dest.mkdir(parents=True, exist_ok=False)
    record = dict(audit=s.AUDIT_ID, plan_sha256=s.PLAN_SHA, revision=s.REVISION,
                  common_features_sha256=audit["common_features_sha256"], studies=audit["studies"],
                  hgnc_sha256=audit["hgnc_sha256"], environment=environment or {},
                  draws=s.DRAWS, seed=ind.SEED, k=K, geo_requested=verify_geo)

    def save(status):
        record["status"] = status
        (dest / "manifest.json").write_text(json.dumps(record, indent=2), encoding="utf8")

    save("training inputs")
    coding, hgnc = s.n.coding_genes(cache)
    if hgnc != audit["hgnc_sha256"]:
        raise ValueError("Use the HGNC snapshot from 05")
    ref, _ = s.diagnostics.reference(s.REVISION, controls=False)
    args = (genes, ref, coding, cache, audit)
    ids = []
    print("Selecting panels from", train.target.nunique(), "training targets", flush=True)
    x, rows = ind._load(s.STUDY, train, *args, training_ids=ids)
    panels = select(x, rows, mask)
    panel_table = pd.DataFrame({"gene": genes, **{k: np.isin(np.arange(len(genes)), v)
                                                 for k, v in panels.items()}})
    panel_table.to_csv(dest / "panels.csv", index=False)
    record["panels_sha256"] = s.digest(dest / "panels.csv")
    save("panels locked")
    geo = sources.check(cache, x, rows, ids, genes, verify_geo)
    del x, rows, ids
    tables = dict(lanes=sources.metadata(), alignment=geo)
    s.audit.write_tables(dest, tables)
    estimates, omissions, replay = [], [], []
    for study, plan in plans.items():
        print("Replaying 09 and checking panels", study, flush=True)
        save("measuring " + study)
        if s.digest(dest / "panels.csv") != record["panels_sha256"]:
            raise ValueError("Panel file changed after selection")
        x, rows = ind._load(study, plan, *args)
        lanes = sorted(set(plan.batch))
        for method in ("pooled", "cell_mean"):
            v = profiles(x, rows, method)
            for name, cols in panels.items():
                settings = dict(study=study, method=method, panel=name, genes=len(cols))
                result, leave = measure(v[:, :, cols], lanes)
                if name == "all" and method == "pooled":
                    count, expected = REPLAY[study]
                    error = abs(expected - result["gap"])
                    if x.shape[0] != count or error > 1e-6:
                        raise ValueError(f"Notebook 09 replay mismatch in {study}. Check inputs.")
                    replay.append(dict(study=study, cells=count, expected=expected,
                                       measured=result["gap"], abs_error=error))
                estimates.append(dict(**settings, **result))
                omissions.extend(dict(**settings, **r) for r in leave)
        del x, rows
    stats = pd.DataFrame(estimates)
    stats["p_holm"] = holm(stats.p_mc)
    tables.update(replay=pd.DataFrame(replay), agreement=stats, omit_lane=pd.DataFrame(omissions))
    s.audit.write_tables(dest, tables)
    record["tables"] = {k: s.digest(dest / (k + ".csv")) for k in tables}
    status = ("Inspect source count discrepancies before interpreting agreement."
              if geo.status.eq("count mismatch").any() else
              "Sampled training counts match. Target assignment remains unverified."
              if geo.status.eq("sample matched").all() else
              "Source check incomplete. Interpret agreement as provisional.")
    record["source_check"] = status
    lines = ["10 | Exploratory measurement and preprocessing audit",
             "Code " + str(record["environment"].get("commit", "local")),
             "Plan " + s.PLAN_SHA, "Panel SHA-256 " + record["panels_sha256"], status,
             "Day 10 and day 7 are separate studies. Lane numbers do not establish donor independence.",
             "09 cohorts revisited. No primary holdout outcomes scored.",
             f"{s.DRAWS} permutations. Holm correction within this run only.",
             "jack_se and delete ranges reflect target sensitivity conditional on these lanes."]
    for key, frame in tables.items():
        frame = frame.drop(columns=["source", "url", "sha256"], errors="ignore")
        lines.extend(["", key, frame.round(7).to_string(index=False)])
    review = dest / "review.txt"
    review.write_text("\n".join(lines) + "\n", encoding="utf8")
    record["review_sha256"] = s.digest(review)
    save("complete")
    print(status)
    return tables
