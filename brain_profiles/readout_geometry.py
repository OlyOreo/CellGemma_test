"""Notebook 21. Geometry and measurement checks for the two reviewed cohorts."""
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import frozen_features as f, layer_scores as ls, replicate_geometry as geo
from . import grouped_order as go, order_check as oc


SNAPSHOT = "9ccbe97ef3d9658608f4b0284ed109821499adb82410636d08950bf7c9cabafa"
ARCHIVES = {
    "layers_396683a8936926cc2e09_15.zip": "96ea5a069a02933cd1128cd0a1d1773ee996a2a1da36c6aaa001486516935cdb",
    "grouped_ccaee993f5652d0a79df.npz": "d2fd63444abf0dd6bcd735851b7808a27a503e89567db151670240410b3f7e10",
    "order_9a88c3f35aea25cfe6a2_64.npz": "57dad020a259114334667c0646d90a96224c9a304a0b5f4200981c37a9fbe550",
    "validation_geometry_9c24284928b44ce3.npz": "0fc93852cc2bc0b823925f2dec6f070e1fa1dd78a87fd051f64e1eba8b569f11",
}


@dataclass
class Panel:
    cohort: str
    y: np.ndarray
    layers: dict
    extras: dict


def check(x, count, n):
    x = np.asarray(x, dtype=float)
    if (x.shape != (count, n, n) or not np.isfinite(x).all()
            or not np.allclose(x, x.transpose(0, 2, 1))
            or not np.allclose(x.diagonal(axis1=1, axis2=2), 1.)
            or np.linalg.eigvalsh(x).min() < -1e-6):
        raise ValueError("Invalid stack of cosine matrices")
    return x


def load_inputs(root, snapshot, folder, fetch=False, secondary=True):
    """Exact Notebook 20 replay. No expression data inform descriptor construction."""
    names = list(ARCHIVES)
    paths = [Path(folder)/k for k in names]
    for path in paths[:4 if secondary else 3]:
        if f.digest(path) != ARCHIVES[path.name]:
            raise ValueError(f"Wrong Notebook 20 file {path.name}")
    data = f.load_snapshot(root, Path(snapshot), SNAPSHOT, fetch)
    layers, _ = ls.load(data, paths[0])
    keys = ("description", "description_last", "reverse", "label_last")
    primary = {k: layers[k.removesuffix("_last"), "last" if k.endswith("_last") else "mean"]
               for k in keys}
    panels = {}
    with np.load(paths[1], allow_pickle=False) as grouped:
        meta = json.loads(grouped["metadata"].item())
        if meta["revision"] != ls.la.REV:
            raise ValueError("Checkpoint mismatch")

        def add(key, labels, docs, y, matrices):
            n = len(labels)
            if meta["inputs"][key] != go.key(docs):
                raise ValueError("Mismatched grouped orders")
            matrices = {k: check(a, 42, n) for k, a in matrices.items()}
            g = check(grouped[key], 2+3*go.N, n)
            np.testing.assert_allclose(g[0], matrices["description"][-1], atol=1e-5, rtol=0)
            extra = {"graph": ls.u.describe(labels, dict(zip(labels, docs))), "swap": g[1]}
            for j, mode in enumerate(go.MODES[2:]):
                extra[mode] = g[2+j::3].mean(axis=0)
            if y.shape[:2] != (4, n) or not np.isfinite(y).all():
                raise ValueError("Unexpected replicate grid")
            panels[key] = Panel(key, y, matrices, extra)

        y = np.stack([v for _, _, _, v in ls.dp.folds(data.y, data.coverage, False)])
        add("day7", data.labels, [data.docs[k].strip() for k in data.labels], y, primary)
        if secondary:
            labels, docs = geo.descriptions(root, fetch)
            with np.load(paths[3], allow_pickle=False) as a:
                if (a["doc_hash"].item() != geo.fingerprint(docs)
                        or a["plan_hash"].item() != geo.s.PLAN_SHA
                        or a["revision"].item() != geo.s.REVISION or set(labels) & set(data.labels)):
                    raise ValueError("Expected the disjoint validation cohort")
                add("validation", labels, docs, geo.validation_profiles(root), {k: a[k] for k in keys})
    with np.load(paths[2], allow_pickle=False) as a:
        if json.loads(a["metadata"].item())["signature"] != oc.signature(data):
            raise ValueError("Unexpected full-order inputs")
        full = check(a["grams"], oc.DRAWS+1, 22)
        np.testing.assert_allclose(full[0], primary["description"][-1], atol=1e-5, rtol=0)
        panels["day7"].extras["full_shuffle"] = full[1:].mean(axis=0)
    return data, panels


def normalize(k, fit, mode):
    """Center each kernel about the training centroid, including the query."""
    if mode == "raw":
        return k
    m = k[..., fit].mean(axis=-1)
    centered = k-m[..., :, None]-m[..., None, :]+m[..., fit].mean(axis=-1)[..., None, None]
    diag = np.diagonal(centered, axis1=-2, axis2=-1)
    if mode == "trace":
        scale = diag[..., fit].mean(axis=-1)[..., None, None]
    elif mode == "unit":
        if np.any(diag < -1e-8):
            raise ValueError("Negative variance")
        norm = np.sqrt(diag.clip(min=0))
        scale = norm[..., :, None]*norm[..., None, :]
    else:
        raise ValueError("Unknown normalization")
    return np.divide(centered, scale, out=np.zeros_like(centered), where=scale > 1e-12)


def ridge_row(k, ix, t, penalty=1.):
    """Batched ridge on training deviations. Explicit final axis works on NumPy 1 and 2."""
    a = k[:, ix][:, :, ix]+np.asarray(penalty)[..., None, None]*np.eye(len(ix))
    sol = np.linalg.solve(a, k[:, t, ix, None])[..., 0]
    return sol-sol.mean(axis=1, keepdims=True)


def fixed_weights(panel):
    """Per-layer diagnostics. Every transformation is fitted inside each fold."""
    layers = panel.layers["description"]
    n = len(layers[0])
    names = [(mode, str(i)) for mode in ("raw", "trace", "unit") for i in range(1, 43)]
    extra = {k: a[-1] for k, a in panel.layers.items() if k != "description"}
    extra.update(panel.extras)
    names.extend((name, "final") for name in extra)
    w = np.zeros((len(names), n, n))
    for t in range(n):
        ix = np.flatnonzero(np.arange(n) != t)
        k = np.concatenate([layers, normalize(layers, ix, "trace"),
                            normalize(layers, ix, "unit"), np.stack(list(extra.values()))])
        w[:, t, ix] = ridge_row(k, ix, t)
    return names, w


def reliability(panel, draws=10000):
    """Cross-replicate covariance / observed variance after removing common offsets."""
    y = panel.y-panel.y.mean(axis=1, keepdims=True)
    r, n, g = y.shape
    v = (y*y).mean(axis=(1, 2))
    scale = v.mean()
    if scale <= 0 or draws < 1:
        raise ValueError("Need variable observations and positive draws")
    rng = np.random.default_rng(2101)
    perm = rng.random((draws, r, n)).argsort(axis=-1)
    null = np.zeros(draws)
    pairs = []
    for i, j in combinations(range(r), 2):
        a = y[i] @ y[j].T/g
        cov = np.trace(a)/n
        pairs.append(dict(cohort=panel.cohort, first=i+1, second=j+1, covariance=cov,
                          fraction=2*cov/(v[i]+v[j]) if v[i]+v[j] else np.nan))
        null += a[perm[:, i], perm[:, j]].mean(axis=1)
    fraction = np.mean([p["covariance"] for p in pairs])/scale
    null /= len(pairs)*scale
    return dict(cohort=panel.cohort, replicates=r, conditions=n, features=g, variance=scale,
                fraction=fraction, draws=draws, null95=np.quantile(null, .95),
                p_mc=(1+(null >= fraction-1e-12).sum())/(draws+1)), pairs


def geometry(panel):
    n = panel.y.shape[1]
    h = np.eye(n)-1/n
    reference = geo.center(panel.layers["description"][-1])
    rows = []
    for key, stack in {**panel.layers, **{k: a[None] for k, a in panel.extras.items()}}.items():
        for j, k in enumerate(stack):
            c = h @ k @ h
            u = geo.center(k)
            denom = np.linalg.norm(u)*np.linalg.norm(reference)
            rows.append(dict(cohort=panel.cohort, representation=key,
                             layer=j+1 if len(stack)>1 else "ensemble" if key not in ("graph", "swap") else "single",
                             mean_cosine=(k.sum()-np.trace(k))/(n*(n-1)), dispersion=np.trace(c)/n,
                             effective_rank=np.trace(c)**2/(c*c).sum() if c.any() else 0.,
                             agreement=(u*reference).sum()/denom if denom else np.nan))
    return rows


def save(dest, tables, secondary, **settings):
    path = Path(dest)
    path.mkdir(parents=True, exist_ok=False)
    for k, df in tables.items():
        df.to_csv(path/(k+".csv"), index=False)
    meta = dict(snapshot=SNAPSHOT, archives=dict(list(ARCHIVES.items())[:4 if secondary else 3]),
                revision=ls.la.REV, secondary=secondary, numpy=np.__version__, pandas=pd.__version__,
                plan=geo.s.PLAN_SHA if secondary else None, **settings)
    (path/"run.json").write_text(json.dumps(meta, indent=2), encoding="utf8")


def fixed_null(names, w, terms, draws):
    """Whole-description reassignment across donors. Adjust across all screened variants."""
    n = w.shape[-1]
    gram = np.mean([s[:, None, None]**2*a for a, _, s in terms], axis=0)
    cross = np.mean([s[:, None]*b for _, b, s in terms], axis=0)
    rng = np.random.default_rng(ls.u.SEED)
    scores = []
    for start in range(0, draws+1, 64):
        idx = rng.random((min(64, draws+1-start), n)).argsort(axis=1)
        if start == 0:
            idx[0] = np.arange(n)
        # t x draw x variant x training condition
        perm = w[:, idx[:, :, None], idx[:, None, :]].transpose(2, 1, 0, 3).copy()
        q = perm.reshape(n, -1, n)
        gain = (q*(2*cross[:, None, :]-q @ gram)).sum(axis=-1).mean(axis=0)
        scores.append(gain.reshape(len(idx), len(w)))
    results = np.concatenate(scores)
    obs, null = results[0], results[1:]
    p = (1+(null >= obs-1e-16).sum(axis=0))/(1+draws)
    return pd.DataFrame(dict(mode=[x[0] for x in names], layer=[x[1] for x in names],
                             mse_gain_vs_mean=obs, null_mean=null.mean(axis=0),
                             null95=np.quantile(null, .95, axis=0), draws=draws,
                             p_mc=p, holm=ls.dp.a.m.holm(p)))


def run(data, panels, dest, draws=10000):
    geom, pairs, rel, rows = [], [], [], []
    for p in panels.values():
        geom.extend(geometry(p))
        r, q = reliability(p, draws)
        rel.append(r)
        pairs.extend(q)
    names, w = fixed_weights(panels["day7"])
    graph = ls.u.transfer_weights(panels["day7"].extras["graph"])
    terms = []
    for strict in (False, True):
        losses, refs = [], []
        for _, _, train, truth in ls.dp.folds(data.y, data.coverage, strict):
            stats = ls.terms(train, truth, graph)
            losses.append(ls.losses(w, stats))
            refs.append(stats[-1])
            if not strict:
                terms.append(stats[:3])
        base = np.sqrt(np.mean(refs))
        for (mode, layer), mse in zip(names, np.mean(losses, axis=0)):
            score = np.sqrt(mse.mean())
            rows.append(dict(scope="exclude_batch" if strict else "donor", mode=mode, layer=layer,
                             rmse=score, zero_rmse=base, pct_zero=100*(base-score)/base))
    tests = fixed_null(names, w, terms, draws)
    tables = dict(fixed_permutation=tests, geometry=pd.DataFrame(geom), reliability=pd.DataFrame(rel),
                  pairwise=pd.DataFrame(pairs), fixed=pd.DataFrame(rows))
    save(dest, tables, "validation" in panels, draws=draws, seed=2101, permutation_seed=ls.u.SEED)
    return tables
