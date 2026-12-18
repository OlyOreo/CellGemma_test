"""Notebook 22. Nested kernel stacking on uninfected development cultures only."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import readout_geometry as rg

ls = rg.ls
RIDGE = (0.1, 1., 10.)
REG = .05
SEED = 2201
# Feature families are fixed before any inner training. Contextual inputs are excluded.
BANDS = {"early": slice(0, 14), "middle": slice(14, 28),
         "late": slice(28, 41), "final": slice(41, 42)}


def basis(panel, ids):
    """For each test condition, regress only on the other conditions in ids."""
    n = len(ids)
    layers = panel.layers["description"][:, ids][:, :, ids]
    graph = panel.extras["graph"][np.ix_(ids, ids)]
    grouped = panel.extras["second"][np.ix_(ids, ids)]
    labels = panel.layers["label_last"][-1][np.ix_(ids, ids)]
    names = [f"{key}_{alpha:g}" for key in BANDS for alpha in RIDGE]
    names += ["raw_1", "unit_1", "second_1", "label_1"]
    w = np.zeros((len(names)+len(RIDGE), n, n))
    penalty = np.array([*RIDGE*len(BANDS), 1, 1, 1, 1, *RIDGE])
    for t in range(n):
        ix = np.flatnonzero(np.arange(n) != t)
        norm = rg.normalize(layers, ix, "trace")
        choices = [norm[s].mean(axis=0) for s in BANDS.values() for _ in RIDGE]
        choices += [layers[-1], rg.normalize(layers[-1], ix, "unit"), grouped, labels]
        k = np.stack(choices+[graph]*len(RIDGE))
        w[:, t, ix] = rg.ridge_row(k, ix, t, penalty)
    return names + [f"graph_{a:g}" for a in RIDGE], w


@dataclass
class Design:
    names: list
    outer: np.ndarray
    inner: np.ndarray


def design(panel):
    n = panel.y.shape[1]
    ids = np.arange(n)
    names, outer = basis(panel, ids)
    inner = np.zeros((n, len(names), n, n))
    for t in ids:
        ix = ids[ids != t]
        _, sub = basis(panel, ix)
        inner[t][:, ix[:, None], ix] = sub
    return Design(names, outer, inner)


def contrasts(y):
    """Scoring target only. Test replicate measurements never enter predictions."""
    n = y.shape[-2]
    return (y-y.mean(axis=-2, keepdims=True))*(n/(n-1))


def products(train):
    """Average sufficient statistics from inner leave-one-replicate-out splits."""
    g = train.shape[-1]
    grams, crosses = [], []
    for i, truth in enumerate(train):
        mu = np.delete(train, i, axis=0).mean(axis=0)
        grams.append(mu @ mu.T/g)
        crosses.append(truth @ mu.T/g)
    return np.mean(grams, axis=0), np.mean(crosses, axis=0)


def operators(inner):
    """Linear maps from replicate products to quadratic stacking objectives.

    Outer label t is padded with zero weights on BOTH axes. In the inner
    validation label dimension, move the contrast transform to the weights.
    """
    n, p, _, _ = inner.shape
    m = n-1
    keep = (1.-np.eye(n))[:, None, :, None]
    centered = (inner-keep*inner.sum(axis=2, keepdims=True)/m)*m/(m-1)
    b = centered.reshape(n*p, -1)/m
    # Store the upper triangle of the prediction Gram for each outer label.
    i, j = np.triu_indices(p)
    q = np.empty((n, len(i), n*n))
    for t, w in enumerate(inner):
        q[t] = (w[i].transpose(0, 2, 1) @ w[j]).reshape(len(i), -1)/m
    return q.reshape(n*len(i), -1), b, i, j


def project(x):
    """Nonnegative simplex with a zero predictor absorbing unused mass."""
    x = np.maximum(x, 0.)
    need = x.sum(axis=-1) > 1
    if np.any(need):
        v = np.sort(x[need], axis=-1)[:, ::-1]
        s = (np.cumsum(v, axis=-1)-1)/np.arange(1, v.shape[-1]+1)
        x[need] = np.maximum(x[need]-s.max(axis=-1, keepdims=True), 0.)
    return x


def solve(q, b):
    """Minimize w'Qw - 2b'w + REG*trace(Q)*||w||², w>=0, sum(w)<=1."""
    tr = np.trace(q, axis1=-2, axis2=-1)
    scale = np.where(tr > 0, tr, 1.)
    a = q/scale[..., None, None] + REG*np.eye(q.shape[-1])
    rhs = np.where(tr[..., None] > 0, b/scale[..., None], 0.)
    beta = (np.sqrt(1+REG)-np.sqrt(REG))/(np.sqrt(1+REG)+np.sqrt(REG))
    w = z = np.zeros_like(rhs)
    for _ in range(80):
        new = project(z+(rhs-(a @ z[..., None])[..., 0])/(1+REG))
        z = new+beta*(new-w)
        w = new
    return w


def fit(op, grams, crosses):
    """Fit all omitted labels for each replicate split or descriptor permutation."""
    qmap, bmap, i, j = op
    batch, n, _ = grams.shape
    p = len(bmap)//n
    b = (crosses.reshape(batch, -1) @ bmap.T).reshape(batch, n, p)
    upper = (grams.reshape(batch, -1) @ qmap.T).reshape(batch, n, -1)
    q = np.zeros((batch, n, p, p))
    q[:, :, i, j] = q[:, :, j, i] = upper
    return solve(q.reshape(-1, p, p), b.reshape(-1, p)).reshape(batch, n, p)


def moment(train, truth, graph=None):
    mu = train.mean(axis=0)
    g = mu.shape[1]
    target = contrasts(truth)
    out = dict(gram=mu @ mu.T/g, cross=target @ mu.T/g, base=(target**2).mean(axis=1))
    if graph is not None:
        _, cross, scale, blind, zero = ls.terms(train, truth, graph)
        out.update(absolute=truth @ mu.T/g, zero=zero, residual=cross, blind=blind, scale=scale)
    return out


def loss(w, gram, cross, baseline):
    return baseline-(w*(2*cross-w @ gram)).sum(axis=-1)


def null_test(inner, outer, training, tests, draws):
    """Shuffle outcomes against descriptors once per draw and refit every fold.

    Reindex both axes of the sufficient statistics so all feature-only designs
    remain unchanged. All replicates use the same reassignment in a draw.
    """
    if draws < 1:
        raise ValueError("Expected positive draws")
    rng = np.random.default_rng(SEED)
    r, n, _ = training[0].shape
    op = operators(inner)
    source = [*training, *[np.stack([a[k] for a in tests]) for k in ("gram", "cross")]]
    scores = []
    for start in range(0, draws+1, 32):
        p = rng.random((min(draws+1-start, 32), n)).argsort(axis=-1)
        if start == 0:
            p[0] = np.arange(n)
        def permute(a):
            return a[:, p[:, :, None], p[:, None, :]].reshape(-1, n, n)
        g, b, gram, cross = [permute(a) for a in source]
        alpha = fit(op, g, b)
        w = np.einsum("btp,ptj->btj", alpha, outer)
        gains = (w*(2*cross-w @ gram)).sum(axis=-1).mean(axis=-1)
        scores.extend(gains.reshape(r, -1).mean(axis=0))
    observed, null = scores[0], np.asarray(scores[1:])
    return dict(draws=draws, seed=SEED, mse_gain=observed, null_mean=null.mean(),
                null95=np.quantile(null, .95), p_mc=(1+(null >= observed-1e-15).sum())/(draws+1))


def folds(data, panel, scope):
    if scope == "lane":
        for i, test in enumerate(panel.y):
            yield i+1, np.delete(panel.y, i, axis=0), test
    else:
        for person, _, train, test in ls.dp.folds(data.y, data.coverage, scope == "exclude_batch"):
            yield person, train, test


def summarize(scope, people, losses, rows, by_rep):
    for endpoint, models in losses.items():
        ref = np.asarray(models["zero"])
        for key, mse in models.items():
            mse = np.asarray(mse)
            if not np.isfinite(mse).all() or np.any(mse < 0):
                raise ValueError("Invalid losses")
            def score(mask):
                rmse = np.sqrt(mse[mask].mean())
                base = np.sqrt(ref[mask].mean())
                return dict(scope=scope, endpoint=endpoint, model=key, rmse=rmse,
                            zero_rmse=base, pct_zero=100*(base-rmse)/base,
                            mse_gain=(ref[mask]-mse[mask]).mean())
            detail = [dict(replicate=r, **score(np.array(people) == r)) for r in sorted(set(people))]
            by_rep.extend(detail)
            rows.append(dict(**score(slice(None)), replicates_won=sum(x["pct_zero"]>0 for x in detail),
                             conditions_won=int((mse.mean(0)<ref.mean(0)).sum()),
                             conditions=ref.shape[1]))


def repeat_check(train, truth):
    """Different task: the same condition is available from other replicates.

    The shared scaling coefficient is estimated only on training replicates.
    This is a measurement check, never a competitor in the unseen-label test.
    """
    x = contrasts(train)
    flat = x.reshape(len(x), -1)
    scale = float(ls.dp.weight(flat @ flat.T))
    target = contrasts(truth)
    estimate = scale*x.mean(axis=0)
    return dict(scale=scale, mse=np.mean((target-estimate)**2), zero=np.mean(target**2))


def run(data, panels, dest, draws=9999):
    rows, by_rep, weights, nulls = [], [], [], []
    frozen, repeated = {}, []
    for cohort in ("day7", "validation"):
        if cohort not in panels:
            continue
        panel = panels[cohort]
        d = design(panel)
        graph = ls.u.transfer_weights(panel.extras["graph"])
        cut = len(d.names)-len(RIDGE)
        families = {"stack": slice(0, cut), "graph_stack": slice(cut, None)}
        for scope in (("donor", "exclude_batch") if cohort == "day7" else ("lane",)):
            people, train_stats, tests = [], [], []
            for person, train, truth in folds(data, panel, scope):
                people.append(person)
                repeated.append(dict(scope=scope, replicate=person, **repeat_check(train, truth)))
                train_stats.append(products(train))
                tests.append(moment(train, truth, graph))
            training = tuple(map(np.stack, zip(*train_stats)))
            pred = {}
            for family, sl in families.items():
                alpha = fit(operators(d.inner[:, sl]), *training)
                pred[family] = np.einsum("rtp,ptj->rtj", alpha, d.outer[sl])
                if scope == "donor":
                    frozen[family] = alpha.mean(axis=(0, 1))
                if scope == "lane":
                    combined = np.einsum("p,ptj->tj", frozen[family], d.outer[sl])
                    pred[family+"_from_day7"] = np.broadcast_to(combined, pred[family].shape)
                for name, a in zip(d.names[sl]+["unused"], np.concatenate(
                        [alpha, 1-alpha.sum(axis=2, keepdims=True)], axis=2).transpose(2, 0, 1)):
                    weights.append(dict(scope=scope, family=family, component=name, mean=a.mean(),
                                        median=np.median(a), positive=int((a>1e-7).sum()), fits=a.size))
            losses = {"contrast": {}}
            if scope != "lane":
                losses["absolute"] = {}
            def add(endpoint, name, mse):
                losses[endpoint].setdefault(name, []).append(mse)
            for i, stats in enumerate(tests):
                add("contrast", "zero", stats["base"])
                if scope != "lane":
                    add("absolute", "zero", stats["zero"])
                    add("absolute", "shrunk_mean", stats["blind"])
                candidates = {k: w[i] for k, w in pred.items()}
                for key in ("raw_1", "unit_1", "second_1", "graph_1"):
                    candidates["fixed_"+key] = d.outer[d.names.index(key)]*stats["scale"][:, None]
                for name, w in candidates.items():
                    np.testing.assert_allclose(w.sum(axis=1), 0., atol=1e-12)
                    np.testing.assert_array_equal(w.diagonal(), 0.)
                    add("contrast", name, loss(w, stats["gram"], stats["cross"], stats["base"]))
                    if scope != "lane":
                        if not name.startswith("fixed_"):
                            add("absolute", name+"_alone",
                                loss(w, stats["gram"], stats["absolute"], stats["zero"]))
                        add("absolute", name, loss(w, stats["gram"], stats["residual"], stats["blind"]))
            summarize(scope, people, losses, rows, by_rep)
            print("Evaluated", scope, "outer pairs", len(people)*len(graph), flush=True)
            if scope == "donor":
                sl = families["stack"]
                test = null_test(d.inner[:, sl], d.outer[sl], training, tests, draws)
                expected = next(r for r in rows if r["scope"] == scope and
                                r["model"] == "stack" and r["endpoint"] == "contrast")
                np.testing.assert_allclose(test["mse_gain"], expected["mse_gain"], atol=1e-14)
                nulls.append(dict(scope=scope, endpoint="contrast", model="stack", **test))
    same = pd.DataFrame(repeated).groupby("scope", as_index=False)[["mse", "zero", "scale"]].mean()
    same["pct_zero"] = 100*(1-np.sqrt(same.mse/same.zero))
    tables = dict(repeat_check=same, summary=pd.DataFrame(rows), replicates=pd.DataFrame(by_rep),
                  weights=pd.DataFrame(weights), permutation=pd.DataFrame(nulls))
    rg.save(dest, tables, "validation" in panels, penalties=RIDGE, trace_penalty=REG,
            draws=draws, seed=SEED)
    return tables
