"""Phase I. Crossed holdouts for frozen representations and fixed ridge probes."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import frozen_features as f

u, dp = f.u, f.dp
CANDIDATES = ("token", "description", "context", "combined")


def cosine(x):
    x = np.asarray(x, dtype=float)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    if x.ndim != 2 or not np.isfinite(n).all() or np.any(n == 0):
        raise ValueError("Expected nonzero finite embeddings")
    unit = x / n
    return unit @ unit.T


def kernels(vectors):
    sims = {name: cosine(vectors[name]) for name in CANDIDATES[:-1]}
    sims["combined"] = (sims["description"] + sims["context"]) / 2
    sims["random"] = cosine(np.random.default_rng(1818).normal(size=vectors["context"].shape))
    return sims


def permutation(terms, draws=u.DRAWS):
    """Reassign both axes using the same permutation across fold-specific kernels."""
    if draws < 1 or not terms:
        raise ValueError("Missing draws or folds")
    n = len(terms[0][-1])
    rng = np.random.default_rng(u.SEED)
    gains = []
    for start in range(0, draws+1, 250):
        order = rng.random((min(250, draws+1-start), n)).argsort(axis=1)
        if start == 0:
            order[0] = np.arange(n)
        total = np.zeros(len(order))
        for gram, cross, scales, weights in terms:
            w = weights[order[:, :, None], order[:, None, :]] * scales[None, :, None]
            total += np.sum(w*(2*cross - w @ gram), axis=(1, 2)) / n
        gains.extend(total / len(terms))
    null = np.array(gains[1:])
    ties = int(np.sum((null >= gains[0]) | np.isclose(null, gains[0], rtol=1e-12, atol=1e-16)))
    return dict(mse_gain=gains[0], null_mean=null.mean(), null_p95=np.quantile(null, .95),
                draws=draws, seed=u.SEED, ties_or_better=ties, p_mc=(ties+1)/(draws+1))


def summarize(scores, keys):
    table = scores.groupby(keys+["model"], sort=False).agg(
        profiles=("mse", "size"), mse=("mse", "mean"), pearson=("pearson", "mean"),
        n_corr=("pearson", "count")).reset_index()
    table["rmse"] = np.sqrt(table.mse)
    for model in ("no_change", "shrunk_mean", "kg_ridge"):
        ref = table.rmse.where(table.model.eq(model)).groupby([table[k] for k in keys]).transform("max")
        table["gain_vs_"+model] = ref - table.rmse
    return table


def score(x, truth, **meta):
    if x.shape != truth.shape or not np.isfinite(x).all() or not np.isfinite(truth).all():
        raise ValueError("Invalid predictions or observations")
    return pd.DataFrame(dict(mse=((x - truth)**2).mean(axis=1),
                             pearson=dp.row_corr(x, truth), **meta))


def evaluate(data, features, draws=u.DRAWS):
    graph = u.transfer_weights(u.describe(data.labels, data.docs))
    scores, breadth = [], []
    terms = {k: [] for k in CANDIDATES}
    for scope in ("donor", "exclude_batch"):
        losses = []
        for person, batch, train, truth in dp.folds(data.y, data.coverage, scope == "exclude_batch"):
            models, scales = u.predictors(train, graph)
            mean = train.mean(axis=0)
            residual = truth - models["shrunk_mean"]
            gram, cross = mean @ mean.T / mean.shape[1], residual @ mean.T / mean.shape[1]
            for name, sim in kernels(features[person, batch]).items():
                w = u.transfer_weights(sim)
                models[name] = models["shrunk_mean"] + scales[:, 1, None]*(w @ mean)
                if scope == "donor" and name in terms:
                    terms[name].append((gram, cross, scales[:, 1], w))
            loss = {}
            for name, pred in models.items():
                rows = score(pred, truth, analysis=scope, donor=person, model=name)
                scores.append(rows)
                loss[name] = rows.mse.to_numpy()
            losses.append(pd.DataFrame(loss).to_numpy())
        avg = pd.DataFrame(np.mean(losses, axis=0), columns=list(models))
        for name in CANDIDATES:
            for ref in ("no_change", "shrunk_mean", "kg_ridge"):
                gain = avg[ref] - avg[name]
                breadth.append(dict(analysis=scope, model=name, reference=ref,
                                    conditions=len(gain), better=int((gain > 0).sum()),
                                    tied=int((gain == 0).sum()), median_mse_gain=gain.median()))
    scores = pd.concat(scores, ignore_index=True)
    summary = summarize(scores, ["analysis"])
    tests = pd.DataFrame([dict(model=k, **permutation(v, draws)) for k, v in terms.items()])
    tests["holm"] = dp.a.m.holm(tests.p_mc)
    obs = summary.loc[summary.analysis == "donor"].set_index("model").mse
    np.testing.assert_allclose(tests.mse_gain, obs.shrunk_mean - obs.loc[tests.model].to_numpy(),
                               rtol=1e-8, atol=1e-14)
    return dict(summary=summary, donors=summarize(scores, ["analysis", "donor"]),
                breadth=pd.DataFrame(breadth), permutation=tests)


def save(dest, tables, data, mode, **details):
    import torch
    import transformers
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, table in tables.items():
        path = dest / (name+".csv")
        table.to_csv(path, index=False)
        files[path.name] = f.digest(path)
    record = dict(revision=u.REVISION, mode=mode, torch=str(torch.__version__),
                  transformers=transformers.__version__, source=data.info, files=files,
                  description_sha256=u.KG_SHA, **details)
    (dest/"manifest.json").write_text(json.dumps(record, indent=2), encoding="utf8")
    print("Saved", dest)


def run(data, features, dest, mode):
    tables = evaluate(data, features)
    save(dest, tables, data, mode, phase=1, genes=len(data.genes), penalty=u.PENALTY,
         primary="combined", comparator="shrunk_mean", random_seed=1818)
    return tables
