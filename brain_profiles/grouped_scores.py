"""CPU scoring of the paired graph-order check on reviewed development data."""
import json

import numpy as np
import pandas as pd

from . import grouped_order as go, layer_scores as ls, replicate_geometry as g


def collect(data, root, path, first, second):
    names, docs = g.descriptions(root)
    day7 = [data.docs[k].strip() for k in data.labels]
    profiles = np.stack([y for _, _, _, y in ls.dp.folds(data.y, data.coverage, False)])
    rows = []
    with np.load(path, allow_pickle=False) as a:
        meta = json.loads(a["metadata"].item())
        if meta["revision"] != ls.la.REV or set(data.labels) & set(names):
            raise ValueError("Expected the fixed disjoint cohorts")
        for key, texts, ref, y in [("day7", day7, first, profiles),
                                  ("validation", docs, second, g.validation_profiles(root))]:
            if meta["inputs"][key] != go.key(texts):
                raise ValueError("Group identities differ")
            values, counts = a[key], a[key+"_lengths"]
            if (values.shape != (2+go.N*3, len(texts), len(texts))
                    or counts.shape != values.shape[:2] or not np.isfinite(values).all()
                    or not np.allclose(values, values.transpose(0, 2, 1))):
                raise ValueError("Check input dimensions")
            np.testing.assert_allclose(values[0], ref, atol=1e-5, rtol=0.)
            measured = g.center(g.cross(y))
            measured /= np.linalg.norm(measured)
            ids = [(mode, i) for mode, i, _ in go.variants(texts)]
            for j, (mode, i) in enumerate(ids):
                x = g.center(values[j])
                rows.append(dict(cohort=key, mode=mode, repeat=i,
                                 alignment=(measured*x).sum()/np.linalg.norm(x),
                                 length_changes=int((counts[j] != counts[0]).sum())))
            if key == "day7":
                weights = np.stack([ls.u.transfer_weights(v) for v in values])
    graph = ls.u.transfer_weights(ls.u.describe(data.labels, data.docs))
    scores = []
    for strict in [False, True]:
        errors, zero = [], []
        for _, _, train, truth in ls.dp.folds(data.y, data.coverage, strict):
            stats = ls.terms(train, truth, graph)
            errors.append(ls.losses(weights, stats))
            zero.append(stats[4])
        base = np.sqrt(np.mean(zero))
        for (mode, i), loss in zip(ids, np.mean(errors, axis=0)):
            rmse = np.sqrt(loss.mean())
            scores.append(dict(analysis="exclude_batch" if strict else "donor", mode=mode,
                               repeat=i, rmse=rmse, pct_zero=100*(base-rmse)/base,
                               conditions_better=int((loss<np.mean(zero, axis=0)).sum())))
    return pd.DataFrame(rows), pd.DataFrame(scores)


def sensitivity(data, root, path, first, draws=10000):
    """Post hoc check of the five paired variants. Collapse draws before permutation."""
    day7 = [data.docs[k].strip() for k in data.labels]
    with np.load(path, allow_pickle=False) as a:
        meta = json.loads(a["metadata"].item())
        if meta["inputs"]["day7"] != go.key(day7) or meta["revision"] != ls.la.REV:
            raise ValueError("Unexpected order inputs")
        raw = a["day7"]
    np.testing.assert_allclose(raw[0], first, atol=1e-5, rtol=0.)
    modes = np.array([kind for kind, _, _ in go.variants(day7)])
    w = {k: ls.u.transfer_weights(raw[modes == k].mean(0)) for k in go.MODES}
    graph = ls.u.transfer_weights(ls.u.describe(data.labels, data.docs))
    rows, tests = [], {k: [] for k in w}
    for donor, _, train, truth in ls.dp.folds(data.y, data.coverage, False):
        stats = ls.terms(train, truth, graph)
        for k, weights in w.items():
            tests[k].append((*stats[:3], weights))
            error = ls.losses(weights, stats).mean()
            rows.append(dict(mode=k, donor=donor, mse=error, zero=stats[4].mean(),
                             blind=stats[3].mean(), gain_zero=np.sqrt(stats[4].mean())-np.sqrt(error)))
    df = pd.DataFrame(rows)
    tests = pd.DataFrame([dict(mode=k, **ls.rb.permutation(v, draws)) for k, v in tests.items()])
    tests["holm"] = ls.dp.a.m.holm(tests.p_mc)
    means = df.groupby("mode").mean().loc[tests["mode"]]
    np.testing.assert_allclose(tests.mse_gain, (means.blind-means.mse).values, atol=1e-14)
    tests["pct_zero"] = (100*(1-np.sqrt(means.mse/means.zero))).to_numpy()
    tests["better_donors"] = [int((df.loc[df["mode"] == k, "gain_zero"]>0).sum())
                              for k in tests["mode"]]
    return df, tests
