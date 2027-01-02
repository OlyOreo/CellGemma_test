"""Phase II. Fixed-rank decoder comparisons, with a separate measured-rank diagnostic."""
import json

import numpy as np
import pandas as pd

from . import representation_benchmark as rb

f, u, dp = rb.f, rb.u, rb.dp
DEPTH = 50


def ranked(x):
    """Stable signed lists. No padding with zeros or genes of the wrong sign."""
    pos = np.flatnonzero(x > 0)
    neg = np.flatnonzero(x < 0)
    return (pos[np.argsort(-x[pos], kind="stable")[:DEPTH]].tolist(),
            neg[np.argsort(x[neg], kind="stable")[:DEPTH]].tolist())


def check_lists(pair, n):
    up, down = pair
    ids = up + down
    if (max(len(up), len(down)) > DEPTH or len(set(ids)) != len(ids)
            or any(not isinstance(i, (int, np.integer)) or i < 0 or i >= n for i in ids)):
        raise ValueError("Invalid rank lists")
    return np.array(ids, dtype=int)


def features(net, pair, base):
    up, down = pair
    idx = check_lists(pair, len(base))
    bins = np.concatenate([np.searchsorted([5, 20], np.arange(len(side)), side="right")+3*j
                           for j, side in enumerate(pair)])
    if len(idx):
        delta = net.reconstruct(up, down, base)[idx] - base[idx]
    else:
        delta = np.array([])
    return idx, bins, delta


def fit(net, pairs, base, residuals):
    """Fit one bounded reference gain and six sign-constrained rank means."""
    if len(pairs) != len(residuals) or len(pairs) < 2:
        raise ValueError("Missing decoder training pairs")
    num = den = 0.
    totals = np.zeros(6)
    counts = np.zeros(6)
    for pair, y in zip(pairs, residuals):
        idx, bins, delta = features(net, pair, base)
        num += delta @ y[idx]
        den += delta @ delta
        totals += np.bincount(bins, weights=y[idx], minlength=6)
        counts += np.bincount(bins, minlength=6)
    signs = np.repeat([1., -1.], 3)
    means = totals / np.maximum(1., counts)
    return float(np.clip(num/den, 0, 1)) if den > 0 else 0., signs*np.maximum(0., signs*means)


def decode(net, pair, base, control, params):
    gain, means = params
    idx, bins, delta = features(net, pair, base)
    result = dict(reference=base-control)
    for name, values in (("k562", delta), ("calibrated", gain*delta), ("neuronal_bins", means[bins])):
        x = base.copy()
        x[idx] = np.maximum(0., x[idx] + values)
        result[name] = x-control
    return result


def inner(train, sim, held, panel):
    """Predict each calibration label from the other labels, excluding held everywhere."""
    keep = np.flatnonzero(np.arange(train.shape[1]) != held)
    weights = u.transfer_weights(sim[np.ix_(keep, keep)])
    models, _ = u.predictors(train[:, keep], weights)
    return keep, models["kg_ridge"][:, panel]


def compare(net, control, shift, measured_train, predicted_train, predicted_test,
            truth, generated=None):
    """Only the diagnostic below sees the value of truth. Fitting never does."""
    for reference, offset in (("zero", np.zeros_like(control)), ("k562", shift)):
        base = np.maximum(0., control+offset)
        change = base - control
        residuals = measured_train - change
        inputs = {"predicted": ([ranked(x-change) for x in predicted_train],
                                ranked(predicted_test-change))}
        # Generated residuals refer only to the K562 prompt.
        if generated is not None and reference == "k562":
            inputs["greedy_prefix"] = generated
        inputs["oracle"] = ([ranked(x) for x in residuals], ranked(truth-change))
        for source, (pairs, test_pair) in inputs.items():
            params = fit(net, pairs, base, residuals)
            predictions = decode(net, test_pair, base, control, params)
            yield source, reference, predictions, params[0], sum(map(len, test_pair))


def evaluate(data, vectors, net, prefixes=None):
    scores, support = [], []
    context = dict(f.sources(data))
    panel = data.panel
    graph = u.transfer_weights(u.describe(data.labels, data.docs))
    for scope in ("donor", "exclude_batch"):
        for person, batch, train, truth in dp.folds(data.y, data.coverage, scope == "exclude_batch"):
            key = (person, batch)
            control = context[key]
            sim = rb.kernels(vectors[key])["combined"]
            models, _ = u.predictors(train, graph)
            models["continuous"] = u.predictors(train, u.transfer_weights(sim))[0]["kg_ridge"]
            observed = truth[:, panel]
            expected = train.mean(axis=0)[:, panel]
            predictions = {}
            for held, y in enumerate(observed):
                keep, inner_pred = inner(train, sim, held, panel)
                generated = None
                if prefixes is not None and scope == "donor":
                    generated = ([prefixes[key][i] for i in keep], prefixes[key][held])
                for source, ref, outputs, scale, length in compare(
                        net, control, data.shift, expected[keep], inner_pred,
                        models["continuous"][held, panel], y, generated):
                    group = (source, ref)
                    support.append(dict(analysis=scope, donor=person, source=source, reference=ref,
                                        scale=scale, retained=length))
                    if group not in predictions:
                        predictions[group] = {k: [] for k in outputs}
                    for name, row in outputs.items():
                        predictions[group][name].append(row)
            for (source, ref), outputs in predictions.items():
                outputs.update({k: v[:, panel] for k, v in models.items()})
                for name, pred in outputs.items():
                    scores.append(rb.score(np.asarray(pred), observed, analysis=scope, donor=person,
                                           source=source, reference=ref, model=name))
            print("Decoder comparison", key, flush=True)
    scores = pd.concat(scores, ignore_index=True)
    keys = ["analysis", "source", "reference"]
    support = pd.DataFrame(support).groupby(keys, sort=False).agg(
        mean_scale=("scale", "mean"), mean_entries=("retained", "mean"),
        min_entries=("retained", "min"), profiles=("scale", "size")).reset_index()
    tables = {"support": support}
    for name, extra in [("summary", []), ("donors", ["donor"])]:
        table = rb.summarize(scores, keys+extra)
        for oracle in (False, True):
            subset = table.loc[table.source.eq("oracle") == oracle]
            tables[("diagnostic_" if oracle else "")+name] = subset.reset_index(drop=True)
    return tables


def length_check(data, vectors, net):
    """Exploratory zero-shift comparison. Rescore the original MLP at several list lengths."""
    records = []
    context = dict(f.sources(data))
    for person, batch, train, truth in dp.folds(data.y, data.coverage, False):
        key = person, batch
        sim = rb.kernels(vectors[key])["combined"]
        pred = u.predictors(train, u.transfer_weights(sim))[0]["kg_ridge"][:, data.panel]
        base = context[key]
        for estimate, y in zip(pred, truth[:, data.panel]):
            for source, x in [("predicted", estimate), ("oracle", y)]:
                up = np.flatnonzero(x > 0)
                down = np.flatnonzero(x < 0)
                up = up[np.argsort(-x[up], kind="stable")]
                down = down[np.argsort(x[down], kind="stable")]
                for k in (50, 200, 500, 1000):
                    pos, neg = up[:k].tolist(), down[:k].tolist()
                    delta = np.zeros_like(base)
                    if pos or neg:
                        ids = pos + neg
                        delta[ids] = net.reconstruct(pos, neg, base)[ids] - base[ids]
                    records.append(dict(source=source, per_sign=k, mse=np.mean((delta-y)**2),
                                        up_correct=(delta[pos[:50]] > 0).sum(),
                                        down_correct=(delta[neg[:50]] < 0).sum(),
                                        up_n=min(50, len(pos)), down_n=min(50, len(neg)),
                                        retained=len(pos)+len(neg)))
    table = pd.DataFrame(records).groupby(["source", "per_sign"]).agg(
        mse=("mse", "mean"), profiles=("mse", "size"), mean_entries=("retained", "mean"),
        up_correct=("up_correct", "sum"), down_correct=("down_correct", "sum"),
        up_n=("up_n", "sum"), down_n=("down_n", "sum")).reset_index()
    table["rmse"] = np.sqrt(table.mse)
    for side in ("up", "down"):
        table[side+"_agreement"] = table[side+"_correct"]/table[side+"_n"].replace(0, np.nan)
    return table


def run(data, vectors, dest, mode, prefixes=None):
    from .cellgemma import ReferenceDecoder
    def path(name):
        return f.asset(data.folder, f.DEC+name, data.fetch)
    net = ReferenceDecoder(json.loads(path("config.json").read_bytes()),
                           str(path("model.safetensors")), u.REVISION)
    tables = evaluate(data, vectors, net, prefixes)
    tables["length_check"] = length_check(data, vectors, net)
    rb.save(dest, tables, data, mode, phase=2, genes=len(data.panel), per_sign=DEPTH,
            generated_prefixes=prefixes is not None, bins=[5, 20, 50], decoder_sha256=f.FILES,
            measured_ranks="diagnostic only")
    return tables
