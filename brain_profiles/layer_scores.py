"""Retrospective, crossed donor/condition analysis of frozen layer similarities."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from . import full_features as full, layer_audit as la, representation_benchmark as rb

u, dp = rb.u, rb.dp


def load(data, archive):
    jobs = list(la.inputs(data, full))
    expected = [name for name, _, _ in jobs]
    result = {}
    with zipfile.ZipFile(archive) as z:
        meta = json.loads(z.read("manifest.json"))
        if (meta["revision"] != la.REV or meta["version"] != la.VERSION
                or meta["groups"] != expected or meta["completed"] != expected
                or meta["input_sha256"] != sha256(json.dumps(jobs).encode()).hexdigest()):
            raise ValueError("Incomplete audit or mismatched model, prompts or fold order")
        for name in expected:
            file = name+".npz"
            content = z.read(file)
            if sha256(content).hexdigest() != meta["files"][file]:
                raise ValueError("Corrupt group")
            with np.load(BytesIO(content), allow_pickle=False) as cache:
                if cache["identity"].item() != meta["identity"]:
                    raise ValueError("Mixed runs")
                for pool in ("mean", "last"):
                    a = cache[pool]
                    if (a.shape != (42, 22, 22) or not np.isfinite(a).all()
                            or not np.allclose(a, a.transpose(0, 2, 1))
                            or not np.allclose(np.diagonal(a, axis1=1, axis2=2), 1.)):
                        raise ValueError("Invalid cosine matrix")
                    result[name, pool] = a
    return result, meta


def banks(mats, person, batch):
    key = f"context_{person}_{batch}"
    return dict(description=mats["description", "mean"],
                description_last=mats["description", "last"],
                label=mats["label", "last"], reverse=mats["reverse", "mean"],
                context=mats[key, "last"], context_tail=mats[key, "mean"],
                combined=(mats["description", "mean"]+mats[key, "last"])/2)


def terms(train, truth, graph):
    predictors, scales = u.predictors(train, graph)
    mu = train.mean(axis=0)
    error = truth - predictors["shrunk_mean"]
    dim = mu.shape[1]
    return (mu @ mu.T/dim, error @ mu.T/dim, scales[:, 1],
            (error**2).mean(axis=1), (truth**2).mean(axis=1))


def losses(weights, stats):
    """All withheld-condition losses via small Gram matrices instead of full profiles."""
    gram, cross, scales, blind, _ = stats
    w = weights * scales[:, None]
    return blind - np.sum(w*(2*cross - w @ gram), axis=-1)


def evaluate(data, mats, draws=10000):
    graph = u.transfer_weights(u.describe(data.labels, data.docs))
    donor_rows, summary, nulls = [], [], {}
    for strict in [False, True]:
        scope = "exclude_batch" if strict else "donor"
        errors, people, zero, blind = {}, [], [], []
        for person, batch, train, truth in dp.folds(data.y, data.coverage, strict):
            stats = terms(train, truth, graph)
            people.append(person)
            zero.append(stats[4])
            blind.append(stats[3])
            for name, layers in banks(mats, person, batch).items():
                # Average the kernels before applying ridge, never choose a layer on test loss.
                sims = np.concatenate([layers, layers.mean(axis=0, keepdims=True)])
                weights = np.stack([u.transfer_weights(s) for s in sims])
                errors.setdefault(name, []).append(losses(weights, stats))
                if not strict:
                    nulls.setdefault(name, []).append((*stats[:3], weights[-1]))
        zero, blind = np.asarray(zero), np.asarray(blind)
        for name, rows in errors.items():
            e = np.stack(rows)
            if not np.isfinite(e).all() or np.any(e < 0):
                raise ValueError("Invalid MSE")
            for i, label in enumerate([*range(1, e.shape[1]), "average"]):
                loss = e[:, i]
                rmse = np.sqrt(loss.mean())
                gain = np.sqrt(zero.mean())-rmse
                summary.append(dict(analysis=scope, model=name, layer=label,
                                    rmse=rmse, gain_zero=gain, gain_mean=np.sqrt(blind.mean())-rmse,
                                    pct_zero=100*gain/np.sqrt(zero.mean()),
                                    conditions_better=int((loss.mean(0)<zero.mean(0)).sum())))
                for d in sorted(set(people)):
                    keep = np.array(people) == d
                    score = np.sqrt(loss[keep].mean())
                    donor_rows.append(dict(analysis=scope, model=name, layer=label, donor=d,
                                           rmse=score, gain_zero=np.sqrt(zero[keep].mean())-score,
                                           gain_mean=np.sqrt(blind[keep].mean())-score))
    tests = pd.DataFrame([dict(model=k, **rb.permutation(v, draws)) for k, v in nulls.items()])
    tests["holm"] = dp.a.m.holm(tests.p_mc)
    summary = pd.DataFrame(summary)
    replay = summary.query("analysis=='donor' and layer=='average'").set_index("model").loc[tests.model]
    expected = (replay.rmse+replay.gain_mean)**2-replay.rmse**2
    np.testing.assert_allclose(tests.mse_gain, expected.to_numpy(), atol=1e-14, rtol=1e-8)
    return dict(metrics=summary, donors=pd.DataFrame(donor_rows), permutation=tests)


def run(data, archive, dest):
    mats, meta = load(data, archive)
    tables = evaluate(data, mats)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    for k, table in tables.items():
        table.to_csv(dest/(k+".csv"), index=False)
    (dest/"source.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    return tables


def order_scores(data, path, original):
    """Descriptive order sensitivity. Repeated orders are not independent observations."""
    from . import order_check as oc
    with np.load(path, allow_pickle=False) as cache:
        meta = json.loads(cache["metadata"].item())
        matrices = cache["grams"]
        sizes = cache["lengths"]
    if (meta["signature"] != oc.signature(data) or meta["revision"] != la.REV
            or matrices.shape != (oc.DRAWS+1, 22, 22) or sizes.shape != matrices.shape[:2]
            or not np.isfinite(matrices).all() or not np.allclose(matrices, matrices.transpose(0, 2, 1))
            or not np.allclose(np.diagonal(matrices, axis1=1, axis2=2), 1.)):
        raise ValueError("Incomplete or mismatched order audit")
    np.testing.assert_allclose(matrices[0], original, rtol=0., atol=1e-5)
    gram = np.concatenate([matrices, matrices[1:].mean(axis=0, keepdims=True)])
    weights = np.stack([u.transfer_weights(k) for k in gram])
    graph = u.transfer_weights(u.describe(data.labels, data.docs))
    rows = []
    for strict in (False, True):
        zero, blind, errors = [], [], []
        for _, _, train, truth in dp.folds(data.y, data.coverage, strict):
            stats = terms(train, truth, graph)
            errors.append(losses(weights, stats))
            zero.append(stats[4])
            blind.append(stats[3])
        for i, mse in enumerate(np.mean(errors, axis=0)):
            rmse = np.sqrt(mse.mean())
            ref = np.sqrt(np.mean(zero))
            rows.append(dict(analysis="exclude_batch" if strict else "donor",
                             order=("original" if i == 0 else "ensemble" if i == len(matrices) else str(i)),
                             rmse=rmse, gain_zero=ref-rmse, pct_zero=100*(ref-rmse)/ref,
                             gain_mean=np.sqrt(np.mean(blind))-rmse,
                             conditions_better=int((mse < np.mean(zero, axis=0)).sum()),
                             length_mismatches=int((sizes[i] != sizes[0]).sum()) if i < len(sizes) else 0))
    return pd.DataFrame(rows)
