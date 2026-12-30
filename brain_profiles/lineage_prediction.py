"""Notebook 30. Fixed three-label transfer from the four original donors.

The fit takes only the other 19 outcomes. The separate lineage screen is
used by evaluate() only. All local computations use numerical summaries.
"""
from itertools import combinations, product
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from . import lineage_replication as lr, validation_sensitivity as vs, unseen_condition as u
from . import qlora_pilot as q

PAIRS = tuple(combinations(range(4), 2))
EXPERIMENT = "lineage-transfer-30-v1"
REPORT = "CellGemma_30_report.zip"


def design(blocks, labels):
    if len(labels) != 22 or len(set(labels)) != 22 or blocks.shape[:2] != (8, 22):
        raise ValueError("Expected 22 distinct labels and eight captures")
    train = [i for i, k in enumerate(labels) if k not in lr.TARGETS]
    query = [labels.index(k) for k in lr.TARGETS]
    selected = blocks[:, train].reshape(4, 2, 19, -1).mean(axis=1)
    if not np.isfinite(selected).all():
        raise ValueError("Invalid training outcomes")
    return selected, train, query


def pair_inputs(x):
    profiles, scales = [], []
    for pair in PAIRS:
        a = x[list(pair)]
        z = a-a.mean(axis=1, keepdims=True)
        total = (z*z).sum()
        if not total > 0:
            raise ValueError("No training variation")
        scale = np.clip(2*(z[0]*z[1]).sum()/total, 0., 1.)
        if not scale > 0:
            raise ValueError("No positive agreement between training donors")
        profiles.append(scale*a.mean(axis=0))
        scales.append(float(scale))
    return np.stack(profiles), scales


def matrix(value):
    w = np.asarray(value, dtype=float)
    if (w.shape != (3,19) or not np.isfinite(w).all() or np.abs(w).max() > 1.001
            or not np.allclose(w.sum(axis=1), 0, atol=1e-5)):
        raise ValueError("Invalid centered readout")
    return w


def readouts(obj, names, scales):
    """Accept only a complete, fixed matched/shifted grid from Notebook 30b."""
    s, rows = obj["settings"], obj["records"]
    spec = dict(experiment=EXPERIMENT, snapshot=lr.ORIGINAL, revision=q.REVISION,
                targets=list(lr.TARGETS), train=names, steps=64, seeds=list(q.SEEDS),
                rank=q.RANK, alpha=q.ALPHA, dropout=q.DROPOUT, lr=q.LR,
                decay=q.DECAY, clip=q.CLIP, precision="nf4", outer_scored=False,
                lineage_loaded=False)
    if (any(s.get(k) != v for k,v in spec.items()) or not ("A100" in s["device"] or s["device"] in ("NVIDIA L4","L4"))
            or s["versions"]["transformers"] != "5.27.1"
            or s["versions"]["bitsandbytes"] != "0.49.2"):
        raise ValueError("Unexpected settings, split or software")
    if (set(s["files"]) != set(q.PINNED) | set(q.SHARDS)
            or any(s["files"][k] != v for k,v in q.PINNED.items())):
        raise ValueError("Unexpected checkpoint")
    vs.diag.verify_snapshot_hashes(s["files"])
    expected = list(product(range(6), q.SEEDS, (False,True)))
    if ([(r["pair"], r["seed"], r["shifted"]) for r in rows] != expected
            or any(type(r["shifted"]) is not bool for r in rows)):
        raise ValueError("Missing, repeated or out-of-order fits")
    frozen = matrix(s["frozen"])
    for r in rows:
        values = np.array([r["initial"], r["final"], r["replay_error"], r["scale"]], float)
        if (not np.isfinite(values).all() or values.min() < 0 or r["replay_error"] > 1e-4
                or not np.isclose(r["scale"], scales[r["pair"]], rtol=2e-5, atol=1e-7)):
            raise ValueError("Calibration or replay failed")
    out = {"frozen_nf4": frozen}
    for shifted, name in [(False,"qlora"), (True,"shifted_qlora")]:
        members = []
        for seed in q.SEEDS:
            w = np.stack([matrix(r["weights"]) for r in rows
                          if r["seed"] == seed and r["shifted"] == shifted])
            out[f"{name}_{seed}"] = w
            members.append(w)
        out[name] = np.mean(members, axis=0)
    return out


def _export(path):
    if Path(path).stat().st_size > 500_000:
        raise ValueError("Unexpected archive size")
    with ZipFile(path) as z:
        if z.namelist() != ["weights.json"] or z.infolist()[0].file_size > 400_000:
            raise ValueError("Choose the final Notebook 30b archive")
        obj = json.loads(z.read("weights.json"))
    return obj


def load_report(path, names, scales):
    return readouts(_export(path), names, scales)


def training_audit(path, meta):
    """Compare the fitted readouts to their own zero-update NF4 weights."""
    if q.checksum(Path(path)) != meta["gpu_sha256"]:
        raise ValueError("Different GPU report")
    obj = _export(path)
    w = readouts(obj, meta["train"], meta["pair_scales"])
    frozen = w["frozen_nf4"]
    rows = []
    for fit in obj["records"]:
        item = {k:v for k,v in fit.items() if k != "weights"}
        item["training_loss_decrease"] = fit["initial"]-fit["final"]
        item["weight_change_l2"] = np.linalg.norm(matrix(fit["weights"])-frozen)
        rows.append(item)
    return pd.DataFrame(rows)


def predict(weights, profiles):
    """One equal-weight prediction across pairs. Center the three queries jointly."""
    y = (weights @ profiles).mean(axis=0)
    if y.shape != (3, profiles.shape[-1]) or not np.isfinite(y).all():
        raise ValueError("Unexpected prediction")
    return y-y.mean(axis=0)


def fit(folder, report=None):
    """Compute predictions before reading any lineage measurements."""
    folder = Path(folder)
    snapshot = folder/lr.SNAPSHOT
    blocks, _, labels, last = vs.inputs(snapshot, folder/vs.LAYER_FILE)
    x, train, query = design(blocks, labels)
    names = [labels[i] for i in train]
    with np.load(snapshot, allow_pickle=False) as z:
        graph = u.describe(labels, dict(zip(labels, z["docs"].tolist(), strict=True)))
    profiles, scales = pair_inputs(x)
    weights = {"graph": vs.ridge(graph, train, query),
               "frozen_bf16": vs.ridge(last, train, query)}
    if report is not None:
        weights.update(load_report(report, names, scales))
    preds = {k: predict(w, profiles) for k,w in weights.items()}
    preds["shifted_frozen"] = predict(weights["frozen_bf16"], np.roll(profiles, 1, axis=1))
    preds = {"zero": np.zeros_like(preds["graph"]), **preds}
    meta = dict(experiment=EXPERIMENT, train=names, query=list(lr.TARGETS), snapshot=lr.ORIGINAL,
                layers=vs.LAYER_SHA, revision=q.REVISION, gpu_sha256=q.checksum(Path(report))
                if report is not None else None, pair_scales=scales,
                pairs_one_based=[[i+1,j+1] for i,j in PAIRS],
                graph_neighbors=(graph[np.ix_(query,train)]>0).sum(axis=1).tolist(),
                genes=int(x.shape[-1]), outer_scored=False)
    return preds, meta


def rotation_audit(folder, truth):
    """Exploratory only. Shift outcome rows once per offset, shared across all donors."""
    folder = Path(folder)
    snapshot = folder/lr.SNAPSHOT
    blocks, _, labels, kernel = vs.inputs(snapshot, folder/vs.LAYER_FILE)
    x, train, query = design(blocks, labels)
    profiles, _ = pair_inputs(x)
    with np.load(snapshot, allow_pickle=False) as z:
        graph = u.describe(labels, dict(zip(labels, z["docs"].tolist(), strict=True)))
    y = lr.center(truth).mean(axis=1)
    measured = lr.rel.unit(y).transpose(0,2,1)
    ref = np.mean(y*y)
    rows = []
    for model, k in [("graph", graph), ("frozen_bf16", kernel)]:
        w = vs.ridge(k, train, query)
        for offset in range(len(train)):
            pred = predict(w, np.roll(profiles, offset, axis=1))
            grids = lr.rel.unit(pred) @ measured
            matched, _, gap = lr.gaps(grids)
            first = matched > np.where(np.eye(3,dtype=bool), -np.inf, grids).max(axis=-1)+1.e-12
            rows.append(dict(method="clone5", model=model, offset=offset, correct=offset==0,
                             gain_zero_pct=vs.gain(np.mean((y-pred)**2), ref),
                             matched=matched.mean(), gap=gap.mean(), first=int(first.sum())))
    return pd.DataFrame(rows)


def measurements(folder, cache, lineage_file=None):
    """Replay the locked Notebook 29 construction from verified raw files."""
    design29 = lr.aligned_inputs(folder, cache, lineage_file)
    x = lr.sf.read_matrix(Path(cache)/"matrix.mtx.gz", len(design29[1]), design29[2],
                          chunksize=800000)
    _, arrays, _, _ = lr.aggregate_counts(*design29, x)
    return arrays


def evaluate(preds, arrays):
    """Pooled RMSE, mean correlations, all six global assignments and donor omissions."""
    tables = {k: [] for k in ("summary","donors","targets","assignments","contrasts","correlations")}
    for method in lr.METHODS:
        donors = lr.SECONDARY if method == "cells6" else lr.PRIMARY
        y = lr.center(arrays[method]).mean(axis=1)
        if len(y) != len(donors) or any(p.shape != y.shape[1:] or not np.isfinite(p).all()
                                        for p in preds.values()) or np.any(preds["zero"]):
            raise ValueError("Predictions do not match the locked design")
        errors = {k: np.square(p-y).mean(axis=(1,2)) for k,p in preds.items()}
        for name, pred in preds.items():
            keys = dict(method=method, model=name)
            err = errors[name]
            ref = errors["zero"]
            gain = vs.gain(err.mean(), ref.mean())
            dropped = [vs.gain(np.delete(err,i).mean(), np.delete(ref,i).mean())
                       for i in range(len(y))]
            row = dict(**keys, n=len(y), rmse=np.sqrt(err.mean()), gain_zero_pct=gain,
                       gain_graph_pct=vs.gain(err.mean(),errors["graph"].mean()),
                       min_drop_gain_pct=min(dropped),
                       amplitude_ratio=np.sqrt(np.mean(pred**2)/ref.mean()))
            for model in ("frozen_nf4","shifted_qlora"):
                if model in preds:
                    row["gain_"+model+"_pct"] = vs.gain(err.mean(), errors[model].mean())
            if name != "zero":
                grids = lr.rel.unit(pred) @ lr.rel.unit(y).transpose(0,2,1)
                hit, miss, gap = lr.gaps(grids)
                other = np.where(np.eye(3, dtype=bool), -np.inf, grids).max(axis=-1)
                wins = (hit > other+1.e-12)
                perm = lr.assignments(grids)
                tables["assignments"].extend(perm.assign(**keys).to_dict("records"))
                row.update(matched=hit.mean(), mismatched=miss.mean(), gap=gap.mean(),
                           first=int(wins.sum()), ties_or_better=int(perm.ties_or_beats_correct.sum()),
                           min_drop_gap=min(np.delete(gap,i,axis=0).mean() for i in range(len(y))))
                for i, label in enumerate(lr.TARGETS):
                    tables["targets"].append(dict(**keys, label=label, matched=hit[:,i].mean(),
                                                  gap=gap[:,i].mean(), first=int(wins[:,i].sum()),
                                                  gain_zero_pct=vs.gain(np.mean((pred[i]-y[:,i])**2),
                                                                        np.mean(y[:,i]**2))))
                    for j, obs in enumerate(lr.TARGETS):
                        tables["correlations"].append(dict(**keys, predicted=label, measured=obs,
                                                           r=grids[:,i,j].mean()))
                for i,j in combinations(range(3),2):
                    r = lr.rel.unit(y[:,i]-y[:,j]) @ lr.rel.unit(pred[i]-pred[j])
                    tables["contrasts"].append(dict(**keys, pair=lr.TARGETS[i]+" - "+lr.TARGETS[j],
                                                    mean_r=r.mean(), positive=int((r>0).sum())))
            for i, donor in enumerate(donors):
                d = dict(**keys, donor=donor, rmse=np.sqrt(err[i]),
                         gain_zero_pct=vs.gain(err[i], ref[i]), gain_if_omitted_pct=dropped[i])
                if name != "zero":
                    d.update(matched=hit[i].mean(), gap=gap[i].mean(), first=int(wins[i].sum()))
                tables["donors"].append(d)
            tables["summary"].append(row)
    return {k:pd.DataFrame(rows) for k,rows in tables.items()}


def save(dest, tables, meta):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    for k, df in tables.items():
        df.to_csv(dest/(k+".csv"), index=False)
    data = dict(meta, lineage_hashes=lr.SHA, lineage_meta=lr.lc.SHA, original_meta=lr.da.SHA,
                numpy=np.__version__, pandas=pd.__version__, primary="clone5",
                donors=lr.PRIMARY, secondary=lr.SECONDARY)
    (dest/"manifest.json").write_text(json.dumps(data, allow_nan=False, indent=2), encoding="utf8")


def figure(tables):
    """Compare model averages with the five individual donors. Dots are not intervals."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    main = tables["summary"].query("method == 'clone5'").set_index("model")
    donors = tables["donors"].query("method == 'clone5'")
    labels = {"graph":"Graph regression", "frozen_bf16":"Frozen BF16",
              "frozen_nf4":"Frozen NF4", "qlora":"QLoRA", "shifted_qlora":"Shifted QLoRA",
              "shifted_frozen":"Shifted frozen"}
    models = [k for k in labels if k in main.index]
    fig, axes = plt.subplots(1,2, figsize=(11, 2.75+len(models)*.49), sharey=True)
    fig.subplots_adjust(left=.19, right=.975, top=.71, bottom=.2, wspace=.14)
    ink, teal, gold = "#16334a", "#047873", "#ae5427"
    fig.text(.031,.915,"Prediction in five new donors",fontsize=17,weight="bold",color=ink)
    fig.text(.032,.84,"Solid diamonds show the combined result. Circles show individual donors.",
             fontsize=10, color=ink)
    for ax, key, title in zip(axes, ["gain_zero_pct","gap"],
                             ["RMSE gain over zero deviation (%)","Matched minus mismatched correlation"]):
        ax.axvline(0,color="#61788b",lw=1)
        ax.grid(axis="x",color="#e0e8ee",lw=.8)
        ax.set_axisbelow(True)
        for j,name in enumerate(models):
            color = teal if name == "graph" else gold if name == "qlora" else "#4c6982"
            x = donors.loc[donors.model.eq(name),key].to_numpy()
            ax.scatter(x, j+np.linspace(-.16,.16,len(x)),s=29,color=color,alpha=.43,linewidth=0)
            ax.scatter(main.loc[name,key],j,marker="D",s=65,edgecolor="white",
                       linewidth=1,color=color,zorder=5)
        ax.set_title(title, fontsize=11,color=ink,loc="left",pad=12,weight="bold")
        ax.set_yticks(range(len(models)),[labels[k] for k in models])
        ax.set_ylim(len(models)-.55,-.45)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=ink,length=0,pad=8)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:.3f}" if v else "0"))
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    fig.text(.032,.038,"Higher is better on both axes. The shifted controls use deliberately mismatched training labels.",
             fontsize=9,color=ink)
    return fig
