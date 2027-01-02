"""Notebook 27. Offline audit of donor dependence in a fixed validation report."""
import csv
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from . import donor_rotation as dr, validation_sensitivity as vs, unseen_condition as uc, nested_readout as nr

KEY = ["fold", "donor", "condition_id"]
RUN = ["mode", "seed"]
REPORT = "CellGemma_26_report.zip"
SNAPSHOT = "day7_aggregate_inputs.npz"


def verify_csv(data, rows):
    reader = csv.DictReader(io.StringIO(data.decode("utf8")))
    if reader.fieldnames != list(rows[0]):
        raise ValueError("Report columns differ")
    for actual, expected in zip(reader, rows, strict=True):
        if actual.keys() != expected.keys():
            raise ValueError("Malformed CSV")
        for k, v in expected.items():
            if isinstance(v, float):
                if not math.isclose(float(actual[k]), v, rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError(f"Saved and recalculated {k} disagree")
            elif actual[k] != str(v):
                raise ValueError(f"Incorrect {k}")


def report(path, labels):
    """Rebuild every table before retaining only the fixed endpoint."""
    with ZipFile(path) as z:
        if (sorted(z.namelist()) != sorted(dr.REPORT_FILES)
                or sum(i.file_size for i in z.infolist()) > 16_000_000 or z.testzip()):
            raise ValueError("Unexpected report contents")
        meta = json.loads(z.read("settings.json"))
        rec = json.loads(z.read("curves.json"))
        want = dr.settings26(labels, meta["hashes"], meta["device"], meta["packages"])
        if meta != want or meta["outer_scored"] is not False:
            raise ValueError("Incompatible experiment or donor plan")
        if any(meta["hashes"].get(k) != v for k, v in vs.q.PINNED.items()):
            raise ValueError("Unexpected model configuration")
        dr.verify_snapshot_hashes(meta["hashes"])
        tables = dr.tables26(rec, labels)
        for name, rows in tables.items():
            verify_csv(z.read(name), rows)
    df = pd.DataFrame(tables["paired_errors.csv"])
    endpoint = df.loc[df.step == meta["endpoint"]].copy()
    if len(endpoint) != 264 or endpoint.duplicated(KEY + RUN).any():
        raise ValueError("Expected 66 distinct paired scores per mode and seed")
    return endpoint, meta


def capture_stats(pair, counts, train, query):
    """Two captures on the same scale as the scored donor-specific deviations."""
    t, v = list(train), list(query)
    x = pair[:, v] - pair[:, t].mean(axis=1, keepdims=True)
    if x.shape[0] != 2 or counts.shape != pair.shape[:2] or np.any(counts <= 0):
        raise ValueError("Need two aligned captures with positive cell counts")
    signal = np.square(x.mean(axis=0)).mean(axis=1)
    gap = np.square((x[0]-x[1])/2).mean(axis=1)
    # Under equal independent cell variances the two reference means contribute
    # sum(1/n_train) / T**2. The same control cancels within each capture.
    inv = 1./counts[:, v] + (1./counts[:, t]).sum(axis=1, keepdims=True)/len(t)**2
    return signal, gap, 4/inv.sum(axis=0)


def graph_stack(train, kernel, query_kernel):
    """Adapt Notebook 22's graph stack to two training donors. Never pass validation outcomes."""
    if train.shape[0] != 2 or train.shape[1] < 3:
        raise ValueError("Expected two fitting donors and at least three conditions")
    n = train.shape[1]
    penalties = np.asarray(nr.RIDGE)
    p = len(penalties)
    inner = np.zeros((p, n, n))
    for j in range(n):
        ix = np.flatnonzero(np.arange(n) != j)
        inner[:, j, ix] = nr.rg.ridge_row(np.stack([kernel]*p), ix, j, penalties)
    # Each donor predicts the other, leaving the query condition out of the inner reference.
    gram, cross = nr.products(train)
    q = np.einsum("pin,nk,qik->pq", inner, gram, inner, optimize=True)
    contrast = (np.eye(n)-1/n)*n/(n-1)
    b = np.einsum("pin,in->p", inner, contrast @ cross)
    beta = nr.solve(q[None], b[None])[0]
    weights = np.linalg.solve(kernel[None] + penalties[:, None, None]*np.eye(n),
                              np.broadcast_to(query_kernel.T, (p, n, len(query_kernel))))
    w = np.einsum("p,pnv->vn", beta, weights)
    return (w-w.mean(axis=1, keepdims=True)) @ train.mean(axis=0), beta


def graph_error(y, graph, split, scale):
    """Notebook 17 graph ridge with split-specific centering and two fitting donors."""
    t, v = list(split.train), list(split.validation)
    k = graph[np.ix_(t, t)]
    w = np.linalg.solve(k + uc.PENALTY*np.eye(len(t)), graph[np.ix_(t, v)]).T
    w -= w.mean(axis=1, keepdims=True)
    train = y[list(split.train_donors)][:, t]
    stacked, beta = graph_stack(train, k, graph[np.ix_(v, t)])
    fit = train.mean(axis=0)
    target = y[split.validation_donor, v] - y[split.validation_donor, t].mean(axis=0)
    return (np.square(target - scale*(w @ fit)).mean(axis=1),
            np.square(target-stacked).mean(axis=1), beta)


def design(blocks, labels, counts, kernel, graph):
    """One record per validation pair. No pooling across the two seeds here."""
    y = blocks.reshape(4, 2, *blocks.shape[1:]).mean(axis=1)
    gram = vs.products(y)
    rows = []
    for s in dr.rotations():
        d, t, v = s.validation_donor, s.train, s.validation
        if (s.test_donor in (*s.train_donors, d) or set(s.test) & (set(t) | set(v))
                or set(t) & set(v) or d in s.train_donors):
            raise ValueError("Split overlap")
        ix = slice(2*d, 2*d+2)
        zero, gap, weight = capture_stats(blocks[ix], counts[ix], t, v)
        cached, ref, alpha = vs.predict(gram, kernel, s.train_donors, d, t, v)
        np.testing.assert_allclose(zero, ref, rtol=1e-9, atol=1e-15)
        kg, stacked, beta = graph_error(y, graph, s, alpha)
        # A second comparator uses the same centered-unit readout as the saved kernel.
        centered, _, _ = vs.predict(gram, graph, s.train_donors, d, t, v)
        for j, k in enumerate(v):
            rows.append(dict(fold=s.fold, donor=d+1, condition_id=k, condition=labels[k],
                             alpha=alpha, cells=int(counts[ix, k].sum()), support=weight[j],
                             energy=zero[j], disagreement=gap[j], cached=cached[j],
                             graph=kg[j], graph_centered=centered[j], graph_stack=stacked[j],
                             stack_01=beta[0], stack_1=beta[1], stack_10=beta[2]))
    out = pd.DataFrame(rows)
    if (len(out) != 66 or out.duplicated(KEY).any() or not (out.groupby("condition_id").size()==3).all()
            or not np.isfinite(out.select_dtypes("number")).all().all()):
        raise ValueError("Incomplete or nonfinite development data")
    return out


def agree(x):
    energy, gap = x.energy.sum(), x.disagreement.sum()
    if energy + gap <= 0:
        raise ValueError("Degenerate captures")
    return (energy-gap)/(energy+gap)


def attach(paired, design):
    result = paired.merge(design, on=KEY + ["condition"], how="left", validate="many_to_one")
    if (result.isna().any().any() or len(result) != 4*len(design) or
            not (result.groupby(KEY).size() == 4).all() or result.duplicated(RUN+KEY).any()):
        raise ValueError("Misaligned condition scores")
    # The report used float32. CPU replay uses float64.
    np.testing.assert_allclose(result.zero, result.energy, rtol=5e-6, atol=1e-12)
    return result


def gain(x, a="matched", b="frozen", weights=None):
    w = np.ones(len(x)) if weights is None else np.asarray(weights, dtype=float)
    if len(x) == 0 or w.shape != (len(x),) or (w <= 0).any() or not np.isfinite(w).all():
        raise ValueError("Invalid weights or empty comparison")
    return vs.gain(math.fsum(w*x[a].to_numpy()), math.fsum(w*x[b].to_numpy()))


def endpoint(x):
    folds = x.groupby(["fold", "donor"], sort=True)
    groups = [part for _, part in folds]
    if len(groups) != 12 or len(x) != 66:
        raise ValueError("Incomplete rotation grid")
    return dict(gain_pct=gain(x), vs_shift_pct=gain(x, b="shifted"), vs_zero_pct=gain(x, b="zero"),
                vs_graph_stack_pct=gain(x, b="graph_stack"),
                vs_graph_pct=gain(x, b="graph"), vs_centered_graph_pct=gain(x, b="graph_centered"),
                without_d3_pct=gain(x[x.donor != 3]),
                without_f1_d3_pct=gain(x[~((x.fold == 1) & (x.donor == 3))]),
                new_only_pct=gain(x[~x.original]), new_without_d3_pct=gain(x[~x.original & (x.donor != 3)]),
                support_pct=gain(x, weights=x.support),
                support_without_d3_pct=gain(x[x.donor != 3], weights=x.loc[x.donor != 3, "support"]),
                equal_rotation_pct=np.mean([gain(g) for g in groups]),
                equal_pair_pct=gain(x, weights=1/x.frozen),
                median_pair_pct=np.median(100*(1-np.sqrt(x.matched/x.frozen))),
                pair_wins=int((x.matched < x.frozen).sum()),
                rotations_won=sum(int(gain(g)>0 and gain(g,b="shifted")>0) for g in groups))


def summary(data, design):
    rows, influence, baselines, conditions = [], [], [], []
    for (mode, seed), x in data.groupby(RUN):
        rows.append(dict(mode=mode, seed=seed, **endpoint(x)))
        for (fold, donor), g in x.groupby(["fold", "donor"]):
            influence.append(dict(mode=mode, seed=seed, fold=fold, donor=donor,
                                  n=len(g), original=bool(g.original.iloc[0]), gain_pct=gain(g),
                                  vs_shift_pct=gain(g,b="shifted"), without_pct=gain(x.drop(g.index)),
                                  frozen_mass=g.frozen.sum()/x.frozen.sum(),
                                  agreement=agree(g), cells=g.cells.sum()))
        sections = [("all", 0, x)]
        for donor in range(1, 5):
            sections.extend([("only", donor, x[x.donor == donor]),
                             ("omit", donor, x[x.donor != donor])])
        for scope, donor, g in sections:
            baselines.append(dict(mode=mode, seed=seed, scope=scope, donor=donor, pairs=len(g),
                                  **{k+"_vs_zero_pct":gain(g, k, "zero") for k in
                                     ("graph", "graph_centered", "graph_stack", "cached", "frozen", "matched", "shifted")},
                                  adapter_vs_frozen_pct=gain(g), adapter_vs_graph_pct=gain(g,b="graph"),
                                  adapter_vs_stack_pct=gain(g,b="graph_stack")))
        for name, g in x.groupby("condition"):
            conditions.append(dict(mode=mode, seed=seed, condition=name, fold=g.fold.iloc[0],
                                   gain_pct=gain(g), vs_shift_pct=gain(g,b="shifted"),
                                   donor_wins=int((g.matched < g.frozen).sum()),
                                   wins_both=int(((g.matched < g.frozen) & (g.matched < g.shifted)).sum()),
                                   without_pct=gain(x.drop(g.index))))
    by = pd.DataFrame(conditions)
    consistency = []
    for name, g in data.groupby("condition"):
        p = by[by.condition == name]
        # Same donors recur across seeds and precisions. Count concordance, not replicates.
        consistency.append(dict(condition=name, fold=g.fold.iloc[0],
                                pooled_wins=int((p.gain_pct > 0).sum()),
                                pooled_both=int(((p.gain_pct>0) & (p.vs_shift_pct>0)).sum()),
                                donor_comparisons_won=int((g.matched < g.frozen).sum()),
                                all_donors_all_runs=bool((g.matched < g.frozen).all()),
                                median_pct=p.gain_pct.median(), min_pct=p.gain_pct.min(),
                                max_pct=p.gain_pct.max()))
    donors = []
    for d, g in design.groupby("donor"):
        peers = design[(design.donor != d) & design.condition_id.isin(g.condition_id)]
        if len(peers) != 2*len(g):
            raise ValueError("Missing peers")
        donors.append(dict(donor=d, pairs=len(g), cells=g.cells.sum(), mean_cells=g.cells.mean(),
                           agreement=agree(g), peer_agreement=agree(peers),
                           disagreement=g.disagreement.mean(), peer_disagreement=peers.disagreement.mean(),
                           energy_share=g.energy.sum()/design.energy.sum(),
                           support_share=g.support.sum()/design.support.sum()))
    return dict(endpoint=pd.DataFrame(rows), quality=pd.DataFrame(donors),
                rotation=pd.DataFrame(influence), baselines=pd.DataFrame(baselines),
                condition_detail=by, consistency=pd.DataFrame(consistency),
                validation_pairs=data)


def run(folder, dest, report_file=None):
    folder, dest = Path(folder), Path(dest)
    archive = Path(report_file) if report_file is not None else folder/REPORT
    snap, layers, meta = folder/SNAPSHOT, folder/vs.LAYER_FILE, folder/"meta.tsv"
    blocks, coverage, labels, kernel = vs.inputs(snap, layers)
    paired, settings = report(archive, labels)
    counts = vs.support(meta, coverage, labels)
    with np.load(snap, allow_pickle=False) as a:
        docs = dict(zip(labels, a["docs"].tolist(), strict=True))
    graph = uc.describe(labels, docs)
    design_table = design(blocks, labels, counts, kernel, graph)
    tables = summary(attach(paired, design_table), design_table)
    dest.mkdir(parents=True, exist_ok=False)
    for name, df in tables.items():
        df.to_csv(dest/(name+".csv"), index=False)
    manifest = dict(files={f.name: vs.q.checksum(f) for f in (snap, layers, meta, archive)},
                    endpoint=settings["endpoint"], device=settings["device"], revision=settings["revision"],
                    outer_scored=False, refitted_adapters=False, numpy=np.__version__, pandas=pd.__version__)
    (dest/"run.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return tables


def plot(endpoint_table):
    """Descriptive marks for the four configurations. No independence assumption."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    fields = [("gain_pct", "Original pooling"), ("without_d3_pct", "Exclude donor 3 scores"),
              ("without_f1_d3_pct", "Exclude fold 1 / donor 3"),
              ("equal_rotation_pct", "Equal weight per rotation"),
              ("support_pct", "Weight by cell counts"),
              ("equal_pair_pct", "Normalize each pair")]
    runs = endpoint_table.sort_values(RUN).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10.8, 5.8))
    fig.subplots_adjust(left=.275, right=.95, top=.73, bottom=.20)
    ink = "#19354a"
    fig.text(.035,.91,"Does fine-tuning improve on frozen CellGemma?",fontsize=18,
             fontweight="bold", color=ink)
    fig.text(.035,.845,"Day 7 validation    /    Step 64    /    22 conditions across four donors",
             fontsize=11,color="#506774")
    for y, (k, title) in enumerate(fields):
        if y % 2 == 0:
            ax.axhspan(y-.48,y+.48,color="#f0f5f7",zorder=0)
    ax.axvline(0, color=ink,lw=1.15,zorder=1)
    for i, r in runs.iterrows():
        color = "#007a79" if r["mode"] == "nf4" else "#99501b"
        name = ("NF4" if r["mode"] == "nf4" else "BF16") + "  " + str(r["seed"])
        ax.scatter([r[k] for k,_ in fields], np.arange(len(fields))+(i-1.5)*.145,
                   facecolor=color if r["seed"]==2301 else "white", edgecolor=color,
                   linewidths=1.5, s=44, marker="o" if r["mode"]=="nf4" else "s",
                   zorder=3, label=name)
    ax.set_yticks(range(len(fields)), [v for k,v in fields])
    ax.set_ylim(len(fields)-.47,-.53)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_: f"{v:.4f}%" if v else "0"))
    ax.grid(axis="x", color="#dce6ea", lw=.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=9, colors=ink, labelsize=10)
    ax.legend(loc="lower left", bbox_to_anchor=(-.01,1.01), ncol=4, frameon=False,
              columnspacing=1.8, handletextpad=.35, borderaxespad=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.text(.275,.085,"Higher RMSE", fontsize=10, color="#99501b",weight="bold")
    fig.text(.95,.085,"Lower RMSE", ha="right",fontsize=10,color="#007a79",weight="bold")
    fig.text(.035,.025,"RMSE reduction relative to the same frozen model (%)    /    Each row reuses the same validation predictions.",
             fontsize=9,color="#506774")
    return fig
