"""Notebook 25. CPU-only sensitivity analysis on the reviewed day-7 cohort.

The adapter report supports fold comparisons. Condition-level scores here
use a separate frozen kernel replay. No checkpoint or test scores are needed.
"""
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
from itertools import combinations, product
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from . import qlora_pilot as q, qlora_diagnostics as diag

LAYER_SHA = "96ea5a069a02933cd1128cd0a1d1773ee996a2a1da36c6aaa001486516935cdb"
LAYER_FILE = "layers_396683a8936926cc2e09_15.zip"
SEED = 2501


def gain(error, reference):
    if not (np.isfinite(error) and np.isfinite(reference) and error >= 0 and reference > 0):
        raise ValueError("Expected finite squared errors and a positive reference")
    return 100*(1-np.sqrt(error/reference))


def report(path):
    with ZipFile(path) as z:
        keys = ("settings.json", "curves.json", "summary.json")
        if (len(z.infolist()) != 3 or set(z.namelist()) != set(keys)
                or any(x.file_size > 2_000_000 for x in z.infolist())):
            raise ValueError("Expected the three aggregate JSON files")
        settings, records, summary = [json.loads(z.read(k)) for k in keys]
    expected = json.loads(json.dumps([asdict(s) for s in q.splits()]))
    if (settings["experiment"] != diag.EXPERIMENT or settings["splits"] != expected
            or settings["snapshot"] != q.SNAPSHOT or settings["revision"] != q.REVISION
            or settings["outer_scored"] is not False):
        raise ValueError("Incompatible validation design")
    calc = diag.summarize(records)
    if len(summary["curves"]) != len(calc):
        raise ValueError("Incomplete summary")
    for a, b in zip(calc, summary["curves"], strict=True):
        for k in a:
            if k == "mode":
                if a[k] != b[k]:
                    raise ValueError("Mode mismatch")
            else:
                np.testing.assert_allclose(a[k], b[k], rtol=1e-9, atol=1e-11)
    return records


def adapter_tables(records):
    by_fold, omitted = [], []
    for mode, seed in product(diag.MODES, q.SEEDS):
        rows = []
        for s in q.splits():
            def curve(control):
                return records[diag.arm_id(mode, s.fold, seed, control)]["curve"]
            a, b, control = curve(False)[0], curve(False)[-1], curve(True)[-1]
            rows.append(dict(mode=mode, seed=seed, fold=s.fold, donor=s.validation_donor+1,
                             n=len(s.validation), frozen_sse=a["val_sse"], fitted_sse=b["val_sse"],
                             shifted_sse=control["val_sse"], zero_sse=a["zero_sse"],
                             gain_pct=gain(b["val_sse"], a["val_sse"]),
                             gain_vs_shift_pct=gain(b["val_sse"], control["val_sse"])))
        full = sum(t["frozen_sse"] for t in rows)
        for t in rows:
            t["share_frozen_error_pct"] = 100*t["frozen_sse"]/full
        by_fold.extend(rows)
        for drop in [-1, 0, 1, 2, 3]:
            keep = [row for row in rows if row["fold"] != drop]
            fit, frozen, shifted = [sum(t[k] for t in keep)
                                    for k in ("fitted_sse", "frozen_sse", "shifted_sse")]
            omitted.append(dict(mode=mode, seed=seed, omitted_fold=drop,
                                n=sum(row["n"] for row in keep), gain_pct=gain(fit, frozen),
                                gain_vs_shift_pct=gain(fit, shifted)))
    return dict(adapter_folds=pd.DataFrame(by_fold), adapter_omissions=pd.DataFrame(omitted))


def inputs(snapshot, layers):
    if q.checksum(snapshot) != q.SNAPSHOT or q.checksum(layers) != LAYER_SHA:
        raise ValueError("Check day-7 aggregate and original frozen layer archive")
    with np.load(snapshot, allow_pickle=False) as a:
        blocks = a["y"].astype(float)
        labels = a["labels"].tolist()
        coverage = pd.DataFrame(json.loads(a["coverage"].item()))
    if (blocks.shape != (8, 22, 38549) or not np.isfinite(blocks).all()
            or coverage.donor.tolist() != [1,1,2,2,3,3,4,4]
            or coverage.duplicated(["donor", "batch"]).any() or len(set(labels)) != 22):
        raise ValueError("Unexpected cohort")
    with ZipFile(layers) as z:
        meta = json.loads(z.read("manifest.json"))
        payload = z.read("description.npz")
        if meta["revision"] != q.REVISION or sha256(payload).hexdigest() != meta["files"]["description.npz"]:
            raise ValueError("Invalid description cache")
        with np.load(BytesIO(payload), allow_pickle=False) as f:
            kernel = f["mean"][-1].astype(float)
    if (kernel.shape != (22,22) or not np.allclose(kernel, kernel.T)
            or not np.allclose(kernel.diagonal(), 1.) or np.linalg.eigvalsh(kernel).min() < -1e-7):
        raise ValueError("Invalid cosine kernel")
    return blocks, coverage, labels, kernel


def support(meta, coverage, labels):
    """Optional metadata-only cell counts aligned to the verified aggregate."""
    from . import donor_audit as da, donor_agreement as ag
    if q.checksum(meta) != da.SHA:
        raise ValueError("Unexpected UCSC metadata")
    raw = pd.read_csv(meta, sep="\t", dtype=str, keep_default_na=False, usecols=da.FIELDS)
    frame = da.prepare(raw)[0]
    blocks, names = ag.design(frame)[1]["IN"]
    if names != labels:
        raise ValueError("Condition ordering differs")
    donors = sorted({d for d, _ in blocks})
    size = frame.loc[(frame.day == "D7") & (frame.cell_type == "IN")].groupby(
        ["donor", "batch", "condition"]).size()
    counts = []
    for row in coverage.itertuples():
        d, b = donors[row.donor-1], row.batch
        values = [int(size[d, b, k]) for k in labels]
        if (size[d, b, da.CONTROL] != row.controls or sum(values) != row.cells
                or min(values) != row.min_cells or max(values) != row.max_cells):
            raise ValueError("Cell count drift")
        counts.append(values)
    return np.asarray(counts)


def ridge(kernel, train, query):
    """Kernel version of the pilot's unit-centered ridge. Fit centering on train only."""
    m = kernel[:, train].mean(axis=1)
    k = kernel-m[None,:]-m[:,None]+m[list(train)].mean()
    norm = np.sqrt(np.diag(k).clip(min=0))
    den = norm[:,None]*norm[None,:]
    k = np.divide(k, den, out=np.zeros_like(k), where=den>1e-12)
    w = np.linalg.solve(k[np.ix_(train, train)]+np.eye(len(train)), k[np.ix_(train, query)]).T
    return w-w.mean(axis=1, keepdims=True)


def products(x):
    """Block-condition inner products, averaged across the masked genes."""
    n, t, g = x.shape
    a = x.reshape(n*t, g)
    return (a @ a.T/g).reshape(n, t, n, t)


def predict(gram, kernel, fit, donor, train, query):
    """Condition-level MSE on a held donor. Only inner products are needed."""
    if donor in fit or set(train) & set(query) or len(fit) != 2 or len(set(fit)) != 2:
        raise ValueError("Require disjoint donor and condition sets")
    n = gram.shape[1]
    t, v = list(train), list(query)
    if len(t)<2 or not v:
        raise ValueError("Insufficient conditions")
    i, j = fit
    def centered(a,b):
        u = gram[a,:,b,:][np.ix_(t,t)]
        return np.trace(u)-u.sum()/len(t)
    den = centered(i,i)+centered(j,j)
    scale = np.clip(2*centered(i,j)/den, 0., 1.) if den > 0 else 0.
    w = scale*ridge(kernel, t, v)
    e = np.eye(n)[v]
    e[:, t] -= 1./len(t)
    test = gram[donor,:,donor,:]
    mu = sum(gram[a,:,b,:] for a,b in product(fit,repeat=2))/4
    cross = (gram[donor,:,i,:]+gram[donor,:,j,:])/2
    zero = ((e @ test)*e).sum(axis=1)
    sq = ((w @ mu[np.ix_(t,t)])*w).sum(axis=1)
    dot = ((e @ cross[:,t])*w).sum(axis=1)
    return zero+sq-2*dot, zero, scale


def frozen_tables(gram, kernel, labels, records, counts):
    """Rotate the validator within each original three-donor development set."""
    detail, match, omitted, sensitivity = [], [], [], []
    for s in q.splits():
        pool = (*s.train_donors, s.validation_donor)
        for d in pool:
            fit = [x for x in pool if x != d]
            e, zero, alpha = predict(gram, kernel, fit, d, s.train, s.validation)
            original = d == s.validation_donor
            for pos, k in enumerate(s.validation):
                detail.append(dict(fold=s.fold, donor=d+1, original=original, condition=labels[k],
                                   scale=alpha, mse=e[pos], zero=zero[pos], gain_pct=gain(e[pos],zero[pos]),
                                   cells=counts[2*d:2*d+2,k].sum() if counts is not None else np.nan))
            if original:
                rep = records[diag.arm_id("bf16", s.fold, q.SEEDS[0], False)]
                z = rep["curve"][0]
                np.testing.assert_allclose(zero.sum(), z["zero_sse"], rtol=3e-6)
                np.testing.assert_allclose(alpha, rep["calibration"], atol=1e-6)
                match.append(dict(fold=s.fold, donor=d+1, frozen_gain_pct=gain(e.sum(),zero.sum()),
                                  report_gain_pct=gain(z["val_sse"],z["zero_sse"]),
                                  rmse_gap=np.sqrt(e.mean())-np.sqrt(z["val_sse"]/len(e))))
            for k in s.validation:
                keep = np.array(s.validation) != k
                omitted.append(dict(fold=s.fold, donor=d+1, original=original, condition=labels[k],
                                    gain_all_pct=gain(e.sum(),zero.sum()),
                                    gain_without_pct=gain(e[keep].sum(),zero[keep].sum())))
        # Recalculate the training centroid, weights, calibration and scores
        # each time a condition is dropped from the original design.
        for k in range(len(labels)):
            t = [i for i in s.train if i != k]
            v = [i for i in s.validation if i != k]
            e, zero, _ = predict(gram, kernel, s.train_donors, s.validation_donor, t, v)
            sensitivity.append(dict(omitted=labels[k], fold=s.fold, n=len(v),
                                    error=e.sum(), reference=zero.sum()))
    by = pd.DataFrame(detail)
    grid = by.groupby(["fold","donor","original"],as_index=False).agg(
        error=("mse","sum"), reference=("zero","sum"), n=("condition","size"), scale=("scale","first"))
    grid["gain_pct"] = 100*(1-np.sqrt(grid.error/grid.reference))
    items = pd.DataFrame(sensitivity).groupby("omitted",as_index=False)[["n","error","reference"]].sum()
    items["gain_without_pct"] = 100*(1-np.sqrt(items.error/items.reference))
    ref = grid.loc[grid.original]
    items["gain_all_pct"] = gain(ref.error.sum(),ref.reference.sum())
    return dict(frozen_grid=grid, frozen_check=pd.DataFrame(match), frozen_conditions=by,
                frozen_validation_omissions=pd.DataFrame(omitted), frozen_refit_omissions=items)


def components(gram, donors):
    """Return the donor-averaged second moment and distinct-donor cross moment."""
    if len(set(donors)) < 2 or len(set(donors)) != len(donors):
        raise ValueError("Distinct donors required")
    var = np.mean([gram[i,:,i,:] for i in donors], axis=0)
    cov = np.mean([gram[i,:,j,:] for i,j in combinations(donors,2)], axis=0)
    return var, (cov+cov.T)/2


def centered_trace(k, ids):
    """Trace after re-centering on just the conditions in each row of ids."""
    ids = np.asarray(ids)
    return k.diagonal()[ids].sum(axis=-1)-k[ids[..., :, None],ids[..., None, :]].sum(axis=(-1,-2))/ids.shape[-1]


def fraction(var, cov, ids):
    den = centered_trace(var, ids)
    if np.any(den <= 0):
        raise ValueError("No measurable variance")
    return centered_trace(cov, ids)/den


def alignment_null(gram, draws):
    """Independently shuffle identities within each donor, keeping both batches together."""
    n = gram.shape[1]
    if draws < 1:
        raise ValueError("Positive number of draws required")
    rng = np.random.default_rng(SEED)
    perm = rng.random((draws,4,n)).argsort(axis=-1)
    h = np.eye(n)-1/n
    null = np.zeros(draws)
    for i,j in combinations(range(4),2):
        c = h @ gram[i,:,j,:] @ h
        null += c[perm[:,i],perm[:,j]].sum(axis=1)
    return null/(6*centered_trace(components(gram,range(4))[0],np.arange(n)))


def pairwise(block_gram, batches):
    """Concordance of equally weighted single captures, grouped by donor pair."""
    n = block_gram.shape[1]
    idx = np.arange(n)
    rows = []
    for a, b in combinations(range(len(batches)), 2):
        i, j = a//2, b//2
        same_lane = batches[a] == batches[b]
        kind = "within_donor" if i == j else ("across_same_batch" if same_lane else "across_different_batch")
        v, c = components(block_gram, [a,b])
        rows.append(dict(first=i+1, second=j+1, batch_a=batches[a], batch_b=batches[b],
                         kind=kind, fraction=fraction(v,c,idx)))
    pairs = pd.DataFrame(rows)
    means = pairs.groupby(["kind","first","second"],as_index=False).fraction.mean()
    summaries = means.groupby("kind").fraction.agg(["mean","min","max","size"]).reset_index()
    return pairs, summaries


def consistency(gram, labels, counts, draws):
    """Separate relative study-wide condition contributions from within-group repeatability."""
    v, c = components(gram,range(4))
    n = len(labels)
    ids = np.arange(n)
    h = np.eye(n)-1/n
    cv, vr = np.diag(h @ c @ h), np.diag(h @ v @ h)
    observed = fraction(v,c,ids)
    null = alignment_null(gram,draws)
    overall = dict(fraction=observed, draws=draws, null95=np.quantile(null,.95),
                   p_mc=(1+(null>=observed-1e-12).sum())/(draws+1))
    donors, conditions, groups = [], [], []
    for d in range(4):
        rest = [j for j in range(4) if j != d]
        var, cov = components(gram,rest)
        donors.append(dict(donor=d+1, fraction_without=fraction(var,cov,ids),
                           observed_variance=centered_trace(gram[d,:,d,:],ids)/n))
    subsets = {}
    for s in q.splits():
        ix = list(s.validation)
        size = len(ix)
        if size not in subsets:
            comb = np.asarray(list(combinations(range(n),size)))
            subsets[size] = fraction(v,c,comb)
        distribution = subsets[size]
        score = fraction(v,c,ix)
        groups.append(dict(fold=s.fold, donor=s.validation_donor+1, n=size,
                           within_group_fraction=score, all_subsets=len(distribution),
                           subsets_at_least_as_high=int((distribution >= score-1e-12).sum()),
                           median_same_size=float(np.median(distribution)),
                           covariance_share_pct=100*cv[ix].sum()/cv.sum(),
                           variance_share_pct=100*vr[ix].sum()/vr.sum()))
        for k in ix:
            keep = [j for j in ix if j != k]
            conditions.append(dict(fold=s.fold, condition=labels[k], fraction=cv[k]/vr[k],
                                   covariance_share_pct=100*cv[k]/cv.sum(),
                                   variance_share_pct=100*vr[k]/vr.sum(),
                                   fraction_without=fraction(v,c,ids[ids!=k]),
                                   within_group_without=fraction(v,c,keep),
                                   cells=int(counts[:,k].sum()) if counts is not None else np.nan))
    # Descriptive robustness check. Re-center after removing a condition, both
    # on the full cohort and with one donor excluded. This is not a test of model fit.
    crossed = []
    for d in range(4):
        var, cov = components(gram, [i for i in range(4) if i != d])
        for s in q.splits():
            ix = list(s.validation)
            full = fraction(var, cov, ix)
            for k in ix:
                without = fraction(var, cov, [j for j in ix if j != k])
                crossed.append(dict(fold=s.fold, omitted_donor=d+1, omitted_condition=labels[k],
                                    group_fraction=full, group_without=without))
    # Report all pairs so no selected pair can be mistaken for a planned comparison.
    pairs = [dict(first=labels[i], second=labels[j],
                  fraction_without=fraction(v,c,ids[(ids!=i)&(ids!=j)]))
             for i,j in combinations(ids,2)]
    return dict(reliability_crossed=pd.DataFrame(crossed), reliability_pair_omissions=pd.DataFrame(pairs),
                reliability=pd.DataFrame([overall]), reliability_donors=pd.DataFrame(donors),
                reliability_conditions=pd.DataFrame(conditions), reliability_groups=pd.DataFrame(groups))


def run(folder, dest, metadata=None, draws=9999):
    """Read only the named, local development files. Never request a model or study download."""
    folder, dest = Path(folder), Path(dest)
    snapshot, layers, report_file = [folder/name for name in
        ("day7_aggregate_inputs.npz", LAYER_FILE, "CellGemma_24_report.zip")]
    records = report(report_file)
    blocks, coverage, labels, kernel = inputs(snapshot, layers)
    counts = None if metadata is None else support(Path(metadata),coverage,labels)
    gram = products(blocks.reshape(4,2,*blocks.shape[1:]).mean(axis=1))
    pairs, summary = pairwise(products(blocks),coverage.batch.tolist())
    tables = dict(capture_pairs=pairs, capture_summary=summary,
                  **adapter_tables(records), **frozen_tables(gram,kernel,labels,records,counts),
                  **consistency(gram, labels, counts, draws))
    if counts is not None:
        donors = tables["reliability_donors"]
        donors["cells_all"] = counts.reshape(4,2,-1).sum(axis=(1,2))
        donors["controls"] = coverage.controls.to_numpy().reshape(4,2).sum(axis=1)
        panel = counts.reshape(4,2,-1).sum(axis=1)
        tables["cell_support"] = pd.DataFrame([
            dict(donor=i+1, condition=labels[j], fold=s.fold, original=i==s.validation_donor,
                 cells=panel[i,j], first_capture=counts[2*i,j], second_capture=counts[2*i+1,j])
            for i in range(4) for s in q.splits() for j in s.validation])
    dest.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        table.to_csv(dest/(name+".csv"),index=False)
    info = dict(report_sha256=q.checksum(report_file), day7_sha256=q.SNAPSHOT, layers_sha256=LAYER_SHA,
                metadata_sha256=None if metadata is None else q.checksum(Path(metadata)),
                seed=SEED, draws=draws, outer_scored=False, trained_condition_errors_available=False,
                numpy=np.__version__, pandas=pd.__version__)
    (dest/"run.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    return tables
