"""Known-condition prediction across held-out donors in the public day-7 IN cohort."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from . import donor_agreement as a, donor_audit as da, screen_files as files

SEED = 1616
DRAWS = 10_000


def contrasts(x, cells, blocks, labels, mask):
    """One mean difference per block and condition, using that block's NT pool."""
    if (x.shape != (len(cells), len(mask)) or not cells.index.is_unique
            or not mask.any() or len(set(labels)) != len(labels) or da.CONTROL in labels):
        raise ValueError("Review the selected cells, feature mask and condition labels")
    groups = cells.groupby(["donor", "batch", "condition"]).indices
    keys = {(d, b, label) for d, b in blocks for label in [da.CONTROL, *labels]}
    if set(groups) != keys or min(map(len, groups.values())) < 10:
        raise ValueError("Incomplete or unexpected donor, batch or control coverage")
    out, counts = [], []
    donors = sorted({d for d, _ in blocks})
    for d, b in blocks:
        def profile(label):
            return np.asarray(x[groups[d, b, label]].mean(axis=0)).ravel()[mask]
        nt = profile(da.CONTROL)
        out.append([profile(label) - nt for label in labels])
        sizes = [len(groups[d, b, label]) for label in labels]
        counts.append(dict(donor=donors.index(d)+1, batch=b, controls=len(groups[d, b, da.CONTROL]),
                           cells=sum(sizes), min_cells=min(sizes), max_cells=max(sizes)))
    return np.asarray(out), pd.DataFrame(counts)


def prepare(root, fetch=False, *, with_controls=False):
    folder = Path(root) / "cache" / "ucsc_tf_screen"
    if not fetch and not (folder / "meta.tsv").is_file():
        raise FileNotFoundError("Missing UCSC metadata. Check the cache or enable fetch.")
    raw, frame, _, plans = a.load_metadata(root)
    blocks, labels = plans["IN"]
    selected = a.select(raw, frame, {"IN": (blocks, labels + [da.CONTROL])})
    hashes = {"meta.tsv": da.SHA}
    for name, spec in files.FILES.items():
        path = folder / name
        if fetch and not path.is_file():
            files.fetch(folder, name)
        hashes[name] = files.verify(path, spec)
    ids, mask, masked = files.axes(folder, raw, set(frame.condition) - {da.CONTROL})
    if (len(ids), masked) != a.EXPECTED or mask.sum() != 38549 or len(selected) != 6222:
        raise ValueError("Check UCSC release and day-7 cohort")
    keep = ids.isin(selected.index)
    order = ids[keep]
    x = files.read_matrix(folder / "matrix.mtx.gz", len(mask), keep)
    x, info = files.normalized(x, raw.set_index("cellId").loc[order])
    if info["units"] != "integer counts":
        raise ValueError("Unexpected units for the reviewed release")
    y, coverage = contrasts(x, selected.loc[order], blocks, labels, mask)
    if (coverage.cells.sum(), coverage.controls.sum()) != (5361, 861):
        raise ValueError("Unexpected number of condition or NT cells")
    info.update(sha256=hashes, masked_symbols=masked, scored_genes=int(mask.sum()),
                source=da.URL, conditions=len(labels), donors=4, annotation="IN", day="D7")
    if with_controls:
        groups = selected.loc[order].groupby(["donor", "batch", "condition"]).indices
        controls = np.stack([np.asarray(x[groups[d, b, da.CONTROL]].mean(axis=0)).ravel()[mask]
                             for d, b in blocks])
        return y, coverage, info, controls
    return y, coverage, info


def weight(gram):
    """Constrained least-squares scale from inner leave-one-donor-out predictions."""
    n = gram.shape[-1]
    if n < 2 or gram.shape[-2] != n:
        raise ValueError("Need a square training Gram matrix with multiple donors")
    total = gram.sum(axis=(-1, -2))
    diag = np.trace(gram, axis1=-2, axis2=-1)
    # Each donor is regressed on the mean of the other n-1 donors.
    den = (n-2)*total + diag
    num = (n-1)*(total-diag)
    return np.clip(np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den > 0), 0., 1.)


def fit(train):
    """Fit only on the outer training donors. All inputs are control-relative."""
    if train.ndim != 3 or len(train) < 3 or not np.isfinite(train).all():
        raise ValueError("Expected finite training donors x conditions x genes")
    shared = train.mean(axis=1, keepdims=True)
    specific = train - shared

    def scale(x):
        flat = x.reshape(len(x), -1)
        return float(weight(flat @ flat.T))

    common_w, specific_w = scale(shared), scale(specific)
    same = train.mean(axis=0)
    avg = np.broadcast_to(shared.mean(axis=0), same.shape)
    shrunk = common_w * avg
    return dict(no_change=np.zeros_like(same), train_mean=avg, condition_mean=same,
                shrunk_mean=shrunk, ridge=shrunk + specific_w * specific.mean(axis=0)), (common_w, specific_w)


def folds(y, coverage, strict):
    """In the strict sensitivity analysis score each test batch separately."""
    donors = coverage.donor.to_numpy()
    batches = coverage.batch.to_numpy()
    people = np.unique(donors)
    if (len(y) != 8 or len(donors) != 8 or len(people) != 4
            or coverage.duplicated(["donor", "batch"]).any()
            or not all((donors == d).sum() == 2 for d in people)):
        raise ValueError("Expected two distinct batches per donor for four donors")
    for held in people:
        for b in (sorted(batches[donors == held]) if strict else ["both"]):
            test = donors == held
            train = donors != held
            if strict:
                test &= batches == b
                train &= batches != b
            keep = [train & (donors == d) for d in people if d != held]
            if not all(k.any() for k in keep):
                raise ValueError("Missing training donor")
            x = np.stack([y[k].mean(axis=0) for k in keep])
            yield int(held), b, x, y[test].mean(axis=0)


def row_corr(x, y):
    a = x - x.mean(axis=1, keepdims=True)
    b = y - y.mean(axis=1, keepdims=True)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.divide((a*b).sum(axis=1), den, out=np.full(len(x), np.nan), where=den > 0)


def score(pred, observed):
    """Return one row per condition. Signed hits require a nonzero change on both sides."""
    if pred.shape != observed.shape or pred.ndim != 2 or pred.shape[1] < 200:
        raise ValueError("Expected aligned profiles with at least 200 genes")
    valid = np.ptp(pred, axis=1) > 0
    result = dict(mse=((pred - observed)**2).mean(axis=1), pearson=row_corr(pred, observed),
                  spearman=row_corr(rankdata(pred, axis=1), rankdata(observed, axis=1)))
    for k in (100, 200):
        values = np.full(len(pred), np.nan)
        for i in np.flatnonzero(valid):
            def top(vector):
                return np.argsort(-np.abs(vector), kind="stable")[:k]
            common = np.intersect1d(top(pred[i]), top(observed[i]), assume_unique=True)
            values[i] = np.sum(pred[i, common] * observed[i, common] > 0)
        result[f"hits_{k}"] = values
    return pd.DataFrame(result)


def summarize(scores, keys):
    table = scores.groupby(keys, sort=False).agg(
        profiles=("mse", "size"), mse=("mse", "mean"), pearson=("pearson", "mean"),
        spearman=("spearman", "mean"), n_corr=("pearson", "count"),
        hits_100=("hits_100", "mean"), hits_200=("hits_200", "mean")).reset_index()
    table["rmse"] = np.sqrt(table.mse)
    group = keys[:-1]
    for model in ("no_change", "train_mean", "shrunk_mean"):
        ref = table.rmse.where(table.model.eq(model)).groupby([table[k] for k in group]).transform("max")
        table["gain_vs_" + model] = ref - table.rmse
    return table


def evaluate(y, coverage):
    profiles, weights, breadth = [], [], []
    for analysis in ("donor", "exclude_batch"):
        losses = {"no_change": [], "shrunk_mean": [], "ridge": []}
        for donor, batch, train, truth in folds(y, coverage, analysis == "exclude_batch"):
            predictions, (common, specific) = fit(train)
            weights.append(dict(analysis=analysis, donor=donor, test_batch=batch,
                                common_weight=common, condition_weight=specific))
            for name, pred in predictions.items():
                values = score(pred, truth)
                if name in losses:
                    losses[name].append(values.mse.to_numpy())
                profiles.append(values.assign(analysis=analysis, donor=donor,
                                              test_batch=batch, model=name))
        for reference in ("no_change", "shrunk_mean"):
            gains = np.mean(losses[reference], axis=0) - np.mean(losses["ridge"], axis=0)
            breadth.append(dict(analysis=analysis, reference=reference, conditions=len(gains),
                                improved=int((gains > 0).sum()), tied=int((gains == 0).sum()),
                                median_mse_gain=np.median(gains), mean_mse_gain=gains.mean(),
                                largest_two_share=(np.sort(gains)[-2:].sum()/gains.sum()
                                                   if gains.sum() > 0 else np.nan),
                                other_mean_mse_gain=np.sort(gains)[:-2].mean()))
    rows = pd.concat(profiles, ignore_index=True)
    return (summarize(rows, ["analysis", "model"]),
            summarize(rows, ["analysis", "donor", "model"]), pd.DataFrame(weights),
            pd.DataFrame(breadth))


def label_gains(grams):
    """Pooled MSE gain over shrunk_mean. Refit the specific scale in each fold."""
    n = grams.shape[-1]
    gains = []
    for held in range(n):
        keep = np.arange(n) != held
        train = grams[..., keep, :][..., :, keep]
        w = weight(train)
        cross = grams[..., held, keep].mean(axis=-1)
        norm = train.mean(axis=(-1, -2))
        gains.append(2*w*cross - w*w*norm)
    return np.mean(gains, axis=0)


def label_test(profiles, draws=DRAWS, seed=SEED):
    """One permutation per person across all outer and inner folds. Row zero is observed."""
    people, n, genes = profiles.shape
    if people != 4 or n < 2 or draws < 1:
        raise ValueError("Expected four donors, multiple conditions and positive draws")
    rng = np.random.default_rng(seed)
    z = profiles - profiles.mean(axis=1, keepdims=True)
    orders = [np.vstack([np.arange(n), rng.random((draws, n)).argsort(axis=1)]) for _ in z]
    grams = np.zeros((draws+1, people, people))
    for i in range(people):
        grams[:, i, i] = np.mean(z[i]**2)
    for i, j in combinations(range(people), 2):
        grid = z[i] @ z[j].T / genes
        col = np.take_along_axis(orders[j], orders[i].argsort(axis=1), axis=1)
        grams[:, i, j] = grams[:, j, i] = grid[np.arange(n), col].mean(axis=1)
    gains = label_gains(grams)
    wins = int(np.sum(gains[1:] >= gains[0]))
    return dict(mse_gain=gains[0], null_mean=gains[1:].mean(), null_p95=np.quantile(gains[1:], .95),
                draws=draws, ties_or_better=wins, p_mc=(wins+1)/(draws+1), seed=seed)


def report(y, coverage, info, dest):
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    if y.ndim != 3 or not np.isfinite(y).all() or y.shape[1:] != (info["conditions"], info["scored_genes"]):
        raise ValueError("Check profile dimensions or nonfinite values")
    summary, donors, weights, breadth = evaluate(y, coverage)
    pooled = np.stack([y[coverage.donor.to_numpy() == d].mean(0) for d in sorted(coverage.donor.unique())])
    test = label_test(pooled)
    observed = summary.loc[summary.analysis == "donor"].set_index("model")
    np.testing.assert_allclose(test["mse_gain"], observed.loc["shrunk_mean", "mse"] - observed.loc["ridge", "mse"],
                               rtol=1e-8, atol=1e-14)
    tables = dict(coverage=coverage, summary=summary, donors=donors, weights=weights, breadth=breadth,
                  permutation=pd.DataFrame([test]))
    for name, table in tables.items():
        table.to_csv(dest / (name + ".csv"), index=False)
    lines = ["16 | Known conditions across held-out donors, day-7 inhibitory neurons",
             "Four people and overlapping training folds. Outcomes are relative to same-block controls.",
             "Primary label test compares ridge with shrunk_mean. Positive gains favor the row model.",
             summary.drop(columns="mse").round(7).to_string(index=False), "",
             "Per-donor RMSE", donors.pivot(index=["analysis", "donor"], columns="model",
                                             values="rmse").round(7).to_string(), "",
             "Exploratory distribution of gains across conditions", breadth.to_string(index=False), "",
             "Donor-level permutation test of MSE gain", tables["permutation"].to_string(index=False),
             "No unseen-condition evaluation, external validation or CellGemma inference."]
    (dest / "review.txt").write_text("\n".join(lines)+"\n", encoding="utf8")
    record = dict(info, status="complete", seed=SEED, draws=DRAWS, primary="donor",
                  statistic="MSE(shrunk_mean) - MSE(ridge)", training_donors=3, test_donors=1)
    (dest / "manifest.json").write_text(json.dumps(record, indent=2)+"\n", encoding="utf8")
    return tables


def run(root, dest, *, fetch=False):
    return report(*prepare(root, fetch), dest)
