"""Measurement diagnostics for the locked public neuronal validation set."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import supervised as s

HALVES = 8
REPEATS = 32
REFERENCE = "20261212T185218349370Z"


def pooled(x):
    return s.n.expression(x.sum(axis=0, dtype=np.float64))


class Samples:
    """Keep only control counts and validation half-sums in memory."""
    def __init__(self, repeats=HALVES):
        self.rng = np.random.default_rng(2026)
        self.repeats = repeats
        self.controls = {}
        self.parts = {}
        self.sizes = []

    def __call__(self, batch, target, x):
        if target == "CONTROL":
            self.controls[batch] = x
            return
        h = x.shape[0] // 2
        self.sizes.append(dict(batch=batch, cells=x.shape[0], per_half=h))
        runs = []
        for _ in range(self.repeats):
            ids = self.rng.permutation(x.shape[0])[:2*h]
            runs.append([pooled(x[ids[:h]]), pooled(x[ids[h:]])])
        self.parts[batch, target] = np.array(runs)

    def controls_for(self, seed):
        # Use the same permutation order as 06. Drop one training control if odd.
        rng = np.random.default_rng(seed)
        out = []
        for b in s.BATCHES:
            x = self.controls[b]
            a, v = np.array_split(rng.permutation(x.shape[0]), 2)
            out.append([pooled(x[a[:len(v)]]), pooled(x[v])])
        return np.stack(out, axis=1)


def centered(x):
    """Subtract the target average separately in each batch or half."""
    return x - x.mean(axis=0, keepdims=True, dtype=np.float64)


def unit(x):
    z = x - x.mean(axis=-1, keepdims=True, dtype=np.float64)
    length = np.linalg.norm(z, axis=-1, keepdims=True)
    if np.any(length == 0) or not np.isfinite(length).all():
        raise ValueError("Cannot measure correlations on constant or invalid profiles")
    return z / length


def summarize_grid(grid):
    """Compare same-label pairs to other labels. Split first-place credit over ties."""
    n = len(grid)
    matched = grid.diagonal()
    other = (grid.sum() - matched.sum()) / (n*(n-1))
    def top(m):
        best = m == m.max(axis=1, keepdims=True)
        return np.mean(best.diagonal() / best.sum(axis=1))
    return dict(same_r=matched.mean(), other_r=other, gap=matched.mean() - other,
                top1=(top(grid) + top(grid.T))/2, chance=1/n)


def permutation_test(grids, pairs, draws, seed):
    """One random relabeling per batch, reused across all incident pairs."""
    rng = np.random.default_rng(seed)
    n = len(grids[0])
    if n < 2 or draws < 1 or len(pairs) != len(grids):
        raise ValueError("Need multiple targets, matching grids and positive draws")
    labels = {idx: rng.random((draws, n)).argsort(axis=1)
              for idx in sorted({i for pair in pairs for i in pair})}
    ordered = np.arange(n)[None, :]
    score = np.zeros(draws)
    observed = 0.
    for m, (i,j) in zip(grids, pairs):
        # Gather in row order so ties, including identity assignments, stay ties.
        col = np.take_along_axis(labels[j], labels[i].argsort(axis=1), axis=1)
        score += m[ordered, col].mean(axis=1)
        observed += m.diagonal().mean()
    score /= len(grids)
    observed /= len(grids)
    wins = int(np.sum(score >= observed))
    return dict(draws=draws, null_r=score.mean(), null_p95=np.quantile(score,.95),
                ties_or_better=wins, p_mc=(1+wins)/(draws+1))


def agreement(data, samples, keep, draws):
    val = data.treated["validation"][..., keep].astype(float)
    split = val - data.controls["split"][1][:, keep]
    shared = val - data.controls["shared"][1][:, keep]
    relative = centered(val)
    n_batches = len(s.BATCHES)
    pairs = list(combinations(range(n_batches),2))
    details, totals = [], []

    def report(label, grids, edges):
        scores = [summarize_grid(g) for g in grids]
        for (i, j), row in zip(edges, scores):
            pair = (s.BATCHES[i] + " vs " + s.BATCHES[j] if label != "within_halves"
                    else s.BATCHES[i//2])
            details.append(dict(analysis=label, pair=pair, **row))
        totals.append(dict(analysis=label, **pd.DataFrame(scores).mean().to_dict(),
                           **permutation_test(grids, edges, draws, 2048)))

    for name, values in [("cross_centered", relative), ("cross_split", split),
                         ("cross_shared", shared)]:
        z = unit(values)
        report(name, [z[:,i] @ z[:,j].T for i,j in pairs], pairs)

    within = []
    for b in s.BATCHES:
        grids = []
        for rep in range(samples.repeats):
            halves = np.stack([samples.parts[b,t][rep] for t in data.validation])[..., keep]
            z = unit(centered(halves))
            grids.append(z[:,0] @ z[:,1].T)
        within.append(np.mean(grids,axis=0))
    # Aggregate repeated splits before permutation. Each batch gets one mapping.
    report("within_halves", within, [(2*i,2*i+1) for i in range(n_batches)])

    references = []
    for j, b in enumerate(s.BATCHES):
        truth = relative[:,j]
        ref = np.delete(relative, j, axis=1).mean(axis=1)
        r = summarize_grid(unit(ref) @ unit(truth).T)
        zero = np.sqrt((truth**2).mean(axis=1)).mean()
        same = np.sqrt(((truth-ref)**2).mean(axis=1)).mean()
        references.append(dict(batch=b, zero_rmse=zero, repeat_rmse=same,
                               gain_zero=zero-same, **r))
    return dict(agreement=pd.DataFrame(totals), batch_pairs=pd.DataFrame(details),
                repeat_reference=pd.DataFrame(references))


def error_row(mode, seed, treated, predictions, ctrls):
    a, v = ctrls
    observed = treated - v
    values = {"no_change": np.sqrt(np.mean(observed**2, axis=-1)).mean()}
    for name, pred in predictions.items():
        # An intercept makes translating all training responses by -a exact.
        values[name] = np.sqrt(np.mean((observed - (pred - a))**2, axis=-1)).mean()
    return dict(mode=mode, seed=seed, **values,
                mean_gain=values["no_change"]-values["train_mean"],
                ridge_gain=values["train_mean"]-values["text_ridge"],
                observed_r=s.consistency(observed).mean())


def controls(data, samples, keep, repeats):
    x, v = s.text_features(data.train, data.validation, data.descriptions)
    weights = s.ridge_weights(x, v)
    treated = data.treated["validation"][..., keep].astype(float)
    models = s.predict(data.treated["train"][..., keep].astype(float), weights)
    del models["no_change"]
    def row(mode, seed, ctrl):
        return error_row(mode, seed, treated, models, [c[:,keep] for c in ctrl])
    replay = [row("06_" + mode, s.SEED, ctrl) for mode,ctrl in data.controls.items()]
    runs = []
    for seed in range(s.SEED, s.SEED + repeats):
        a, b = samples.controls_for(seed)
        runs.append(row("disjoint", seed, (a,b)))
        runs.append(row("reused", seed, (b,b)))
    frame = pd.DataFrame(runs)
    metrics = ["no_change","train_mean","text_ridge","mean_gain","ridge_gain","observed_r"]
    summaries = []
    for mode, group in frame.groupby("mode"):
        for m in metrics:
            vals = group[m]
            summaries.append(dict(mode=mode, metric=m, median=vals.median(),
                                  p05=vals.quantile(.05), p95=vals.quantile(.95)))
    diff = (frame[frame["mode"]=="reused"].set_index("seed").mean_gain -
            frame[frame["mode"]=="disjoint"].set_index("seed").mean_gain)
    impact = pd.DataFrame([dict(seeds=repeats, median_change=diff.median(), p05=diff.quantile(.05),
                                p95=diff.quantile(.95), positive=int((diff > 0).sum()))])
    return dict(replay=pd.DataFrame(replay), sensitivity=pd.DataFrame(summaries),
                control_runs=frame, reuse_effect=impact)

def verify_reference(root, replay):
    folder = Path(root)/"supervised"/"baselines"/REFERENCE
    if not folder.exists():
        return "06 report absent. Reconstructed baseline only."
    info = json.loads((folder/"manifest.json").read_text(encoding="utf8"))
    path = folder/"summary.csv"
    if (info["status"] != "complete" or info["plan_sha256"] != s.PLAN_SHA
            or info["tables"]["summary"] != s.digest(path) or info["revision"] != s.REVISION):
        raise ValueError("Saved 06 report failed verification")
    summary = pd.read_csv(path)
    for r in replay.itertuples():
        selected = summary[(summary.panel=="masked") & (summary.controls==r.mode[3:])]
        expected = selected.set_index("model").rmse
        names = ["no_change","train_mean","text_ridge"]
        actual = [getattr(r,k) for k in names]
        if not np.allclose(expected.loc[names], actual, atol=1e-6, rtol=0):
            raise ValueError("Reconstructed baseline does not agree with notebook 06")
    return "Verified all six masked RMSE values against the original 06 report."


def run(root, dest, environment=None):
    state, plan = s.locked_plan(root)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    record = dict(audit=s.AUDIT_ID, plan_sha256=s.PLAN_SHA, revision=s.REVISION, study=s.STUDY,
                  checksum=state["studies"][s.STUDY]["checksum"], hgnc_sha256=state["hgnc_sha256"],
                  evaluated="validation", environment=environment, control_repeats=REPEATS,
                  half_repeats=HALVES, draws=s.DRAWS, first_control_seed=s.SEED, half_seed=2026,
                  shuffle_seed=2048, primary="cross_centered", baseline=REFERENCE)

    def checkpoint(status):
        record["status"] = status
        (dest/"manifest.json").write_text(json.dumps(record,indent=2),encoding="utf8")

    checkpoint("reading development data")
    samples = Samples(HALVES)
    print("Reading public study and splitting validation cells", flush=True)
    data = s.load_inputs(root, state, plan, observe=samples)
    excluded = set(data.train + data.validation)
    keep = np.array([g not in excluded for g in data.genes])
    record.update(scored_genes=int(keep.sum()), validation_targets=len(data.validation))
    size = pd.DataFrame(samples.sizes).groupby("batch").agg(
        min_half=("per_half","min"), median_half=("per_half","median")).reset_index()
    size["controls_per_arm"] = [samples.controls[b].shape[0]//2 for b in size.batch]
    checkpoint("control comparisons")
    print("Checking the original baselines and same-size control comparisons", flush=True)
    tables = controls(data, samples, keep, REPEATS)
    record["reference_check"] = verify_reference(root, tables["replay"])
    print(record["reference_check"], flush=True)
    checkpoint("agreement")
    print("Measuring agreement and running label permutations", flush=True)
    tables.update(agreement(data, samples, keep, s.DRAWS), group_sizes=size)
    s.audit.write_tables(dest, tables)
    record["tables"] = {name:s.digest(dest/(name+".csv")) for name in tables}
    lines = ["06B | GSE152988 | validation only", "Plan SHA-256 " + s.PLAN_SHA,
             record["reference_check"], f"Scored genes {keep.sum()}",
             "Each control comparison uses equal group sizes. Ranges describe repeated splits.",
             "The repeated-target reference requires measurements of those same targets.",
             "The primary label test is cross_centered. Other comparisons are exploratory."]
    for name in ["group_sizes", "replay", "sensitivity", "reuse_effect", "agreement",
                 "batch_pairs", "repeat_reference"]:
        lines.extend(["", name, tables[name].to_string(index=False, float_format="%.7f")])
    (dest/"review.txt").write_text("\n".join(lines) + "\n", encoding="utf8")
    record["review_sha256"] = s.digest(dest/"review.txt")
    checkpoint("complete")
    return tables
