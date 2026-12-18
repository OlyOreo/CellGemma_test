"""CPU baselines for the locked, public GSE152988 development split only."""
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import rankdata

from . import diagnostics, neuronal as n, supervised_audit as audit, zero_shot as zs
from .core import check_counts
from .data import digest

STUDY = "GSE152988"
AUDIT_ID = "20261212T184107426630Z"
PLAN_SHA = "c34314bf10762e2785161c52b1d0c9b45b16fa4e7bf9657cfcddf0fac315c7d3"
REVISION = "6212145e0131d3744171739ea5232afc6aaa7c76"
SIZES = {"train": 112, "validation": 28, "holdout": 36}
BATCHES = ("1", "2", "3", "4")
PANEL_SIZE = 17148
SEED = 42
ALPHA = 1.0
DRAWS = 10000


def locked_plan(root):
    root = Path(root)
    folder = root / "supervised" / "audits" / AUDIT_ID
    path = folder / "plan.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Mount the Drive containing the saved Notebook 05 audit at {folder}")
    state = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    if (digest(path) != PLAN_SHA or state["plan_sha256"] != PLAN_SHA
            or state["primary"] != STUDY or state["status"] != "complete"
            or state["revision"] != REVISION or state["warnings"]
            or state["min_features"] != 200 or state["min_cells"] != 10):
        raise ValueError("Expected the verified 05 plan, revision and QC settings")
    plan = pd.read_csv(path, dtype={"batch": str}, keep_default_na=False)
    p = plan[plan.study == STUDY].copy()
    seen, _, warnings = audit.prior_runs(root / "approach_a")
    seen.update(state["seen"])
    if warnings or set(p.loc[p.role != "train", "target"]) & seen:
        raise ValueError("Review unreadable runs or newly exposed evaluation targets")
    if (set(p.role) != set(SIZES) or set(p.batch) != set(BATCHES)
            or p.duplicated(["target", "batch"]).any()
            or not p.groupby("target").role.nunique().eq(1).all()
            or not p.groupby("target").size().eq(len(BATCHES)).all()
            or p.groupby("role").target.nunique().to_dict() != SIZES
            or not p.target.map(zs.partition).eq(p.partition).all()
            or not (p.partition.eq("holdout") == p.role.eq("holdout")).all()):
        raise ValueError("Expected the complete, target-disjoint primary grid")
    return state, p[p.role.isin(["train", "validation"])].copy()


@dataclass
class Inputs:
    genes: tuple
    train: list
    validation: list
    treated: dict
    controls: dict
    control_sizes: pd.DataFrame
    descriptions: dict


def aggregate(plan, counts, obs, symbols, ref, coding, *, observe=None, training_controls=None):
    """Filter by label before QC. Never aggregate a held-out treatment row."""
    train, valid = [sorted(plan.loc[plan.role == role, "target"].unique().tolist())
                    for role in ("train", "validation")]
    active = set(train + valid)
    if (set(plan.role) != {"train", "validation"} or set(train) & set(valid)
            or any(zs.partition(t) != "development" for t in active)):
        raise ValueError("Only disjoint development targets can enter aggregation")
    if (counts.shape != (len(obs), len(symbols)) or
            pd.MultiIndex.from_arrays([obs.batch, obs.index]).has_duplicates):
        raise ValueError("Check input dimensions and unique cell IDs")
    cols, genes = n.align(symbols, ref, coding)
    if len(genes) != PANEL_SIZE:
        raise ValueError("Feature coverage changed since audit")
    label = obs.perturbation.astype("string").fillna("").str.strip().str.upper()
    idx = np.flatnonzero(label.isin(active | {"CONTROL"}).to_numpy())
    x = check_counts(sparse.csr_matrix(counts, copy=False)[idx][:, cols])
    x.eliminate_zeros()
    passed = np.diff(x.indptr) >= 200
    groups = pd.DataFrame(dict(batch=obs.batch.iloc[idx].astype(str).str.strip().to_numpy(),
                               label=label.iloc[idx].to_numpy(), row=np.arange(len(idx))))
    rows = {k: v.row.to_numpy() for k, v in groups[passed].groupby(["batch", "label"])}
    planned = plan.set_index(["batch", "target"])
    if not planned.index.is_unique:
        raise ValueError("Duplicate planned comparisons")

    def pooled(ids):
        return n.expression(x[ids].sum(axis=0, dtype=np.float64))

    treated = {role: [] for role in ("train", "validation")}
    controls = {"split": ([], []), "shared": ([], [])}
    sizes, rng = [], np.random.default_rng(SEED)
    for b in BATCHES:
        ctrl = rows[b, "CONTROL"]
        counts_for_batch = plan.loc[plan.batch == b, "controls"]
        if not counts_for_batch.eq(len(ctrl)).all() or len(ctrl) < 20:
            raise ValueError("Control count changed or insufficient for two control subsets")
        if observe is not None:
            observe(b, "CONTROL", x[ctrl])
        a, v = np.array_split(rng.permutation(ctrl), 2)
        if training_controls is not None:
            training_controls(b, x[a])
        sizes.append(dict(batch=b, all_controls=len(ctrl), train_controls=len(a),
                          validation_controls=len(v), reused_in_split=len(np.intersect1d(a, v))))
        full = pooled(ctrl)
        for mode, first, second in [("split", pooled(a), pooled(v)), ("shared", full, full)]:
            controls[mode][0].append(first)
            controls[mode][1].append(second)
        for role, names in [("train", train), ("validation", valid)]:
            items = []
            for t in names:
                ids = rows[b, t]
                if len(ids) != planned.at[(b, t), "treated"] or len(ids) < 10:
                    raise ValueError("Treated cell counts changed since audit")
                if observe is not None and role == "validation":
                    observe(b, t, x[ids])
                items.append(pooled(ids))
            treated[role].append(np.stack(items))
    return Inputs(genes, train, valid,
                  {k: np.stack(v, axis=1) for k, v in treated.items()},
                  {k: tuple(np.stack(z) for z in v) for k, v in controls.items()},
                  pd.DataFrame(sizes), {t: ref.descriptions[t] for t in active})


def load_inputs(root, state, plan, *, observe=None, training_controls=None):
    cache = Path(root) / "supervised" / "cache"
    coding, hgnc = n.coding_genes(cache)
    if hgnc != state["hgnc_sha256"]:
        raise ValueError("HGNC differs from the saved audit. Restore its reference cache.")
    ref, _ = diagnostics.reference(REVISION, controls=False)
    x, obs, symbols, checksum = n.public_study(STUDY, cache)
    if checksum != state["studies"][STUDY]["checksum"]:
        raise ValueError("Study checksum differs from audit")
    return aggregate(plan, x, obs, symbols, ref, coding, observe=observe,
                     training_controls=training_controls)


def text_features(train, valid, descriptions):
    """Log term frequency, smoothed IDF and L2 normalization. Fit only on train."""
    docs = [Counter(re.findall(r"[a-z0-9]+", descriptions[t].lower())) for t in train + valid]
    df = Counter(word for doc in docs[:len(train)] for word in doc)
    vocab = {w: j for j, w in enumerate(sorted(w for w in df if 2 <= df[w] < len(train)))}
    if not vocab:
        raise ValueError("No shared informative training terms in reference descriptions")
    rows, cols, weights = [], [], []
    for i, doc in enumerate(docs):
        for word, count in doc.items():
            if word in vocab:
                rows.append(i)
                cols.append(vocab[word])
                weights.append((1 + np.log(count)) * (1 + np.log((1 + len(train))/(1 + df[word]))))
    x = sparse.csr_matrix((weights, (rows, cols)), shape=(len(docs), len(vocab)))
    norms = np.sqrt(x.multiply(x).sum(axis=1)).A1
    x = x.multiply((1 / np.where(norms > 0, norms, 1))[:, None]).tocsr()
    return x[:len(train)], x[len(train):]


def ridge_weights(x, v, alpha=ALPHA):
    """Dual linear ridge with unpenalized intercept, one row per distinct target."""
    if alpha <= 0:
        raise ValueError("A positive ridge penalty is required")
    k = (x @ x.T).toarray()
    q = (v @ x.T).toarray()
    def center(matrix):
        return matrix - matrix.mean(axis=1, keepdims=True) - k.mean(axis=0) + k.mean()
    return np.linalg.solve(center(k) + alpha * np.eye(len(k)), center(q).T).T


def predict(y_train, weights):
    # Axes are target, batch and gene. Each batch has its own fitted output coefficients.
    mean = y_train.mean(axis=0, dtype=np.float64)
    baseline = np.broadcast_to(mean, (len(weights), *mean.shape))
    residual = (y_train - mean).reshape(len(y_train), -1)
    fitted = baseline + (weights @ residual).reshape(baseline.shape)
    return {"no_change": np.zeros_like(fitted), "train_mean": baseline, "text_ridge": fitted}

def corr(a, b):
    a = a - a.mean(axis=-1, keepdims=True)
    b = b - b.mean(axis=-1, keepdims=True)
    norm = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.divide((a*b).sum(axis=-1), norm, out=np.full(norm.shape, np.nan), where=norm > 0)


def consistency(values):
    return np.mean([corr(values[:, i], values[:, j])
                    for i, j in combinations(range(values.shape[1]), 2)], axis=0)


def signed(x, k):
    """Encode k positive and k negative genes as disjoint column indices."""
    order = np.argsort(x, axis=-1, kind="stable")
    if (x.shape[-1] < 2*k or (np.take_along_axis(x, order[..., :k], -1) >= 0).any()
            or (np.take_along_axis(x, order[..., -k:], -1) <= 0).any()):
        return None
    return np.concatenate([order[..., -k:], x.shape[-1] + order[..., :k]], axis=-1)


def hit_grid(pred, truth, k):
    a, b = signed(pred, k), signed(truth, k)
    if a is None or b is None:
        return None
    nt, nb, _ = a.shape
    counts = np.zeros((nt, nt), dtype=np.int64)
    matched = np.empty((nt, nb), dtype=np.int64)
    for j in range(nb):
        mask = np.zeros((nt, 2*truth.shape[-1]), dtype=bool)
        np.put_along_axis(mask, b[:, j], True, axis=1)
        grid = mask[:, a[:, j]].sum(axis=-1).T
        counts += grid
        matched[:, j] = grid.diagonal()
    return counts, matched


def assignment(grid, permutations):
    # Each mapping moves an entire target, applying the same permutation to every batch.
    idx = np.arange(len(grid))
    observed = int(np.trace(grid))
    null = grid[idx, permutations].sum(axis=1)
    beats = int((null >= observed).sum())
    return dict(matched=observed, null_mean=float(null.mean()), null_p95=float(np.quantile(null,.95)),
                draws=len(null), ties_or_better=beats, p_mc=(1+beats)/(1+len(null)))


def interval(gain, bootstrap):
    samples = gain[bootstrap].mean(axis=1)
    lo, hi = np.quantile(samples, [.025,.975])
    return float(gain.mean()), float(lo), float(hi)


def score(data, draws=DRAWS, *, frozen_weights=None):
    if draws <= 0:
        raise ValueError("Positive number of draws required")
    x, v = text_features(data.train, data.validation, data.descriptions)
    weights = ridge_weights(x, v)
    nt = len(data.validation)
    rng = np.random.default_rng(SEED)
    perms = np.stack([rng.permutation(nt) for _ in range(draws)])
    bootstrap = rng.integers(0, nt, size=(draws, nt))
    blocked = set(data.train + data.validation)
    masked = np.array([g not in blocked for g in data.genes])
    features = dict(terms=x.shape[1], zero_train=int((x.getnnz(1) == 0).sum()),
                    zero_validation=int((v.getnnz(1) == 0).sum()), genes=len(masked),
                    excluded=int((~masked).sum()), alpha=ALPHA)
    summaries, rows, tests, agreement = [], [], [], []
    for mode, (train_ctrl, val_ctrl) in data.controls.items():
        if frozen_weights is not None and mode != "split":
            continue
        print("Evaluating validation targets with", mode, "controls", flush=True)
        models = predict(data.treated["train"] - train_ctrl, weights)
        comparisons = [("no_change", "zero"), ("train_mean", "mean")]
        if frozen_weights is not None:
            if frozen_weights.shape != weights.shape or not np.isfinite(frozen_weights).all():
                raise ValueError("Invalid frozen representation weights")
            models["frozen_ridge"] = predict(data.treated["train"] - train_ctrl, frozen_weights)["text_ridge"]
            comparisons.append(("text_ridge", "text"))
        for panel, keep in [("masked", masked), ("all", np.ones_like(masked))]:
            if frozen_weights is not None and panel != "masked":
                continue
            truth = (data.treated["validation"] - val_ctrl).astype(float)[..., keep]
            tag = dict(controls=mode, panel=panel)
            true_ranks = rankdata(truth, axis=-1)
            agreement.append(dict(**tag, profile="observed", mean_batch_r=consistency(truth).mean()))
            error = {}
            for name, raw in models.items():
                z = raw[..., keep]
                error[name] = np.sqrt(np.mean((truth-z)**2, axis=-1))
            for name, raw in models.items():
                key = dict(**tag, model=name)
                z = raw[..., keep]
                rmse = error[name]
                r = corr(z, truth)
                rho = corr(rankdata(z, axis=-1), true_ranks)
                record = dict(**key, rmse=rmse.mean(), pearson=pd.Series(r.ravel()).mean(),
                              spearman=pd.Series(rho.ravel()).mean(), n_corr=int(np.isfinite(r).sum()))
                for base, suffix in comparisons:
                    delta = (error[base] - rmse).mean(axis=1)
                    stats = interval(delta, bootstrap)
                    for prefix, value in zip(["gain_", "lo_", "hi_"], stats):
                        record[prefix + suffix] = value
                hits = {}
                if name != "no_change":
                    agreement.append(dict(**tag, profile=name, mean_batch_r=consistency(z).mean()))
                for k in (50, 100):
                    field = "hits_" + str(2*k)
                    grid = None if name == "no_change" else hit_grid(z, truth, k)
                    if grid is None:
                        hits[field] = np.full_like(rmse, np.nan)
                        record[field] = np.nan
                    else:
                        counts, hits[field] = grid
                        record[field] = hits[field].mean()
                        tests.append(dict(**key, depth=2*k, **assignment(counts, perms)))
                summaries.append(record)
                for i, target in enumerate(data.validation):
                    for j, batch in enumerate(BATCHES):
                        rows.append(dict(**key, target=target, batch=batch, rmse=rmse[i,j],
                                         pearson=r[i,j], spearman=rho[i,j],
                                         **{k: a[i,j] for k,a in hits.items()}))
    return dict(summary=pd.DataFrame(summaries), validation_cases=pd.DataFrame(rows),
                assignment=pd.DataFrame(tests, columns=["controls","panel","model","depth","matched",
                    "null_mean","null_p95","draws","ties_or_better","p_mc"]),
                agreement=pd.DataFrame(agreement), control_sizes=data.control_sizes,
                features=pd.DataFrame([features]))


def run(root, dest, environment=None):
    state, plan = locked_plan(root)
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    manifest = dict(audit=AUDIT_ID, plan_sha256=PLAN_SHA, revision=REVISION,
                    study=STUDY, hgnc_sha256=state["hgnc_sha256"], checksum=state["studies"][STUDY]["checksum"],
                    sizes=SIZES, alpha=ALPHA, seed=SEED, draws=DRAWS, environment=environment,
                    evaluated="validation", primary="split controls, masked panel, gain over train_mean",
                    status="loading")

    def checkpoint(status):
        manifest["status"] = status
        (dest/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")

    checkpoint("loading")
    print("Verified plan", PLAN_SHA, flush=True)
    data = load_inputs(root, state, plan)
    checkpoint("evaluating")
    tables = score(data, draws=DRAWS)
    audit.write_tables(dest, tables)
    manifest["tables"] = {name: digest(dest/(name+".csv")) for name in tables}
    checkpoint("complete")
    return tables
