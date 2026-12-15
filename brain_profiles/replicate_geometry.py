"""Cross-replicate similarity check in two previously reviewed public development cohorts."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from brain_profiles import supervised as s, unseen_condition as u


def cohort(root):
    root = Path(root)
    plan = root/"audits"/s.AUDIT_ID/"plan.csv"
    if sha256(plan.read_bytes()).hexdigest() != s.PLAN_SHA:
        raise ValueError("Expected the locked development plan")
    frame = pd.read_csv(plan, dtype=str)
    review = frame[(frame.study == s.STUDY) & (frame.role == "validation")]
    names = sorted(review.target.unique().tolist())
    if len(names) != 28 or len(review) != 112:
        raise ValueError("Expected the four-lane validation panel")
    return review, names


def descriptions(root, fetch=False):
    _, names = cohort(root)
    docs = u.descriptions(root, fetch=fetch)
    return names, [docs[k].strip() for k in names]


def fingerprint(docs):
    return sha256(json.dumps(docs).encode()).hexdigest()


def collect(root, audit, minutes=25):
    """Compute frozen similarities only. Requires no expression data."""
    import torch
    from brain_profiles.cellgemma import FrozenCellGemma
    names, docs = descriptions(root, fetch=True)
    if audit.REV != s.REVISION or not torch.cuda.is_available():
        raise ValueError("Check the model and CUDA backend")
    start = time.monotonic()
    folder = Path(root)/"phase20"
    folder.mkdir(exist_ok=True, parents=True)
    rev = []
    for doc in docs:
        first, *lines = doc.splitlines()
        rev.append("\n".join([first, *lines[::-1]]))
    out = dict(doc_hash=fingerprint(docs), plan_hash=s.PLAN_SHA, revision=s.REVISION)
    engine = FrozenCellGemma(s.REVISION)
    try:
        engine._load()
        with torch.inference_mode():
            for name, texts in [("description", docs), ("reverse", rev), ("label", names)]:
                if time.monotonic()-start > minutes*60:
                    raise TimeoutError("Budget exhausted")
                states = np.stack([audit.pool(engine.model, engine.tokenizer, t, False)
                                   for t in texts], axis=2)
                out[name] = audit.geometry(states[0])
                out[name+"_last"] = audit.geometry(states[1])
                print("Encoded", name, states.shape, flush=True)
    finally:
        engine.model = None
        torch.cuda.empty_cache()
    path = folder/("validation_geometry_"+out["doc_hash"][:16]+".npz")
    np.savez_compressed(path, **out, elapsed=time.monotonic()-start)
    print("Saved", path)
    return path


def center(x):
    """U-center the off-diagonal entries of a symmetric matrix."""
    a = np.array(x, dtype=float, copy=True)
    n = len(a)
    if n < 4 or a.shape != (n, n) or not np.allclose(a, a.T) or not np.isfinite(a).all():
        raise ValueError("Expected a finite symmetric matrix")
    np.fill_diagonal(a, 0.)
    r = a.sum(axis=1)
    a -= (r[:, None]+r[None, :])/(n-2)
    a += r.sum()/((n-1)*(n-2))
    np.fill_diagonal(a, 0.)
    return a


def cross(profiles):
    """Mean inner products across distinct replicate pairs, symmetrized."""
    if len(profiles) < 2:
        raise ValueError("Need multiple replicates")
    pairs = [a @ b.T/a.shape[1] for a, b in combinations(profiles, 2)]
    x = np.mean(pairs, axis=0)
    return (x+x.T)/2


def validation_profiles(root):
    """Optional local path using the matched Notebook 12 validation-only count cache."""
    from scipy import sparse
    review, names = cohort(root)
    cache = Path(root)/"cache"/"qc12_local"
    hashes = {"metadata.npz": "2f3c462f0473691df688b5e3ce63f56aa5839042b3c73db0414e0a9341a2c457",
              "validation.npz": "168c7c12a11b713be370ed8ff6c75de4d461751dbf2ff0385774389e049bf55a"}
    if all((cache/k).is_file() and s.digest(cache/k) == v for k, v in hashes.items()):
        with np.load(cache/"metadata.npz", allow_pickle=False) as data:
            batch, labels = data["batch"].astype(str), data["target"].astype(str)
            symbols = pd.Index(data["genes"].astype(str)).str.upper()
            excluded = data["excluded"].astype(str)
        x = sparse.load_npz(cache/"validation.npz").astype(np.float64)
    else:
        from . import qc_sensitivity as qc
        import anndata as ad
        source = Path(root)/"cache"/s.n.STUDIES[s.STUDY]
        if s.digest(source) != qc.STUDY_SHA:
            raise ValueError("Expected the reviewed Notebook 12 H5AD")
        obj = ad.read_h5ad(source)
        x, meta, genes, excluded = qc.prepare(obj.X, obj.obs.perturbation, obj.obs.batch, obj.var_names)
        batch, labels = meta.batch.to_numpy(), meta.target.to_numpy()
        symbols = pd.Index(genes)
        x = sparse.csr_matrix(x, dtype=np.float64)
    if set(names) != set(labels) or len(labels) != 4667 or len(excluded) != 184:
        raise ValueError("Unexpected validation cache")
    mask = ~symbols.duplicated(keep=False) & ~symbols.isin(excluded) & (symbols != "")
    if x.shape != (len(labels), len(symbols)) or x.min() < 0:
        raise ValueError("Unexpected counts")
    total = np.asarray(x.sum(axis=1)).ravel()
    if total.min() <= 0:
        raise ValueError("Empty cell")
    x = x.multiply((1e4/total)[:, None]).tocsr()
    x.data = np.log1p(x.data)
    x = x[:, mask]
    lookup = review.set_index(["batch","target"]).treated.astype(int)
    rows = []
    for b in s.BATCHES:
        lane = []
        for name in names:
            subset = (batch == b) & (labels == name)
            if subset.sum() != lookup.loc[b, name]:
                raise ValueError("Cell count drift")
            lane.append(np.asarray(x[subset].mean(axis=0)).ravel())
        rows.append(np.stack(lane))
    return np.stack(rows)


def alignment(profiles, sims, cohort_name, draws=10000):
    """One reassignment of labels across all replicates and encodings per draw."""
    obs = center(cross(profiles))
    norm = np.linalg.norm(obs)
    if norm == 0:
        raise ValueError("Degenerate measured similarities")
    obs /= norm
    kernels = np.stack([center(x) for x in sims.values()])
    norms = np.linalg.norm(kernels, axis=(1, 2), keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Degenerate feature similarities")
    kernels /= norms
    flat = kernels.reshape(len(kernels), -1)
    truth = flat @ obs.ravel()
    rng = np.random.default_rng(20261216)
    blocks = []
    for i in range(0, draws, 250):
        p = rng.random((min(250, draws-i), len(obs))).argsort(axis=1)
        perm = obs[p[:, :, None], p[:, None, :]]
        blocks.append(perm.reshape(len(perm), -1) @ flat.T)
    null = np.concatenate(blocks)
    return pd.DataFrame(dict(cohort=cohort_name, representation=list(sims),
                             alignment=truth, draws=draws,
                             p_mc=(1+(null >= truth-1e-13).sum(axis=0))/(1+draws)))


def compare(data, root, mats, archive):
    names, texts = descriptions(root)
    if set(names) & set(data.labels):
        raise ValueError("Overlapping labels")
    with np.load(archive, allow_pickle=False) as a:
        if (a["doc_hash"].item() != fingerprint(texts) or a["plan_hash"].item() != s.PLAN_SHA
                or a["revision"].item() != s.REVISION):
            raise ValueError("Mismatched study inputs")
        other = {k: a[k][-1] for k in ("description", "reverse", "label_last")}
    other["graph"] = u.describe(names, dict(zip(names, texts)))
    local = {k: mats[k, "mean"][-1] for k in ("description", "reverse")}
    local["label_last"] = mats["label", "last"][-1]
    local["graph"] = u.describe(data.labels, data.docs)
    donors = np.stack([truth for _, _, _, truth in u.dp.folds(data.y, data.coverage, False)])
    out = pd.concat([alignment(donors, local, "GSE284197"),
                     alignment(validation_profiles(root), other, s.STUDY)], ignore_index=True)
    out["holm"] = u.dp.a.m.holm(out.p_mc)
    return out
