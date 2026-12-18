"""Adapters for the two public, non-infectious scPerturb CRISPRi studies."""
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .core import check_counts
from .data import get, digest, SAMPLES
from .zero_shot import Bundle, Example, Generation, partition

STUDIES = {"GSE124703": "TianKampmann2019_day7neuron.h5ad",
           "GSE152988": "TianKampmann2021_CRISPRi.h5ad"}
ZENODO = "https://zenodo.org/records/13350497/files/"
MD5 = {"GSE124703": "74074e99e8e7c5a6297b6a684b72d754",
       "GSE152988": "70d260cf5587fc09d759b9f3e32785c6"}
HGNC = "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt"


def coding_genes(cache):
    path = get(HGNC, Path(cache) / "hgnc_complete_set.txt")
    tab = pd.read_csv(path, sep="\t", usecols=["symbol", "locus_group", "status"], dtype=str)
    coding = tab[(tab.status == "Approved") & (tab.locus_group == "protein-coding gene")]
    if len(coding) < 10000:
        raise ValueError("Check HGNC schema or reference coverage")
    return set(coding.symbol.str.upper()), digest(path)


def public_study(study, cache):
    import anndata as ad
    filename = STUDIES[study]
    cache = Path(cache)
    path = get(ZENODO + filename + "?download=1", cache / filename)
    expected = MD5[study]
    h = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(f"Checksum failed. Remove cached {path} and retry.")
    a = ad.read_h5ad(path)
    x = a.layers["counts"] if "counts" in a.layers else a.X
    symbols = a.var["gene_symbol"] if "gene_symbol" in a.var else a.var_names
    return x, a.obs, symbols, "md5:" + expected


def align(symbols, bundle, coding, min_genes=1000):
    names = pd.Index([str(x).strip().upper() for x in symbols])
    keep = names.isin(coding) & names.isin(bundle.global_shift) & ~names.duplicated(keep=False)
    idx = np.flatnonzero(keep)
    if len(idx) < min_genes:
        raise ValueError(f"Only {len(idx)} unique coding symbols align. Check feature identifiers.")
    return idx, tuple(names[idx])


def expression(counts, scale=10000):
    x = np.asarray(counts, dtype=np.float64).ravel()
    if not np.isfinite(x).all() or (x < 0).any() or x.sum() <= 0 or scale <= 0:
        raise ValueError("Expected finite nonnegative expression with positive total")
    return np.log1p(x / x.sum() * scale).astype(np.float32)


def benchmark(study, counts, obs, symbols, bundle, coding, *, min_cells=10, min_features=200,
              split="development", max_targets=1, min_genes=1000):
    """Build batch-matched comparisons. Only single labels with bundled descriptions qualify."""
    if study not in STUDIES or split not in {"development", "holdout"}:
        raise ValueError("Select a published study and fixed partition")
    if min(min_cells, min_features, max_targets) < 1:
        raise ValueError("All coverage limits must be positive")
    x = check_counts(counts)
    if x.shape != (len(obs), len(symbols)):
        raise ValueError("Check study dimensions")
    if "perturbation" not in obs or "batch" not in obs or obs.batch.isna().any():
        raise ValueError("Expected scPerturb perturbation and batch labels")
    if pd.MultiIndex.from_arrays([obs.batch, obs.index]).has_duplicates:
        raise ValueError("Repeated cell identifier within batch")
    ix, genes = align(symbols, bundle, coding, min_genes)
    x = x[:, ix].copy()
    x.eliminate_zeros()
    keep = x.getnnz(axis=1) >= min_features
    labels = obs.perturbation.astype(str).str.strip().str.upper().to_numpy()
    batches = obs.batch.astype(str).to_numpy()
    eligible = []
    for batch in sorted(set(batches)):
        mask = keep & (batches == batch)
        ctrl = np.flatnonzero(mask & (labels == "CONTROL"))
        if len(ctrl) < min_cells:
            continue
        targets, numbers = np.unique(labels[mask], return_counts=True)
        for target, n in zip(targets, numbers):
            if (n >= min_cells and target != "CONTROL" and re.fullmatch("[A-Z0-9.-]+", target)
                    and target in bundle.descriptions and partition(target) == split):
                eligible.append((str(target), batch, ctrl, np.flatnonzero(mask & (labels == target))))
    selected = sorted({t for t, *_ in eligible})[:max_targets]
    if not selected:
        raise ValueError("No eligible comparisons. Inspect control counts, batches and QC settings.")
    examples = []
    for target, batch, ctrl, treated in eligible:
        if target not in selected:
            continue
        vectors = [expression(x[ids].sum(axis=0, dtype=float)) for ids in (ctrl, treated)]
        examples.append(Example(study, str(batch), target, genes, *vectors, len(ctrl), len(treated)))
    report = dict(total_rows=len(obs), passing_rows=int(keep.sum()), input_features=len(symbols),
                  shared_features=len(ix), eligible_batch_pairs=len(eligible),
                  eligible_targets=len({t for t, *_ in eligible}), selected=selected)
    return examples, report


def atlas_example(folder, profile, bundle, coding, min_genes=1000):
    """Unscored transfer check with Google's fixed MYC example, on reviewed public profiles."""
    folder = Path(folder)
    info = json.loads((folder/"run.json").read_text())
    study = info["study"]
    if (study not in SAMPLES or info["provisional"] or not info["samples"]
            or not set(info["samples"]) <= set(SAMPLES[study])
            or info["scale"] != "donor or line balanced CPM"):
        raise ValueError("Use a reviewed Stage 1 public reference run")
    cat = pd.read_csv(folder/"profiles.csv", index_col="profile", keep_default_na=False)
    if not cat.index.is_unique or cat.at[profile, "study"] != study:
        raise ValueError("Profile and run disagree")
    table = pd.read_csv(folder/"expression_cpm.csv.gz", index_col="profile", keep_default_na=False)
    if not table.index.is_unique or set(cat.index) != set(table.index):
        raise ValueError("Inconsistent profile files")
    ix, genes = align(table.columns, bundle, coding, min_genes)
    values = table.loc[profile].to_numpy(dtype=float)
    if not np.isclose(values.sum(), 1e6, rtol=.001):
        raise ValueError("Expected a linear CPM profile")
    source = expression(values[ix])
    example = Example(study, profile, "MYC", genes, source)
    return [example], dict(input_features=len(values), shared_features=len(ix),
                           retained_cpm_fraction=float(values[ix].sum()/values.sum()),
                           units=int(cat.at[profile, "n_units"]), flags=cat.at[profile, "flags"],
                           profile_sha256=digest(folder/"expression_cpm.csv.gz"))


class _DemoGenerator:
    identity = "simulated-generator-v1"

    def generate(self, prompt, seed, limit):
        return Generation("+TEST0001 -TEST0002 +TEST0003", True)


class _DemoDecoder:
    identity = "simulated-decoder-v1"

    def reconstruct(self, up, down, baseline):
        out = baseline.copy()
        out[up] += .12
        out[down] -= .18
        return np.maximum(out, 0)


def demo():
    """Exercise the same downstream scoring, export and resume paths without a model."""
    genes = tuple(f"TEST{i:04d}" for i in range(1200))
    rng = np.random.default_rng(7)
    shift = dict(zip(genes, rng.normal(0, .02, len(genes))))
    bundle = Bundle(_DemoGenerator(), _DemoDecoder(), shift, {"MOCK": "Mock condition."})
    examples = []
    for batch in ("sim1", "sim2"):
        ctrl = rng.poisson(20, len(genes))
        obs = ctrl.astype(float) * rng.uniform(.99, 1.01, len(genes))
        obs[1:4] *= [1.1, .82, 1.09]
        examples.append(Example("SIM", batch, "MOCK", genes, expression(ctrl), expression(obs)))
    return examples, bundle
