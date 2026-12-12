"""Reference annotation aids. All suggestions are provisional."""
import numpy as np
import pandas as pd
from scipy import sparse
from .core import KEYS, check_counts

PANELS = {
    "astrocyte": ["SLC1A2", "SLC1A3", "ALDH1L1", "AQP4", "GLUL"],
    "neuron": ["RBFOX3", "SNAP25", "SYT1", "STMN2", "MAP2"],
    "oligodendrocyte": ["MBP", "PLP1", "MOG", "MAG", "MOBP"],
    "OPC": ["PDGFRA", "CSPG4", "VCAN", "OLIG1"],
    "microglia": ["P2RY12", "TMEM119", "CX3CR1", "C1QA", "C1QB"],
    "endothelial": ["CLDN5", "PECAM1", "VWF", "FLT1"],
    "neural progenitor": ["SOX2", "PAX6", "HES1", "NES", "EMX2"],
}


def suggest(counts, genes):
    """Mean log-CP10K marker expression, for triage only. Reject weak or tied calls."""
    x = check_counts(counts)
    total = np.asarray(x.sum(axis=1)).ravel()
    loc = {g: i for i, g in enumerate(genes)}
    scores = np.zeros((len(total), len(PANELS)))
    for j, panel in enumerate(PANELS.values()):
        ii = [loc[g] for g in panel if g in loc]
        if len(ii) < 2:
            continue
        sub = x[:, ii].toarray()
        score = np.log1p(sub * (10000 / np.maximum(total, 1))[:, None]).mean(axis=1)
        scores[:, j] = np.where((sub > 0).sum(axis=1) >= 2, score, 0)
    order = np.sort(scores, axis=1)
    margin = order[:, -1] - order[:, -2]
    best = np.array(list(PANELS))[scores.argmax(axis=1)]
    return np.where(margin > 0, best, "unassigned"), margin


def prepare(a, min_genes=200):
    """Retain low-complexity rows in the source file and mark them for review."""
    a.X = check_counts(a.X)
    a.X.eliminate_zeros()
    a.obs["n_features"] = a.X.getnnz(axis=1)
    a.obs["library_size"] = np.asarray(a.X.sum(axis=1)).ravel()
    a.obs["keep"] = (a.obs.n_features >= min_genes) & (a.obs.library_size > 0)
    keep = a.obs.keep.to_numpy()
    a.obs["suggestion"] = "unassigned"
    a.obs["marker_margin"] = 0.0
    if keep.any():
        labels, margin = suggest(a.X[keep], a.var_names)
        a.obs.loc[keep, "suggestion"] = labels
        a.obs.loc[keep, "marker_margin"] = margin
    return a


def review(obs, edits=None, accept_suggestions=False):
    out = obs.copy()
    if accept_suggestions:
        out["cell_type"] = out.suggestion.astype(str)
    if edits is not None:
        if edits.index.has_duplicates or len(edits.index.difference(out.index)):
            raise ValueError("Review file contains duplicate or unknown cell IDs")
        allowed = ["sample", "unit", "day", "age_years", "stage", "batch", "protocol", "cell_type"]
        for col in set(allowed).intersection(edits):
            values = edits[col].dropna()
            if accept_suggestions and col == "cell_type":
                values = values[values != "unassigned"]
            if col in ("day", "age_years"):
                values = pd.to_numeric(values, errors="raise")
            else:
                out[col] = out[col].astype(object)
            out.loc[values.index, col] = values
    return out


def combine(items):
    """Align columns by symbol. Only combine compatible sources after review."""
    items = list(items)
    if not items:
        raise ValueError("No samples")
    genes = pd.Index(items[0][2])
    for _, _, g in items[1:]:
        genes = genes.intersection(g, sort=False)
    if len(genes) == 0:
        raise ValueError("No shared feature names. Check gene identifiers")
    metadata, arrays = [], []
    for x, obs, g in items:
        if len(obs) != x.shape[0] or len(g) != x.shape[1]:
            raise ValueError("Counts and annotation dimensions differ")
        mask = obs.keep.to_numpy(dtype=bool)
        arrays.append(x[mask][:, pd.Index(g).get_indexer(genes)])
        metadata.append(obs.loc[mask, KEYS])
    return sparse.vstack(arrays, format="csr"), pd.concat(metadata), genes


def demo():
    """Tiny deterministic mock cohort. No human observations."""
    rng = np.random.default_rng(52)
    genes = list(dict.fromkeys(g for panel in PANELS.values() for g in panel))
    genes += [f"SIM{i:04}" for i in range(1600)]
    rows, counts = [], []
    for i, (unit, age, day) in enumerate([
            ("person1", 24, None), ("person2", 43, None), ("person3", 68, None),
            ("lineA", None, 30), ("lineA", None, 60), ("lineB", None, 60)]):
        for cell_type in ["astrocyte", "neuron"]:
            rate = rng.uniform(0.01, 0.25, len(genes))
            rate[[genes.index(g) for g in PANELS[cell_type]]] = 3
            n = 100 + i * 20
            counts.append(sparse.csr_matrix(rng.poisson(rate, (n, len(genes)))))
            rows.extend([dict(study="SIM", source="adult" if age else "organoid",
                              sample=f"S{i}", unit=unit, age_years=age, day=day, batch="demo",
                              protocol="simulation", stage="adult" if age else ("early" if day == 30 else "late"),
                              cell_type=cell_type)] * n)
    return sparse.vstack(counts, format="csr"), pd.DataFrame(rows), pd.Index(genes)
