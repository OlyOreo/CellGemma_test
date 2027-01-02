"""Descriptive profiles from baseline, unperturbed brain reference counts."""
from dataclasses import dataclass
from urllib.parse import quote

import numpy as np
import pandas as pd
from scipy import sparse

KEYS = ["study", "source", "sample", "unit", "batch", "protocol", "age_years",
        "day", "stage", "cell_type"]
UNKNOWN = {"", "unknown", "unassigned", "unclassified", "na", "nan", "none", "mixed"}


def age_group(years, edges=(18, 40, 60)):
    if pd.isna(years):
        return ""
    if not edges or edges[0] != 18 or any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError("Use increasing whole-year adult cut points starting at 18")
    if not np.isfinite(years) or years < 18 or any(int(n) != n for n in edges):
        raise ValueError("Adult profiles require adult ages and integral cut points")
    for a, b in zip(edges, edges[1:]):
        if years < b:
            return f"{a}-{b-1}"
    return f"{edges[-1]}+"


def check_counts(x):
    x = sparse.csr_matrix(x)
    vals = x.data
    if not np.isfinite(vals).all() or (vals < 0).any() or (vals != np.floor(vals)).any():
        raise ValueError("Expected nonnegative integer counts, check preprocessing")
    return x


def _mean(arrays):
    return np.mean(np.stack(arrays), axis=0)


def _overlap(a, b, k=1000):
    def top(x):
        pos = np.flatnonzero(x > 0)
        return pos[np.argsort(-x[pos], kind="stable")[:k]]
    x, y = top(a), top(b)
    # A short list cannot demonstrate stability of a top-1000 ranking.
    if min(len(x), len(y)) < k:
        return np.nan
    return len(np.intersect1d(x, y)) / k


@dataclass
class Atlas:
    catalog: pd.DataFrame
    expression: pd.DataFrame
    members: pd.DataFrame
    sample_counts: pd.DataFrame

    def save(self, folder):
        from pathlib import Path
        dest = Path(folder)
        dest.mkdir(parents=True, exist_ok=True)
        self.catalog.to_csv(dest / "profiles.csv")
        self.expression.to_csv(dest / "expression_cpm.csv.gz")
        self.members.to_csv(dest / "membership.csv", index=False)
        self.sample_counts.to_csv(dest / "pseudobulk_counts.csv.gz")


def profiles(counts, obs, genes, *, edges=(18, 40, 60), pooled=False):
    """Sum within sample and cell type. Average samples within unit, then units.

    A unit is a donor for tissue or an iPSC line for organoids. Pooled mode
    requires aligned counts and globally consistent sample and unit IDs.
    """
    x = check_counts(counts)
    genes = pd.Index(genes)
    if x.shape != (len(obs), len(genes)) or not genes.is_unique or not obs.index.is_unique:
        raise ValueError("Check dimensions and unique gene and cell identifiers")
    m = obs.loc[:, KEYS].copy().reset_index(drop=True)
    for key in set(KEYS) - {"age_years", "day"}:
        m[key] = m[key].astype("string").fillna("").str.strip()
    for key in ["study", "source", "sample", "unit"]:
        if m[key].str.lower().isin(UNKNOWN).any():
            raise ValueError(f"Missing {key}. Resolve sample identity before aggregation")
    if not set(m.source) <= {"adult", "organoid", "prenatal"}:
        raise ValueError("Unrecognized source")
    if m.groupby("sample")[[k for k in KEYS if k not in ("sample", "cell_type")]].nunique(
            dropna=False).gt(1).any().any():
        raise ValueError("Conflicting metadata within a sample")
    for field in ["age_years", "day"]:
        m[field] = pd.to_numeric(m[field], errors="raise").astype(float)
    if (m.groupby(["source", "unit"]).age_years.nunique() > 1).any():
        raise ValueError("A donor has conflicting ages")
    m = m[~m.cell_type.str.lower().isin(UNKNOWN)]
    if m.empty:
        raise ValueError("No assigned cells. Review labels before profiling")
    records, raw = [], []
    for (sample, label), block in m.groupby(["sample", "cell_type"], sort=True):
        row = block.iloc[0].to_dict()
        vec = np.asarray(x[block.index].sum(axis=0, dtype=np.float64)).ravel()
        if not vec.sum():
            raise ValueError(f"Empty profile for {sample}, {label}")
        row.update(n_cells=len(block), total_counts=int(vec.sum()))
        if row["source"] == "adult":
            row["band"] = age_group(row["age_years"], edges)
        elif row["source"] == "organoid" and pd.notna(row["day"]):
            day = row["day"]
            if day < 0 or not day.is_integer():
                raise ValueError("Invalid organoid day")
            row["band"] = f"D{int(day)}"
        else:
            row["band"] = ""
        records.append(row)
        raw.append(vec)
    info = pd.DataFrame(records)
    raw = np.stack(raw)
    cpm = raw * (1e6 / raw.sum(axis=1))[:, None]
    groups = {}
    for i, row in info.iterrows():
        levels = [("all", "all"), ("sample", row["sample"]), ("unit", row.unit)]
        if row.band:
            levels.append(("age", row.band))
        if row.stage.lower() not in UNKNOWN:
            levels.append(("stage", row.stage))
        for region in [row.study] + (["pooled"] if pooled and info.study.nunique() > 1 else []):
            for level, value in levels:
                groups.setdefault((region, row.source, row.cell_type, level, value), []).append(i)
    catalog, vectors, membership = [], [], []
    for key, ii in sorted(groups.items()):
        region, source, label, level, value = key
        part = info.loc[ii].copy()
        unit_rows = list(part.groupby("unit", sort=True).groups.values())
        units = np.stack([_mean(cpm[idx]) for idx in unit_rows])
        mean = units.mean(axis=0)
        profile = "/".join(quote(str(s), safe="+") for s in key)
        part["weight"] = 1 / (len(units) * part.groupby("unit").unit.transform("size"))
        part["profile"] = profile
        part["count_row"] = ii
        membership.append(part)
        flags = []
        if len(units) == 1:
            flags.append("single donor" if source != "organoid" else "single line")
        if part.study.nunique() > 1 or part.protocol.nunique() > 1:
            flags.append("mixed studies or protocols")
        if source != "prenatal" and (part.band == "").any():
            flags.append("incomplete age")
        if (mean > 0).sum() < 1000:
            flags.append("fewer than 1000 detected features")
        overlap = np.nan
        if len(units) > 1:
            total = units.sum(axis=0)
            overlap = np.min([_overlap(mean, total - unit) for unit in units])
        catalog.append(dict(profile=profile, study=region, source=source, cell_type=label,
                            level=level, group=value, n_cells=part.n_cells.sum(),
                            n_samples=len(ii), n_units=len(units), detected=int((mean > 0).sum()),
                            min_leave_one_unit_out_top1000=overlap, flags=", ".join(flags)))
        vectors.append(mean)
    index = pd.DataFrame(catalog).set_index("profile")
    return Atlas(index, pd.DataFrame(vectors, index=index.index, columns=genes),
                 pd.concat(membership, ignore_index=True),
                 pd.DataFrame(raw, columns=genes).rename_axis("count_row"))


def stability(counts, obs, sizes=(25, 50, 100, 200, 400, 800), repeats=5, seed=42, k=1000):
    """Compare disjoint halves at each feasible depth within one sample and label."""
    from scipy.stats import spearmanr
    x = check_counts(counts)
    rng = np.random.default_rng(seed)
    results = []
    for (sample, label), idx in obs.groupby(["sample", "cell_type"], observed=True).indices.items():
        if str(label).lower() in UNKNOWN:
            continue
        for n in sizes:
            if 2*n > len(idx):
                continue
            for trial in range(repeats):
                a, b = rng.choice(idx, 2*n, replace=False).reshape(2, n)
                u, v = [np.asarray(x[ids].sum(axis=0, dtype=float)).ravel() for ids in (a, b)]
                mask = (u + v) > 0
                rho = spearmanr(u[mask], v[mask]).statistic if mask.sum() > 1 else np.nan
                results.append((sample, label, n, trial, rho, _overlap(u, v, k)))
    return pd.DataFrame(results, columns=["sample", "cell_type", "cells_per_half", "trial",
                                          "spearman", "top_overlap"])
