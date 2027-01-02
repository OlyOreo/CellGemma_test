"""Notebook 28. Verify day-7 lineage support independently of expression outcomes."""
from pathlib import Path
import json

import pandas as pd

from . import donor_audit as da
from .data import digest

URL = "https://cells.ucsc.edu/cortical-lineage-perturb-44tf/lineage-resolved/meta.tsv"
SHA = "89f7e64689b6114dcd78b07f10e108a905a82e653f65d47d442286941b2036d2"
NT = "non-targeting"
FIELDS = ["cellId", "individual", "batch", "batch_name", "supervised_name",
          "num_sgRNA", "perturbation", "Gene_target", "unique_clone"]


def locate(folder):
    """Resolve browser duplicate filenames by content. Never replace the original meta.tsv."""
    for path in sorted(Path(folder).glob("*.tsv")):
        if path.is_file() and path.stat().st_size == 39399724 and digest(path) == SHA:
            return path
    raise FileNotFoundError(f"Place the separate lineage TSV in {folder} from {URL}")


def support(raw, previous, panel):
    """Return pseudonymized counts. Missing arms count as zero, even in sensitivity analyses."""
    if (raw.cellId.duplicated().any() or raw[FIELDS].isna().any().any()
            or raw[FIELDS].eq("").any().any()
            or not raw.perturbation.eq("NT").equals(raw.Gene_target.eq(NT))
            or not set(raw.perturbation) <= {"Perturbed", "NT"}
            or not raw.batch.str.endswith("D7").all()
            or raw.groupby("batch_name").batch.nunique().max()!=1
            or raw.groupby("unique_clone").individual.nunique().max()!=1):
        raise ValueError("Invalid cell, batch, clone or control metadata")
    donors = sorted(raw.individual.unique())
    if set(donors) & set(previous):
        raise ValueError("Reused development donor")
    single = ~raw.Gene_target.str.contains(",", regex=False)
    targets = sorted(set(raw.loc[single,"Gene_target"]) - {NT})
    shared = sorted(set(panel) & set(targets))
    if not shared:
        raise ValueError("No shared conditions")
    names = shared + [NT]
    neurons = raw.loc[raw.supervised_name.eq("IN")]
    selected = neurons.loc[neurons.Gene_target.isin(names)]
    # Check clone consistency against the entire screen, including non-IN cells.
    clones = raw.groupby("unique_clone")[["batch_name","Gene_target"]].nunique()
    clean = clones.index[(clones.batch_name==1) & (clones.Gene_target==1)]
    criteria = {
        "cells": selected,
        "one_guide_cells": selected.loc[selected.num_sgRNA.astype(int).eq(1)],
        "distinct_clones": selected,
        "unshared_consistent_clones": selected.loc[selected.unique_clone.isin(clean)],
    }
    grid = pd.MultiIndex.from_frame(raw[["individual","batch_name"]].drop_duplicates()).sort_values()
    codes = {name:f"L{i:02d}" for i,name in enumerate(donors,1)}
    counts, summaries = [], []
    for unit, data in criteria.items():
        grouped = data.groupby(["individual","batch_name","Gene_target"])
        n = grouped.unique_clone.nunique() if unit.endswith("clones") else grouped.size()
        cells = n.unstack().reindex(index=grid, columns=names).fillna(0).astype(int)
        by_batch = cells.min(axis=1)
        table = cells.reset_index().rename(columns={"individual":"donor",NT:"NT"})
        table["donor"] = table.donor.map(codes)
        table["minimum"] = by_batch.to_numpy()
        table["unit"] = unit
        counts.append(table)
        for floor in (1,10,25):
            eligible = (by_batch >= floor).groupby(level=0).sum()
            summaries.append(dict(unit=unit,minimum=floor,donors=len(donors),
                                  one_or_more=int((eligible>=1).sum()),
                                  two_or_more=int((eligible>=2).sum()),
                                  passing_batches=int(eligible.sum())))
    totals = dict(raw_cells=len(raw),in_cells=len(neurons),selected_cells=len(selected),
                  donors=len(donors),reused_donor_ids=0,targets=targets,
                  overlap=shared,panel_size=len(set(panel)),batches=raw.batch_name.nunique(),
                  selected_clones=selected.unique_clone.nunique(),
                  cross_capture_clones=int((selected.groupby("unique_clone").batch_name.nunique()>1).sum()),
                  expression_read=False)
    return pd.concat(counts,ignore_index=True),pd.DataFrame(summaries),totals


def run(original, lineage, labels, dest):
    original, lineage, dest = map(Path,(original,lineage,dest))
    if digest(original)!=da.SHA or digest(lineage)!=SHA:
        raise ValueError("Incorrect UCSC metadata releases")
    prior = pd.read_csv(original, sep="\t", usecols=["individual","timepoint"],dtype=str)
    previous = set(prior.loc[prior.timepoint.eq("D7"),"individual"])
    raw = pd.read_csv(lineage,sep="\t",dtype=str,usecols=FIELDS,keep_default_na=False)
    grid, summary, info = support(raw,previous,labels)
    if len(previous)!=4 or info["panel_size"]!=22 or info["donors"]!=9 or len(raw)!=129003:
        raise ValueError("Unexpected cohort or panel")
    info.update(url=URL,sha256=SHA,original_sha256=da.SHA)
    dest.mkdir(exist_ok=True,parents=True)
    grid.to_csv(dest/"lineage_counts.csv",index=False)
    summary.to_csv(dest/"lineage_coverage.csv",index=False)
    (dest/"lineage.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    return grid, summary, info
