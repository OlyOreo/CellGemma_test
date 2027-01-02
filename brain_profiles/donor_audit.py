"""Retrospective coverage of the UCSC human cortical TF screen. Metadata only."""
import json
from pathlib import Path

import pandas as pd

from .data import digest, get

URL = "https://cells.ucsc.edu/cortical-lineage-perturb-44tf/tf-perturb-seq/meta.tsv"
SHA = "24bac02969a2cd285e3b004ddc51d9add2eb85c52197316d57fdee891a04eaf5"
CONTROL = "NT"
FIELDS = ["cellId", "batch_name", "individual", "batch", "timepoint", "stage",
          "supervised_name", "perturbation", "Gene_target"]


def source(root, local=None):
    path = Path(local) if local else Path(root) / "cache" / "ucsc_tf_screen" / "meta.tsv"
    if local is None and not path.exists():
        get(URL, path)
    if digest(path) != SHA:
        raise ValueError("Expected the reviewed UCSC TF Perturb-seq meta.tsv. Check the release.")
    return path


def prepare(raw):
    if (raw.cellId.duplicated().any() or raw[FIELDS].isna().any().any()
            or raw[FIELDS].eq("").any().any()):
        raise ValueError("Nonunique cell IDs or missing annotations")
    if (set(raw.perturbation) != {"WT", CONTROL, "Perturbed"}
            or set(raw.timepoint) != {"D0", "D7"} or raw.individual.nunique() != 4
            or raw.groupby("individual").stage.nunique().max() != 1
            or raw.groupby("batch_name").timepoint.nunique().max() != 1):
        raise ValueError("Check cohort or day and donor annotations")
    nt = raw.perturbation.eq(CONTROL)
    wt = raw.perturbation.eq("WT")
    if (not nt.equals(raw.Gene_target.eq("non-targeting"))
            or not wt.equals(raw.Gene_target.isin(["nan", "WT"]))):
        raise ValueError("Ambiguous control annotations")
    multi = raw.Gene_target.str.contains(",", regex=False)
    technical = raw.supervised_name.eq("Technical")
    single = ~(wt | multi | nt)
    if not raw.loc[single, "Gene_target"].str.fullmatch(r"[A-Za-z0-9.-]+").all():
        raise ValueError("Review unfamiliar label syntax")
    # Count exclusions in order so the four cell counts form a partition.
    keep = ~(wt | multi | technical)
    inv, design = [], []
    for day, subset in raw.groupby("timepoint"):
        i = subset.index
        inv.append(dict(day=day, raw_cells=len(subset), raw_donors=subset.individual.nunique(),
                        batches=subset.batch_name.nunique(), excluded_wt=int(wt.loc[i].sum()),
                        excluded_multi=int(multi.loc[i].sum()),
                        excluded_technical=int((technical & (single | nt)).loc[i].sum()),
                        retained=int(keep.loc[i].sum())))
        for i_batch, (_, group) in enumerate(subset.groupby("batch_name"), 1):
            design.append(dict(day=day, batch=i_batch, cells=len(group), donors=group.individual.nunique(),
                               retained=int(keep.loc[group.index].sum())))
    frame = raw.loc[keep, ["individual", "timepoint", "batch_name", "supervised_name",
                           "Gene_target"]].copy()
    frame.columns = ["donor", "day", "batch", "cell_type", "condition"]
    frame.loc[nt.loc[keep], "condition"] = CONTROL
    if (set(frame.donor) != set(raw.individual) or set(frame.day) != set(raw.timepoint)
            or set(frame.condition) - {CONTROL} != set(raw.loc[single, "Gene_target"])):
        raise ValueError("Filtering lost an entire donor, day or condition")
    return frame, pd.DataFrame(inv), pd.DataFrame(design)


def coverage(frame, donors, conditions, day_donors=None, thresholds=(1, 10, 25)):
    """Count conditions supported in all donors. Missing combinations are zero."""
    donors = list(donors)
    conditions = list(conditions)
    if not donors or not conditions or CONTROL in conditions:
        raise ValueError("Check donor and condition denominator")
    grid = pd.crosstab(frame.condition, frame.donor).reindex(
        index=[CONTROL] + conditions, columns=donors, fill_value=0)
    day_mask = grid.columns.isin(donors if day_donors is None else day_donors)
    counts = grid.iloc[1:].to_numpy()
    controls = grid.iloc[0].to_numpy()
    out = dict(cells=len(frame), donors_present=int((grid.sum(axis=0) > 0).sum()),
               control_cells=int(controls.sum()), min_controls=int(controls.min()),
               max_controls=int(controls.max()), conditions_present=int((counts.sum(axis=1) > 0).sum()))
    for k in thresholds:
        supported = (counts >= k) & (controls[None, :] >= k)
        out[f"day_set_{k}"] = int(supported[:, day_mask].all(axis=1).sum())
        out[f"all_{k}"] = int(supported.all(axis=1).sum())
        out[f"at_least_three_{k}"] = int((supported.sum(axis=1) >= 3).sum())
    return out


def batch_support(frame, donors, conditions):
    """Require each donor to have a qualifying condition and control in the same batch."""
    counts = frame.groupby(["donor", "batch", "condition"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=[CONTROL] + conditions, fill_value=0)
    out = {}
    for k in (1, 10, 25):
        shared = counts[conditions].ge(k).mul(counts[CONTROL].ge(k), axis=0)
        reps = shared.groupby(level="donor").sum().reindex(donors, fill_value=0)
        out[f"one_or_more_{k}"] = int(reps.ge(1).all(axis=0).sum())
        out[f"two_or_more_{k}"] = int(reps.ge(2).all(axis=0).sum())
    return out


def summarize(frame):
    """Keep day and annotation strata separate and use the same donor set throughout."""
    donors = sorted(frame.donor.unique())
    conditions = sorted(set(frame.condition) - {CONTROL})
    if len(donors) != 4 or not conditions or CONTROL not in set(frame.condition):
        raise ValueError("Expected four donors with control and non-control annotations")
    days, types, units, matched = [], [], [], []
    aliases = {v: f"person_{i+1}" for i, v in enumerate(donors)}
    for day, block in frame.groupby("day", sort=True):
        day_donors = set(block.donor)
        days.append(dict(day=day, **coverage(block, donors, conditions, day_donors)))
        matched.append(dict(day=day, cell_type="all", **batch_support(block, donors, conditions)))
        for donor in donors:
            u = block.loc[block.donor == donor]
            units.append(dict(day=day, donor=aliases[donor], cells=len(u),
                              control_cells=int((u.condition == CONTROL).sum()),
                              conditions=len(set(u.condition) - {CONTROL}),
                              batches=u.batch.nunique(), cell_types=u.cell_type.nunique()))
        for name, sub in block.groupby("cell_type", sort=True):
            types.append(dict(day=day, cell_type=name, **coverage(sub, donors, conditions, day_donors)))
            matched.append(dict(day=day, cell_type=name, **batch_support(sub, donors, conditions)))
    return dict(by_day=pd.DataFrame(days), by_donor=pd.DataFrame(units), by_type=pd.DataFrame(types),
                matched_batches=pd.DataFrame(matched))


def run(path, dest):
    path = source(None, path)
    raw = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, usecols=FIELDS)
    frame, inventory, batches = prepare(raw)
    if len(raw) != 137317 or frame.condition.nunique() != 45:
        raise ValueError("Unexpected screen size or number of annotations")
    tables = dict(inventory=inventory, batches=batches, **summarize(frame))
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    lines = ["13 | Human cortical TF screen, UCSC metadata only",
             "The same individuals may appear on both days. Batches are not donors.",
             "Control denotes NT only. WT, combined conditions and Technical rows are excluded in order.",
             "all_k requires k cells per condition and k controls in each of four donors.",
             "day_set_k uses all donors present that day, including absent cell types as zeros.",
             "one_or_more_k and two_or_more_k require matched batches per donor in all four donors.",
             "These counts describe coverage only. Expression reproducibility is untested."]
    for name, table in tables.items():
        table.to_csv(dest / (name+".csv"), index=False)
        lines.extend(["", name, table.to_string(index=False)])
    (dest / "review.txt").write_text("\n".join(lines)+"\n", encoding="utf8")
    manifest = dict(source=URL, sha256=SHA, cells=len(raw), fields=FIELDS,
                    accession="GSE284197", conditions=44, thresholds=[1, 10, 25],
                    tables={k: digest(dest / (k+".csv")) for k in tables})
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return tables
