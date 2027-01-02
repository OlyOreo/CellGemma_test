"""Notebook 29. Measured cross-screen replication in day-7 inhibitory neurons."""
from itertools import combinations, permutations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from . import donor_audit as da, lineage_coverage as lc, screen_files as sf
from . import reliability as rel
from .data import digest

SNAPSHOT = "day7_aggregate_inputs.npz"
ORIGINAL = "9ccbe97ef3d9658608f4b0284ed109821499adb82410636d08950bf7c9cabafa"
BASE = lc.URL.rsplit("/", 1)[0] + "/"
FILES = {"features.tsv.gz": (98597, "7d92d65ec2"),
         "barcodes.tsv.gz": (744838, "749d2b6258"),
         "matrix.mtx.gz": (970854980, "28c43b4293")}
SHA = {"features.tsv.gz": "393b603039f384046e9d44ea27b7916bca50cb13ec836f873cc06d54899184df",
       "barcodes.tsv.gz": "ead141bc66c8115a8a7ef28e16857a8d915c121fed662673c2f4a3d64c027f7a",
       "matrix.mtx.gz": "3fd0295dffd66f125dce92057986a1b8b2c3cbeb726a88c91d8e3ff0cd4a3fe7"}
TARGETS = ("ARX", "NR2E1", "SOX2")
ARMS = (*TARGETS, lc.NT)
PRIMARY = ("L01", "L02", "L04", "L05", "L06")
SECONDARY = (*PRIMARY, "L09")
METHODS = ("clone5", "clean_cells5", "cells5", "cells6")


def fetch(cache):
    """Optional resumable transfer into the separate lineage cache."""
    for name in FILES:
        sf.fetch(cache, name, source=(BASE, FILES))


def reference(path):
    """Use the three shared measurements in the reviewed development aggregate."""
    if digest(path) != ORIGINAL:
        raise ValueError("Unexpected development snapshot")
    with np.load(path, allow_pickle=False) as data:
        labels, genes = data["labels"].tolist(), data["genes"].tolist()
        coverage = pd.DataFrame(json.loads(data["coverage"].item()))
        info = json.loads(data["info"].item())
        values = data["y"][:, [labels.index(k) for k in TARGETS]].astype(float)
    if (info["units"] != "integer counts" or info["masked_symbols"] != 44
            or info["sha256"]["meta.tsv"] != da.SHA or len(labels) != 22
            or coverage.donor.tolist() != [1,1,2,2,3,3,4,4]
            or coverage.duplicated(["donor","batch"]).any()
            or values.shape != (8,3,38549) or len(set(genes)) != 38549
            or not np.isfinite(values).all()):
        raise ValueError("Unexpected original design")
    return values.reshape(4,2,3,-1), labels, genes


def design(raw, prior, labels):
    """Reconstruct Notebook 28 eligibility without expression values."""
    previous = set(prior.loc[prior.timepoint.eq("D7"), "individual"])
    grid, _, info = lc.support(raw, previous, labels)
    if (len(previous) != 4 or info["donors"] != 9 or info["overlap"] != list(TARGETS)
            or info["selected_cells"] != 9089 or info["in_cells"] != 18814):
        raise ValueError("Metadata do not match Notebook 28")
    plans = {}
    for unit, expected in [("unshared_consistent_clones", PRIMARY), ("cells", SECONDARY)]:
        g = grid.loc[grid.unit.eq(unit) & grid.minimum.ge(10)]
        use = g.loc[g.groupby("donor").donor.transform("size").ge(2)]
        plan = sorted(zip(use.donor, use.batch_name))
        if tuple(d for d,_ in plan) != tuple(d for d in expected for _ in range(2)):
            raise ValueError("Different eligible donors or captures")
        plans[unit] = plan
    five, six = plans["unshared_consistent_clones"], plans["cells"]
    if five != six[:10]:
        raise ValueError("Captures changed between methods")
    codes = {d:f"L{i:02d}" for i,d in enumerate(sorted(raw.individual.unique()), 1)}
    groups = raw.groupby("unique_clone")[["batch_name", "Gene_target"]].nunique()
    clean = groups.index[groups.eq(1).all(axis=1)]
    selected = raw.loc[raw.supervised_name.eq("IN") & raw.Gene_target.isin(ARMS)].copy()
    selected["donor"] = selected.individual.map(codes)
    selected["clean"] = selected.unique_clone.isin(clean)
    keep = pd.MultiIndex.from_frame(selected[["donor","batch_name"]]).isin(six)
    return selected.loc[keep].set_index("cellId"), five, six, grid


def aligned_inputs(folder, cache, lineage_file=None):
    folder, cache = Path(folder), Path(cache)
    src, labels, genes = reference(folder/SNAPSHOT)
    lineage = lc.locate(folder) if lineage_file is None else Path(lineage_file)
    meta = folder/"meta.tsv"
    if digest(meta) != da.SHA or digest(lineage) != lc.SHA:
        raise ValueError("Mismatched screen annotations")
    hashes = {k:sf.verify(cache/k,v) for k,v in FILES.items()}
    if hashes != SHA:
        raise ValueError("Unexpected lineage file digests")
    prior = pd.read_csv(meta, sep="\t", dtype=str, keep_default_na=False, usecols=da.FIELDS)
    raw = pd.read_csv(lineage, sep="\t", dtype=str, keep_default_na=False,
                      usecols=lc.FIELDS+["Expressed Genes","n_genes_by_counts"])
    selected, five, six, grid = design(raw, prior, labels)
    excluded = set(da.prepare(prior)[0].condition) - {da.CONTROL}
    ids, mask, hits = sf.axes(cache, raw, excluded)
    names = pd.read_csv(cache/"features.tsv.gz", sep="\t", header=None, dtype=str,
                        keep_default_na=False)
    symbols = names[int(names.shape[1] > 1)].str.upper().str.strip()
    if (len(ids) != 129003 or len(excluded) != 44 or hits != 44
            or symbols[mask].tolist() != genes or len(symbols) != 38593):
        raise ValueError("Unverified feature panel or barcodes")
    keep = ids.isin(selected.index)
    cells = selected.loc[ids[keep]]
    if len(cells) != len(selected) or len(cells) != 6748:
        raise ValueError("Incomplete barcode join")
    hashes.update(original_aggregate=ORIGINAL, original_meta=da.SHA, lineage_meta=lc.SHA)
    return src, mask, keep, cells, five, six, grid, hashes


def profiles(x, cells, blocks, *, by_clone, clean):
    """Give each clone or each cell equal weight within an arm and capture."""
    if x.shape[0] != len(cells) or not cells.index.is_unique or (by_clone and not clean):
        raise ValueError("Invalid cell order or clone policy")
    use = cells.reset_index(drop=True)
    if clean:
        use = use.loc[use.clean]
    groups = use.groupby(["donor","batch_name","Gene_target"]).groups
    rows, columns, weights, counts = [], [], [], []
    for donor, batch in blocks:
        for label in ARMS:
            key = (donor, batch, label)
            if key not in groups:
                raise ValueError("Missing arm in locked capture")
            idx = groups[key].to_numpy()
            ids, unique = pd.factorize(use.loc[idx, "unique_clone"])
            n = len(unique)
            if len(idx) < 10 or (clean and n < 10) or (ids < 0).any():
                raise ValueError("Not enough observations")
            w = 1/(n*np.bincount(ids)[ids]) if by_clone else np.full(len(idx), 1/len(idx))
            rows.extend([len(counts)]*len(idx))
            columns.extend(idx)
            weights.extend(w)
            counts.append(dict(donor=donor, capture=batch, label=label, cells=len(idx), clones=n))
    mapping = sparse.csr_matrix((weights,(rows,columns)), shape=(len(counts),len(cells)))
    np.testing.assert_allclose(np.asarray(mapping.sum(axis=1)).ravel(), 1., atol=1e-12)
    avg = (mapping @ x).toarray().reshape(len(blocks),len(ARMS),-1)
    delta = avg[:,:-1]-avg[:,[-1]]
    return delta.reshape(len(blocks)//2,2,len(TARGETS),-1), pd.DataFrame(counts)


def aggregate_counts(src, mask, keep, cells, five, six, grid, hashes, x):
    if x.shape != (int(keep.sum()), len(mask)) or len(cells) != x.shape[0]:
        raise ValueError("Selected rows or features changed")
    x, units = sf.normalized(x, cells)
    if units["units"] != "integer counts" or "Expressed Genes" not in units["matched_fields"]:
        raise ValueError("Expression scale or detected gene counts differ from the release")
    # Calculate depth before removing direct targets.
    x = x[:,mask]
    arrays, coverage = {}, []
    for name in METHODS:
        blocks = six if name == "cells6" else five
        clean = name in ("clone5","clean_cells5")
        values, sizes = profiles(x, cells, blocks, by_clone=name=="clone5", clean=clean)
        unit = "unshared_consistent_clones" if clean else "cells"
        expected = grid.loc[grid.unit.eq(unit)].set_index(["donor","batch_name"])
        for row in sizes.itertuples():
            key = "NT" if row.label == lc.NT else row.label
            if expected.loc[(row.donor,row.capture),key] != (row.clones if clean else row.cells):
                raise ValueError("Counts drifted from Notebook 28")
        arrays[name] = values
        coverage.append(sizes.assign(method=name))
    np.testing.assert_allclose(arrays["cells5"], arrays["cells6"][:5], atol=1e-12)
    manifest = dict(source=lc.URL, source_matrix=BASE+"matrix.mtx.gz", files=hashes, units=units,
                    genes=int(mask.sum()), excluded=44, labels=TARGETS, primary=PRIMARY,
                    secondary=SECONDARY, original_donors=4, outer_scored=False,
                    model_fitted=False, numpy=np.__version__, pandas=pd.__version__)
    return src, arrays, pd.concat(coverage, ignore_index=True), manifest


def center(values):
    v = np.asarray(values, dtype=float)
    if v.ndim != 4 or v.shape[1:3] != (2,3) or v.shape[3] < 2 or not np.isfinite(v).all():
        raise ValueError("Expected donor x two captures x three labels x genes")
    return v-v.mean(axis=2, keepdims=True)


def gaps(grids):
    """Within each row compare the diagonal with the other two columns."""
    g = np.asarray(grids)
    if g.shape[-2:] != (3,3) or not np.isfinite(g).all():
        raise ValueError("Three complete target rows required")
    matched = np.diagonal(g, axis1=-2, axis2=-1)
    other = (g.sum(axis=-1)-matched)/2
    return matched, other, matched-other


def assignments(grids):
    """Apply one common assignment across all donors, including identity."""
    rows = []
    for order in permutations(range(3)):
        matched, other, gap = gaps(grids[:,:,list(order)])
        rows.append(dict(order="/".join(TARGETS[i] for i in order),
                         correct=order==(0,1,2), matched=matched.mean(),
                         mismatched=other.mean(), gap=gap.mean()))
    table = pd.DataFrame(rows)
    ref = table.iloc[0].gap
    table["ties_or_beats_correct"] = (table.gap > ref) | np.isclose(
        table.gap, ref, rtol=1e-12, atol=1e-14)
    return table.sort_values("gap", ascending=False, kind="stable").reset_index(drop=True)


def compare(original, lineage, donors):
    """Compare the original donor mean to individual lineage donors without fitting."""
    x, y = center(original), center(lineage)
    if (len(x) != 4 or x.shape[-1] != y.shape[-1] or len(y) != len(donors)
            or len(set(donors)) != len(donors) or len(y) < 2):
        raise ValueError("Invalid replication design")
    src, query = x.mean(axis=1), y.mean(axis=1)
    reference = src.mean(axis=0)

    def similarity(ref):
        return rel.unit(ref) @ rel.unit(query).transpose(0,2,1)

    grids = similarity(reference)
    matched, other, gap = gaps(grids)
    perm = assignments(grids)
    ds, labels, pairs, raw, omissions = [], [], [], [], []
    for d, code in enumerate(donors):
        ds.append(dict(donor=code, matched=matched[d].mean(), mismatched=other[d].mean(),
                       gap=gap[d].mean(), positive_targets=int((gap[d]>0).sum())))
        for i,label in enumerate(TARGETS):
            labels.append(dict(donor=code, label=label, matched=matched[d,i],
                               mismatched=other[d,i], gap=gap[d,i]))
            for j,observed in enumerate(TARGETS):
                raw.append(dict(donor=code, original=label, lineage=observed, r=grids[d,i,j]))
        for i,j in combinations(range(3),2):
            a = rel.unit(reference[i]-reference[j])
            b = rel.unit(query[d,i]-query[d,j])
            pairs.append(dict(donor=code, contrast=TARGETS[i]+" - "+TARGETS[j], r=a @ b))
        keep = np.arange(len(donors)) != d
        omissions.append(dict(cohort="lineage", omitted=code, gap=gap[keep].mean()))
    for i in range(len(src)):
        ref = np.delete(src,i,axis=0).mean(axis=0)
        omissions.append(dict(cohort="original", omitted=f"O{i+1}", gap=gaps(similarity(ref))[2].mean()))
    all_omissions = pd.DataFrame(omissions)
    quality = []
    for cohort,rows,names in [("original",x,["O1","O2","O3","O4"]), ("lineage",y,donors)]:
        for code,donor in zip(names,rows,strict=True):
            m,o,g = gaps(rel.unit(donor[0]) @ rel.unit(donor[1]).T)
            quality.append(dict(cohort=cohort, donor=code, matched=m.mean(),
                                mismatched=o.mean(), gap=g.mean()))
    result = dict(donors=len(donors), matched=matched.mean(), mismatched=other.mean(),
                  gap=gap.mean(), donors_positive=int((gap.mean(axis=1)>0).sum()),
                  targets_positive=int((gap.mean(axis=0)>0).sum()),
                  ties_or_better=int(perm.ties_or_beats_correct.sum()), assignments=len(perm),
                  min_drop_original=all_omissions.query("cohort=='original'").gap.min(),
                  min_drop_lineage=all_omissions.query("cohort=='lineage'").gap.min())
    return dict(summary=pd.DataFrame([result]), donors=pd.DataFrame(ds),
                targets=pd.DataFrame(labels), contrasts=pd.DataFrame(pairs),
                correlations=pd.DataFrame(raw), omissions=all_omissions,
                capture_agreement=pd.DataFrame(quality), assignments=perm)


def evaluate(src, arrays, coverage, manifest, dest):
    if set(arrays) != set(METHODS):
        raise ValueError("Missing sensitivity analysis")
    tables = {}
    for name in METHODS:
        scores = compare(src, arrays[name], SECONDARY if name=="cells6" else PRIMARY)
        for k,t in scores.items():
            tables.setdefault(k,[]).append(t.assign(method=name))
    tables = {k:pd.concat(v, ignore_index=True) for k,v in tables.items()}
    tables["coverage"] = coverage
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    for key,table in tables.items():
        table.to_csv(dest/(key+".csv"),index=False)
    (dest/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    return tables


def run(folder, cache, dest, lineage_file=None):
    """CPU replay from the original aggregate and verified lineage files."""
    inputs = aligned_inputs(folder, cache, lineage_file)
    _, mask, keep, *_ = inputs
    x = sf.read_matrix(Path(cache)/"matrix.mtx.gz", len(mask), keep, chunksize=800000)
    return evaluate(*aggregate_counts(*inputs, x), dest)


def plot(tables):
    """Individual donors and pairwise contrasts. The third target cancels in each contrast."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import MaxNLocator

    def primary(key):
        x = tables[key]
        return x.loc[x.method.eq("clone5")]

    ds = primary("donors").set_index("donor").loc[list(PRIMARY)]
    pairs = primary("contrasts")
    panel = pairs.pivot(index="donor", columns="contrast", values="r").loc[
        list(PRIMARY),pairs.contrast.unique()]
    fig = plt.figure(figsize=(11,5.65),facecolor="white")
    ink, teal, rust, sub = "#142D42", "#006F71", "#AD4827", "#445E6C"
    fig.text(.047,.918,"Day 7   /   Cross-screen agreement in inhibitory neurons",
             fontsize=18,color=ink,weight="bold")
    fig.text(.047,.854,"Four original donors compared with five new donors. Each row represents one new donor.",
             fontsize=11,color=sub)
    ax = fig.add_axes([.11,.235,.39,.48])
    ax2 = fig.add_axes([.562,.235,.39,.48])
    fig.text(.047,.76,"Target matching",fontsize=13,weight="bold",color=ink)
    fig.text(.562,.76,"Agreement for each target pair",fontsize=13,weight="bold",color=ink)
    y = np.arange(len(ds))
    for j,(_,s) in enumerate(ds.iterrows()):
        ax.plot([s.matched,s.mismatched],[j,j],lw=2.7,color="#C9D6DC",zorder=1)
    ax.scatter(ds.matched,y,marker="o",color=teal,s=82,label="Same target",zorder=3)
    ax.scatter(ds.mismatched,y,marker="s",color=rust,s=56,label="Other targets",zorder=2)
    ax.axvline(0,color="#84929B",lw=1,zorder=0)
    ax.set_yticks(y,ds.index)
    ax.set_ylim(len(y)-.5,-.5)
    ax.margins(x=.12)
    ax.grid(axis="x",lw=.5,color="#DAE3E6")
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.tick_params(axis="both",colors=ink,length=0,pad=7)
    ax.legend(loc="upper center",bbox_to_anchor=(.5,-.13),ncol=2,
              frameon=False,fontsize=10,handletextpad=.25,columnspacing=1.1)
    palette = LinearSegmentedColormap.from_list("replication",[rust,"#F7F8F8",teal])
    bound = max(.01,np.abs(panel.to_numpy()).max()*1.05)
    ax2.imshow(panel,aspect="auto",vmin=-bound,vmax=bound,cmap=palette)
    ax2.set_xticks(range(panel.shape[1]),[s.replace(" - "," − ") for s in panel.columns])
    ax2.tick_params(length=0,pad=8,colors=ink,labelsize=9.5)
    ax2.set_yticks([])
    for i,row in enumerate(panel.to_numpy()):
        for j,v in enumerate(row):
            ax2.text(j,i,f"{v:+.3f}",fontsize=11,ha="center",va="center",
                     color="white" if abs(v)/bound>.63 else ink)
    for ax_ in (ax,ax2):
        for spine in ax_.spines.values():
            spine.set_visible(False)
    fig.text(.047,.043,"Pearson r across 38,549 genes. The right panel correlates the difference between two targets across screens.",
             fontsize=10,color=sub)
    return fig
