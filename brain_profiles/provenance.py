"""11. Retrospective metadata and record linkage audit of the 2021 neuronal release."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy import sparse

from . import lane_sources as ls, published_counts as pub, supervised as s
from .core import check_counts
from .data import digest, get

STUDY = s.STUDY
LANES = ls.LANES[STUDY]


def metadata(obs):
    """A label replay checks the export's internal consistency only."""
    lane = obs.batch.astype("string").fillna("").str.strip()
    if set(lane) != set(s.BATCHES):
        raise ValueError("Unexpected lane identifiers")
    raw = obs.get("guide_id", pd.Series("", index=obs.index))
    guide = raw.astype("string").fillna("").str.strip().str.upper()
    label = obs.perturbation.astype("string").fillna("").str.strip().str.upper()
    frame = pd.DataFrame(dict(lane=lane.to_numpy(), barcode=[ls._barcode(t) for t in obs.index],
                              guide=guide.to_numpy(), label=label.to_numpy()))
    frame["ambiguous"] = frame.barcode.isna() | frame.duplicated(["lane", "barcode"], keep=False)
    frame["multi"] = frame.guide.str.contains(";", regex=False)
    frame["comparable"] = ~frame.multi & frame.guide.ne("") & frame.label.ne("")
    parsed = frame.guide.str.split("_").str[0]
    parsed = parsed.mask(parsed.str.startswith("NON-TARGET"), "CONTROL")
    frame["mismatch"] = frame.comparable & parsed.ne(frame.label)
    conflict = frame[frame.comparable].groupby("guide").label.nunique()
    frame["conflict"] = frame.guide.isin(conflict[conflict > 1].index)
    multi_lane = frame.groupby("barcode").lane.nunique()
    frame["reused_across_lanes"] = frame.barcode.isin(multi_lane[multi_lane > 1].index)
    audit = frame.groupby("lane").agg(
        rows=("label", "size"), invalid_keys=("ambiguous", "sum"),
        cross_lane_reuse=("reused_across_lanes", "sum"), multi=("multi", "sum"),
        replayed=("comparable", "sum"), disagreement=("mismatch", "sum"),
        conflicting_rows=("conflict", "sum")).reset_index()
    return frame, audit


def source_labels(frame, path):
    """Optional independent annotation export. Aggregate counts only, no reassignment."""
    if not path:
        return dict(status="no separate cell-level source", rows=len(frame), compared=0)
    source = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False,
                         usecols=["lane", "barcode", "guide_id"])
    source["lane"] = source.lane.str.strip()
    source["barcode"] = source.barcode.map(ls._barcode)
    source["original"] = source.guide_id.str.strip().str.upper()
    keys = ["lane", "barcode"]
    if (not set(source.lane) <= set(s.BATCHES) or source.barcode.isna().any()
            or source.duplicated(keys).any() or source.original.eq("").any()):
        raise ValueError("Ambiguous source keys or missing source annotation")
    joined = frame[~frame.ambiguous & frame.comparable].merge(
        source, on=keys, how="inner", validate="one_to_one")
    return dict(status="supplied file comparison", rows=len(frame), source_rows=len(source),
                compared=len(joined), exact=int(joined.original.eq(joined.guide).sum()),
                different=int(joined.original.ne(joined.guide).sum()))


def qc(x, symbols, meta, train):
    """Only training and control expression enters the threshold comparison."""
    allowed = set(train.target) | {"CONTROL"}
    if (set(train.role) != {"train"} or not train.target.map(s.zs.partition).eq("development").all()
            or x.shape != (len(meta), len(symbols))):
        raise ValueError("Expected primary training grid and aligned inputs")
    ids = np.flatnonzero(meta.label.isin(allowed))
    z = check_counts(sparse.csr_matrix(x, copy=False)[ids])
    z.sum_duplicates()
    z.eliminate_zeros()
    sub = meta.iloc[ids].reset_index(drop=True).copy()
    expected = train.set_index(["batch", "target"]).treated.to_dict()
    expected.update({(b, "CONTROL"): int(g.controls.iloc[0]) for b, g in train.groupby("batch")})
    if sub.groupby(["lane", "label"]).size().to_dict() != expected:
        raise ValueError("Training or control counts differ from the locked 05 plan")
    names = pd.Index([str(t).strip().upper() for t in symbols])
    mito = names.str.startswith("MT-")
    if not mito.any():
        raise ValueError("Missing mitochondrial annotations for the published QC check")
    depth = np.asarray(z.sum(axis=1, dtype=float)).ravel()
    if (depth <= 0).any():
        raise ValueError("Empty training or control row")
    fraction = np.asarray(z[:, mito].sum(axis=1, dtype=float)).ravel() / depth
    sub["detected"] = np.diff(z.indptr)
    sub["pct_mito"] = 100*fraction
    sub["arm"] = np.where(sub.label == "CONTROL", "control", "train")
    sub["above_2000"] = sub.detected > 2000
    sub["literal"] = sub.above_2000 & (fraction < .0015)
    sub["fraction_sensitivity"] = sub.above_2000 & (fraction < .15)
    report = sub.groupby(["lane", "arm"]).agg(
        rows=("arm", "size"), median_genes=("detected", "median"),
        median_pct_mito=("pct_mito", "median"), gt_2000=("above_2000", "sum"),
        printed_lt_0_15pct=("literal", "sum"), alternate_lt_15pct=("fraction_sensitivity", "sum"))
    return z, sub, report.reset_index()


def source_lane(matrix, lane_meta, lane_sub, x, symbols):
    """Reconcile row keys and compare sparse counts for every eligible unique key."""
    raw_names = matrix["barcodes"].asstr()[:]
    raw = ls._unique(raw_names)
    idx = lane_sub.index[~lane_sub.ambiguous & lane_sub.barcode.isin(raw)]
    order = np.array([raw[k] for k in lane_sub.loc[idx, "barcode"]], dtype=int)
    ptr = np.asarray(matrix["indptr"][:], dtype=np.int64)
    if len(ptr) != len(raw_names)+1 or (np.diff(ptr) < 0).any():
        raise ValueError("Invalid expression matrix structure")
    symbols_orig = pd.Index([str(t).strip().upper() for t in matrix["features/name"].asstr()[:]])
    symbols_local = pd.Index([str(t).strip().upper() for t in symbols])
    unique = ~symbols_orig.duplicated(keep=False)
    local_ok = ~symbols_local.duplicated(keep=False) & symbols_local.isin(symbols_orig[unique])
    mapping = pd.Series(np.flatnonzero(unique), index=symbols_orig[unique])
    cols = mapping.loc[symbols_local[local_ok]].to_numpy(dtype=int)
    info = dict(raw_cells=len(raw_names), mapped_rows=len(lane_meta),
                mapped_keys=int((~lane_meta.ambiguous & lane_meta.barcode.isin(raw)).sum()),
                eligible=len(lane_sub), genes=len(cols), compared=0, exact=0)
    if len(cols) >= .95 * len(symbols_local) and len(order):
        # Cell Ranger stores CSC genes x cells. Read once as CSR cells x genes.
        original = sparse.csr_matrix((matrix["data"][:], matrix["indices"][:], ptr),
                                     shape=(len(raw_names), len(symbols_orig)))
        original.sum_duplicates()
        original.eliminate_zeros()
        ptr = original.indptr
        for start in range(0, len(order), 512):
            part = slice(start, start+512)
            a = original[order[part]][:, cols]
            b = x[idx[part].to_numpy()][:, local_ok]
            info["compared"] += a.shape[0]
            info["exact"] += int(np.sum(np.diff((a != b).indptr) == 0))
    status = "checked"
    if info["compared"] != info["eligible"] or info["mapped_keys"] != len(lane_meta):
        status = "partial alignment"
    if info["exact"] != info["compared"]:
        status = "count mismatch"
    return dict(info, status=status), np.diff(ptr)


def geo(cache, meta, sub, x, symbols):
    import h5py
    out, features = [], []
    for number, acc in enumerate(LANES, 1):
        lane = str(number)
        filename = f"{acc}_CRISPRi_filtered_feature_bc_matrix_lib{lane}.h5"
        url = f"{ls.PREFIX}/{acc}/suppl/{filename}"
        print("Linking original counts", acc, flush=True)
        info = dict(lane=lane, accession=acc)
        try:
            path = get(url, cache / "geo10" / filename)
            info["sha256"] = digest(path)
            with h5py.File(path, "r") as handle:
                result, detected = source_lane(handle["matrix"], meta[meta.lane == lane],
                                               sub[sub.lane == lane], x, symbols)
                info.update(result)
                features.append(detected)
        except (OSError, KeyError, ValueError, requests.RequestException) as exc:
            info.update(status="unverified " + type(exc).__name__)
            print(acc, info["status"], str(exc)[:120])
        out.append(info)
    full = np.concatenate(features) if len(features) == len(LANES) else None
    return pd.DataFrame(out), full



def run(root, dest, environment=None, *, mapping=None, table5=None):
    root, dest = Path(root), Path(dest)
    state, dev = s.locked_plan(root)
    train = dev[dev.role == "train"]
    cache = root / "supervised" / "cache"
    dest.mkdir(parents=True, exist_ok=False)
    record = dict(audit=s.AUDIT_ID, plan_sha256=s.PLAN_SHA, environment=environment or {},
                  study=STUDY, checksum=state["studies"][STUDY]["checksum"],
                  expression_roles=["train", "control"], status="started")
    manifest = dest / "manifest.json"
    manifest.write_text(json.dumps(record, indent=2), encoding="utf8")
    print("Checking scPerturb identifiers and guide fields", flush=True)
    counts, obs, symbols, checksum = s.n.public_study(STUDY, cache)
    if checksum != record["checksum"]:
        raise ValueError("Study checksum differs from the 05 audit")
    meta, labels = metadata(obs)
    x, sub, checks = qc(counts, symbols, meta, train)
    del counts, obs
    linked = source_labels(meta, mapping)
    if mapping:
        record["mapping_sha256"] = digest(mapping)
    print("Comparing published aggregate annotations", flush=True)
    supplement, record["supplement_sources"] = pub.compare(cache, meta.guide, table5)
    lanes, detected = geo(cache, meta, sub, x, symbols)
    anchors = pd.DataFrame([
        dict(stage="GEO filtered cells", paper_approx=58000,
             observed=len(detected) if detected is not None else None),
        dict(stage="GEO median genes per cell", paper_approx=4341,
             observed=float(np.median(detected)) if detected is not None else None),
        dict(stage="Table 5 cells", paper_approx=35000,
             observed=supplement.get("published_cells")),
        dict(stage="scPerturb rows (different stage)", paper_approx=None, observed=len(meta)),
        dict(stage="05 training and controls", paper_approx=None, observed=len(sub)),
    ])
    tables = dict(checkpoints=anchors, identifiers=labels, counts=lanes,
                  table5=pd.DataFrame([supplement]), independent_map=pd.DataFrame([linked]),
                  qc=checks)
    s.audit.write_tables(dest, tables)
    record["tables"] = {name: digest(dest / (name + ".csv")) for name in tables}
    cautions = []
    if not lanes.status.eq("checked").all():
        cautions.append("Review incomplete or discordant original count linkage.")
    if labels.replayed.sum() != len(meta) or labels.disagreement.sum() or labels.conflicting_rows.sum():
        cautions.append("Some annotation rows are unresolved or inconsistent.")
    if "shared_ids" not in supplement:
        cautions.append("Published guide counts could not be reconciled automatically.")
    if linked["compared"] != len(meta) or linked.get("different", 0):
        cautions.append("Cell-level assignments remain unverified or discordant.")
    else:
        cautions.append("Supplied identifiers agree. Confirm the file is independent of scPerturb.")
    lines = ["11 | GSE152988 annotation and provenance audit", "Plan " + s.PLAN_SHA,
             "Code " + str(record["environment"].get("commit", "local")), *cautions,
             "Guide replay uses related fields. Counts alone cannot validate cell assignments.",
             "The original stages differ. Mitochondrial thresholds are descriptive only.",
             "Training and control expression only for linked QC. No holdout outcome scores."]
    for name, frame in tables.items():
        lines.extend(["", name, frame.drop(columns="sha256", errors="ignore").round(5).to_string(index=False)])
    review = dest / "review.txt"
    review.write_text("\n".join(lines) + "\n", encoding="utf8")
    record.update(status="complete", cautions=cautions, review_sha256=digest(review))
    manifest.write_text(json.dumps(record, indent=2), encoding="utf8")
    return tables
