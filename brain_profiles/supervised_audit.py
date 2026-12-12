"""Inventory public neuronal studies for grouped validation, without fitting a model."""
import json
import math
from pathlib import Path
import re
from shutil import copyfile

import numpy as np
import pandas as pd

from . import neuronal as n, zero_shot as zs
from .core import check_counts
from .data import digest

# Already inspected during pilot development, including when starting with an empty Drive.
PILOT = frozenset({"HACD2", "HMGCS1", "KIF1A", "MAP3K12", "MAT2A"})
UNKNOWN = {"", "na", "n/a", "unknown", "nan", "none", "null", "missing", "<na>", "unassigned"}
FIELDS = {
    "donor": {"donor", "donorid", "subject", "subjectid", "patient", "patientid", "individual", "individualid"},
    "line": {"line", "lineid", "cellline", "celllineid", "ipscline", "ipsclineid"},
    "replicate": {"replicate", "replicateid", "biologicalreplicate", "biorep", "bioreplicate"},
    "sample": {"sample", "sampleid", "biosample", "biosampleid", "library", "libraryid"},
}


def prior_runs(root):
    """Read selection metadata only. A selected target is conservatively treated as seen."""
    seen, history, warnings = set(PILOT), [], []
    for directory in sorted(Path(root).glob("benchmark_*"), reverse=True):
        path = directory / "run.json"
        try:
            cfg = json.loads(path.read_text(encoding="utf8"))
            data = cfg["inputs"]
            targets = data["selected"]
            revision = data["revision"]
            if (cfg["mode"] != "benchmark" or not isinstance(targets, list)
                    or not all(isinstance(t, str) for t in targets)
                    or not re.fullmatch("[0-9a-f]{40}", revision)):
                raise ValueError("Unexpected benchmark metadata")
            seen.update(t.strip().upper() for t in targets)
            history.append(dict(run=path.parent.name, revision=revision, count=len(targets),
                                hgnc=data.get("hgnc_sha256")))
        except (OSError, KeyError, TypeError, ValueError) as err:
            warnings.append(f"Check {path.parent.name} before trusting any split ({err})")
    return seen, history, warnings


def stage_cache(original, cache):
    """Seed a separate download cache with intact copies of earlier inputs."""
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    for name in ["hgnc_complete_set.txt", *n.STUDIES.values()]:
        old, new = Path(original) / name, cache / name
        stamp = old.with_name(old.name + ".json")
        if new.exists() or not (old.is_file() and stamp.is_file()):
            continue
        try:
            info = json.loads(stamp.read_text(encoding="utf8"))
            if info["sha256"] != digest(old):
                continue
        except (OSError, KeyError, TypeError, ValueError):
            continue
        copyfile(old, new)
        copyfile(stamp, new.with_name(name + ".json"))


def _unit_coverage(study, obs, keep):
    """Summarize candidate identifiers without exporting individual identifiers."""
    rows = []
    for kind, aliases in FIELDS.items():
        matches = [c for c in obs if re.sub("[^a-z0-9]", "", str(c).lower()) in aliases]
        if not matches:
            rows.append(dict(study=study, kind=kind, field="", distinct=None,
                             missing=int(keep.sum()), status="absent"))
        for col in matches:
            values = obs[col].iloc[np.flatnonzero(keep)].astype("string").str.strip()
            missing = values.isna() | values.str.lower().isin(UNKNOWN)
            rows.append(dict(study=study, kind=kind, field=str(col),
                             distinct=int(values[~missing].nunique()), missing=int(missing.sum()),
                             status="verify provenance" if (~missing).any() else "unavailable"))
    return pd.DataFrame(rows)


def coverage(study, counts, obs, symbols, ref, coding, *, min_features=200, min_cells=10,
             min_genes=1000):
    """Study-specific QC on unique aligned genes. Never compute response values."""
    if study not in n.STUDIES or min(min_cells, min_features, min_genes) < 1:
        raise ValueError("Choose a supported neuronal study and positive thresholds")
    if counts.shape != (len(obs), len(symbols)) or not {"batch", "perturbation"} <= set(obs):
        raise ValueError("Expected matching dimensions, batch and perturbation")
    batch = obs.batch.astype("string").str.strip()
    if (not len(obs) or batch.isna().any() or batch.str.lower().isin(UNKNOWN).any()
            or pd.MultiIndex.from_arrays([batch, obs.index]).has_duplicates):
        raise ValueError("Check empty data, missing batches or duplicate cell IDs within batch")
    cols, genes = n.align(symbols, ref, coding, min_genes)
    x = check_counts(counts)[:, cols].tocsr()
    x.eliminate_zeros()
    detected = np.diff(x.indptr)
    keep = detected >= min_features
    labels = obs.perturbation.astype("string").fillna("").str.strip().str.upper()
    frame = pd.DataFrame(dict(batch=batch.to_numpy(), target=labels.to_numpy(), passed=keep,
                              detected=detected))
    batch_qc = frame.groupby("batch").agg(cells=("passed", "size"), passed=("passed", "sum"),
                                          median_detected=("detected", "median")).reset_index()
    batch_qc.insert(0, "study", study)
    controls = frame[frame.target == "CONTROL"].groupby("batch").passed.sum()
    batch_qc["controls"] = batch_qc.batch.map(controls).fillna(0).astype(int)
    # Classify labels first. Avoid exporting tens of thousands of combination strings.
    simple = (labels.str.fullmatch(r"[A-Z0-9.-]+") & ~labels.str.lower().isin(UNKNOWN)
              & (labels != "CONTROL")).to_numpy(dtype=bool)
    frame["class"] = np.select(
        [frame.target.eq("CONTROL").to_numpy(dtype=bool),
         frame.target.str.lower().isin(UNKNOWN).to_numpy(dtype=bool), ~simple],
        ["control", "missing", "combination_or_nonstandard"], default="single_label")
    labels_qc = frame.groupby(["batch", "class"]).agg(
        cells=("passed", "size"), passed=("passed", "sum"), labels=("target", "nunique")).reset_index()
    labels_qc.insert(0, "study", study)
    pairs = frame[simple].groupby(["batch", "target"]).agg(
        raw_cells=("passed", "size"), treated=("passed", "sum")).reset_index()
    pairs.insert(0, "study", study)
    pairs["controls"] = pairs.batch.map(controls).fillna(0).astype(int)
    pairs["approved"] = pairs.target.isin(coding)
    pairs["described"] = pairs.target.isin(ref.descriptions)
    pairs["in_panel"] = pairs.target.isin(genes)
    pairs["passing_arms"] = (pairs.controls >= min_cells) & (pairs.treated >= min_cells)
    pairs["reason"] = np.select(
        [~pairs.approved, ~pairs.described, pairs.controls < min_cells, pairs.treated < min_cells],
        ["unverified_symbol", "no_description", "few_controls", "few_treated"], default="eligible")
    eligible = pairs[pairs.reason == "eligible"]
    uses = eligible.groupby("batch").size()
    batch_qc["eligible_targets"] = batch_qc.batch.map(uses).fillna(0).astype(int)
    summary = dict(study=study, cells=len(obs), passed=int(keep.sum()), features=len(symbols),
                   aligned=len(genes), batches=len(batch_qc), labels=int(pairs.target.nunique()),
                   targets=int(eligible.target.nunique()), pairs=len(eligible),
                   multi_batch_targets=int((eligible.groupby("target").size() > 1).sum()),
                   control_pools=len(uses), controls_once=int(batch_qc.loc[batch_qc.eligible_targets > 0,
                                                                          "controls"].sum()),
                   treated=int(eligible.treated.sum()))
    sensitivity = []
    for threshold in sorted({min_cells, 10, 25, 50}):
        enough = pairs[(pairs.treated >= threshold) & (pairs.controls >= threshold) & pairs.approved]
        annotated = enough[enough.described]
        sensitivity.append(dict(study=study, min_cells=threshold, approved_targets=enough.target.nunique(),
                                described_targets=annotated.target.nunique(), pairs=len(annotated)))
    reasons = pairs.groupby(["study", "reason"]).agg(
        pairs=("target", "size"), targets=("target", "nunique"), passing_cells=("treated", "sum")
    ).reset_index()
    return dict(summary=pd.DataFrame([summary]), batches=batch_qc, label_qc=labels_qc, reasons=reasons,
                units=_unit_coverage(study, obs, keep), candidates=pairs,
                thresholds=pd.DataFrame(sensitivity), features=pd.DataFrame({"gene": genes}))


def split_plan(audits, primary="GSE124703", seen=(), history_ok=True):
    """Lock one primary study. Assign by target, carry all batches, reserve the other study."""
    if set(audits) != set(n.STUDIES) or primary not in audits:
        raise ValueError("Both public studies are required before planning a split")
    other = next(s for s in audits if s != primary)
    seen = set(seen) | set(PILOT)
    groups = {}
    for study, report in audits.items():
        pairs = report["candidates"]
        groups[study] = pairs[pairs.reason == "eligible"].copy()
    a, b = set(groups[primary].target), set(groups[other].target)
    holdout = {t for t in a | b if zs.partition(t) == "holdout"}
    dev = a - holdout
    available = sorted(dev - seen, key=lambda t: (zs.fingerprint("validation-v1|" + t), t))
    # Round up to a whole target. Always leave a development target for fitting when possible.
    take = min(len(available), max(0, len(dev)-1), math.ceil(len(dev)/5))
    val = set(available[:take])
    train = dev - val
    test = (a & holdout) - seen

    def role(study, t):
        if t in seen and t in holdout:
            return "quarantine"
        if study == primary:
            return "train" if t in train else "validation" if t in val else "holdout"
        if t in train:
            return "external_seen_train"
        if t in val:
            return "external_seen_validation"
        if t in a:
            return "external_shared_holdout"
        return "external_previously_seen" if t in seen else "external_new"

    eligible = pd.concat(groups.values(), ignore_index=True)
    eligible["partition"] = [zs.partition(t) for t in eligible.target]
    eligible["seen_before"] = eligible.target.isin(seen)
    eligible["role"] = [role(s, t) for s, t in zip(eligible.study, eligible.target)]
    eligible["control_pool"] = eligible.study.astype(str) + "/" + eligible.batch.astype(str)
    eligible = eligible.sort_values(["study", "role", "target", "batch"]).reset_index(drop=True)
    per_role = eligible.groupby(["study","role"]).agg(
        targets=("target","nunique"), pairs=("target","size"), treated=("treated","sum"),
        control_pools=("control_pool","nunique"), min_treated=("treated","min"),
        median_treated=("treated","median")).reset_index()
    per_role["complete_grid"] = per_role.pairs == per_role.targets * per_role.control_pools
    per_role["exact_assignment_grid"] = per_role.complete_grid & per_role.targets.between(2, 7)
    if train & val or train & test or val & test or (val | test) & seen or train & holdout:
        raise ValueError("Detected split leakage")

    common = sorted(set(audits[primary]["features"].gene) & set(audits[other]["features"].gene))
    targets = pd.DataFrame({"target":sorted(a | b)})
    targets["primary"] = targets.target.isin(a)
    targets["external"] = targets.target.isin(b)
    targets["seen_before"] = targets.target.isin(seen)
    targets["partition"] = [zs.partition(t) for t in targets.target]
    targets["primary_role"] = [role(primary,t) if t in a else "" for t in targets.target]
    targets["external_role"] = [role(other,t) if t in b else "" for t in targets.target]
    shared_pools = eligible.loc[eligible.role.isin(["train","validation","holdout"])].groupby(
        "control_pool").role.nunique()
    checks = dict(primary=primary, external=other, common_features=len(common),
                  shared_targets=len(a & b), primary_only=len(a-b), external_only=len(b-a),
                  train_targets=len(train), validation_targets=len(val), holdout_targets=len(test),
                  shared_control_pools=int((shared_pools > 1).sum()),
                  external_new=len(b-a-seen), exposed_holdouts=len((a | b) & holdout & seen),
                  three_nonempty=bool(train and val and test),
                  validation_has_two_targets=len(val) >= 2,
                  holdout_has_two_targets=len(test) >= 2,
                  history_readable=bool(history_ok))
    checks["split_status"] = ("review history" if not history_ok else "missing split"
                              if not checks["three_nonempty"] else "target split populated")
    return dict(checks=pd.DataFrame([checks]), plan=eligible, roles=per_role, targets=targets,
                common_features=pd.DataFrame({"gene":common}))


def write_tables(folder, tables):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(folder / (name + ".csv"), index=False)


def run(root, dest, revision="", primary="GSE124703", min_features=200, min_cells=10,
        additional_seen=()):
    """Create a new audit with a manifest. Stop on input failures and preserve completed tables."""
    from .diagnostics import reference

    root, dest = Path(root), Path(dest)
    if primary not in n.STUDIES or min(min_features, min_cells) < 1:
        raise ValueError("Select a supported study and positive thresholds")
    dest.mkdir(parents=True, exist_ok=False)
    cache = root / "supervised" / "cache"
    previous = root / "approach_a"
    seen, history, warnings = prior_runs(previous)
    if not history:
        warnings.append("No prior run metadata found. Confirm the pilot list and any other inspected targets.")
    seen.update(s.strip().upper() for s in additional_seen if s.strip())
    state = dict(primary=primary, min_features=min_features, min_cells=min_cells,
                 prior_runs=history, seen=sorted(seen), warnings=warnings, studies={},
                 validation_rule="validation-v1", status="starting")

    def checkpoint(status):
        state["status"] = status
        (dest / "manifest.json").write_text(json.dumps(state, indent=2), encoding="utf8")

    checkpoint("starting")
    if not revision:
        if history:
            revision = history[0]["revision"]
        else:
            from huggingface_hub import HfApi
            revision = HfApi().model_info("google/cellgemma-e4b").sha
    if not revision or not re.fullmatch("[0-9a-f]{40}", revision):
        raise ValueError("Enter the full model revision SHA or leave it blank")
    if any(r["revision"] != revision for r in history):
        warnings.append("Earlier runs used another model revision. Check the description coverage.")
    state["revision"] = revision
    print("CellGemma reference JSON revision", revision, flush=True)
    stage_cache(previous / "cache", cache)
    coding, hgnc = n.coding_genes(cache)
    state["hgnc_sha256"] = hgnc
    if history and history[0]["hgnc"] and hgnc != history[0]["hgnc"]:
        warnings.append("HGNC differs from the latest pilot. Review the target list before comparing runs.")
    ref, _ = reference(revision, controls=False)
    audits = {}
    for study in n.STUDIES:
        checkpoint("reading " + study)
        print("Checking", study, n.STUDIES[study], flush=True)
        x, obs, symbols, checksum = n.public_study(study, cache)
        state["studies"][study] = dict(checksum=checksum, filename=n.STUDIES[study],
                                       obs_fields=list(map(str, obs.columns)))
        report = coverage(study, x, obs, symbols, ref, coding, min_features=min_features, min_cells=min_cells)
        del x, obs, symbols
        audits[study] = report
        write_tables(dest / study, report)
        print(report["summary"].to_string(index=False), flush=True)
        checkpoint("audited " + study)
    tables = split_plan(audits, primary=primary, seen=seen, history_ok=not warnings)
    for name in ("summary", "batches", "units", "thresholds", "label_qc", "reasons"):
        tables[name] = pd.concat([report[name] for report in audits.values()], ignore_index=True)
    write_tables(dest, tables)
    state["plan_sha256"] = digest(dest / "plan.csv")
    state["common_features_sha256"] = digest(dest / "common_features.csv")
    checkpoint("complete")
    return tables, state
