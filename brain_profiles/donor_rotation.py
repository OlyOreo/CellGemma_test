"""Notebook 26. Hosted donor rotations and paired validation error accounting.

The CPU functions operate on scalar errors only. The hosted runner reuses
the Notebook 24 optimizer, caches, controls, horizon and frozen checkpoint.
"""
import csv
import gc
import io
import json
import math
import time
import zipfile
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .qlora_pilot import (
    MODEL, REVISION, SNAPSHOT, SEEDS, RANK, ALPHA, DROPOUT, LR, DECAY, CLIP,
    MICRO, splits, load_panel, tokenize, require_hosted, download, put_json, ratio,
)
from .qlora_diagnostics import (
    MODES, STEPS_24, SHIFTS, load_precision, capture, fold_data, fit_curve, verify_snapshot_hashes,
)

ROTATION_ID = "day7-donor-rotation-1"
PAIR = ("SOX2", "ARX")
REPORT_FILES = ("settings.json", "curves.json", "paired_errors.csv", "comparisons.csv",
                "endpoint.csv", "timings.json")


def rotations():
    """Within an outer split, change only the roles of the three development donors."""
    result = []
    for s in splits():
        pool = (s.validation_donor, *s.train_donors)
        for donor in pool:
            fit = tuple(sorted(d for d in pool if d != donor))
            result.append(replace(s, train_donors=fit, validation_donor=donor))
    return result


def grid():
    return [(mode, s, seed, shifted) for mode in MODES for s in rotations()
            for seed in SEEDS for shifted in SHIFTS]


def key26(mode, s, seed, shifted):
    arm = "shifted" if shifted else "matched"
    return f"{mode}_f{s.fold}_d{s.validation_donor+1}_{seed}_{arm}"


def check_arm(record, mode, s, seed, shifted):
    """Reject mislabeled, incomplete or internally inconsistent scalar records."""
    identity = dict(mode=mode, seed=seed, shifted=shifted, fold=s.fold, n_val=len(s.validation),
                    validation_donor=s.validation_donor+1, fit_donors=[i+1 for i in s.train_donors],
                    condition_ids=list(s.validation))
    if any(record.get(k) != v for k, v in identity.items()):
        raise ValueError("Arm identity mismatch")
    curve = record["curve"]
    if tuple(p["step"] for p in curve) != STEPS_24 or not 0 < record["calibration"] <= 1:
        raise ValueError("Unexpected checkpoints or calibration")
    for point in curve:
        for name, total in (("condition_mse", "val_sse"), ("zero_mse", "zero_sse")):
            vals = point[name]
            if (len(vals) != len(s.validation) or any(x < 0 or not math.isfinite(x) for x in vals)
                    or not math.isclose(math.fsum(vals), point[total], rel_tol=1e-10)):
                raise ValueError("Condition errors do not match the saved total")
        if (point["zero_mse"] != curve[0]["zero_mse"] or
                not math.isclose(ratio(point["val_sse"], point["zero_sse"]),
                                 point["validation_ratio"], rel_tol=1e-10)):
            raise ValueError("Validation reference changed")
        if not math.isfinite(point["train_ratio"]) or point["train_ratio"] <= 0:
            raise ValueError("Invalid training ratio")


def paired_errors(records, labels):
    """One row per mode, seed, validation donor, condition and checkpoint."""
    if (len(labels) != 22 or len(set(labels)) != 22 or not set(PAIR).issubset(labels)
            or set(records) != {key26(*args) for args in grid()}):
        raise ValueError("Incomplete experiment or unexpected labels")
    for args in grid():
        check_arm(records[key26(*args)], *args)
    rows = []
    originals = splits()
    for mode, s, seed, shifted in grid():
        if shifted:
            continue
        match = records[key26(mode, s, seed, False)]
        shift = records[key26(mode, s, seed, True)]
        ref = records[key26(mode, s, SEEDS[0], False)]
        start = ref["curve"][0]
        for arm in (match, shift):
            point = arm["curve"][0]
            if (ref["calibration"] != arm["calibration"] or start["zero_mse"] != point["zero_mse"]
                    or not np.allclose(start["condition_mse"], point["condition_mse"],
                                       rtol=1e-7, atol=1e-14)):
                raise ValueError("Frozen predictions or references differ within a donor rotation")
        for a, b in zip(match["curve"], shift["curve"], strict=True):
            for j, idx in enumerate(s.validation):
                rows.append(dict(mode=mode, seed=seed, fold=s.fold, donor=s.validation_donor+1,
                                 original=s.validation_donor == originals[s.fold].validation_donor,
                                 step=a["step"], condition_id=idx, condition=labels[idx],
                                 zero=a["zero_mse"][j], frozen=match["curve"][0]["condition_mse"][j],
                                 shifted_frozen=shift["curve"][0]["condition_mse"][j],
                                 matched=a["condition_mse"][j], shifted=b["condition_mse"][j]))
    return rows


def pooled(rows):
    """Use the same observations for every comparator. Gains are percentages."""
    n = len(rows)
    if not n:
        raise ValueError("Empty comparison")
    totals = {k: math.fsum(r[k] for r in rows)
              for k in ("matched", "shifted", "frozen", "shifted_frozen", "zero")}
    def gain(a, b):
        return 100*(1-ratio(totals[a], totals[b]))
    return dict(n=n, conditions=len({r["condition_id"] for r in rows}),
                matched_rmse=math.sqrt(totals["matched"]/n), frozen_rmse=math.sqrt(totals["frozen"]/n),
                shifted_rmse=math.sqrt(totals["shifted"]/n), zero_rmse=math.sqrt(totals["zero"]/n),
                gain_frozen_pct=gain("matched", "frozen"), gain_shift_pct=gain("matched", "shifted"),
                gain_zero_pct=gain("matched", "zero"), shift_gain_frozen_pct=gain("shifted", "shifted_frozen"))


def slices26(rows, labels, endpoint):
    """Delete validation scores only. Do not recalibrate or refit on these omissions."""
    yield "all", "all", rows
    yield "original", "24", [r for r in rows if r["original"]]
    yield "rotated", "new", [r for r in rows if not r["original"]]
    if not endpoint:
        return
    for field in ("fold", "donor"):
        for value in sorted({r[field] for r in rows}):
            yield field, str(value), [r for r in rows if r[field] == value]
            yield "omit_"+field, str(value), [r for r in rows if r[field] != value]
    for s in rotations():
        group = [r for r in rows if r["fold"] == s.fold and r["donor"] == s.validation_donor+1]
        yield "fold_donor", f"{s.fold}/{s.validation_donor+1}", group
    for name in labels:
        yield "omit_condition", name, [r for r in rows if r["condition"] != name]
    yield "omit_pair", "+".join(PAIR), [r for r in rows if r["condition"] not in PAIR]
    group = [r for r in rows if r["fold"] == 1]
    for name in sorted({r["condition"] for r in group}):
        yield "fold1_omit", name, [r for r in group if r["condition"] != name]


def comparisons(pairs, labels):
    groups = {}
    for r in pairs:
        groups.setdefault((r["mode"], r["seed"], r["step"]), []).append(r)
    results = []
    for (mode, seed, step), rows in groups.items():
        for scope, item, keep in slices26(rows, labels, step == STEPS_24[-1]):
            results.append(dict(mode=mode, seed=seed, step=step, scope=scope, item=item, **pooled(keep)))
    return results


def endpoint26(results):
    """Summarize paired errors separately by seed. No adaptive checkpoint selection."""
    summary = []
    for mode in MODES:
        for seed in SEEDS:
            fixed = [r for r in results if r["step"] == STEPS_24[-1] and
                     r["mode"] == mode and r["seed"] == seed]
            def group(scope):
                return [r for r in fixed if r["scope"] == scope]
            def one(scope):
                row, = group(scope)
                return row
            def wins(scope):
                return sum(min(r["gain_frozen_pct"], r["gain_shift_pct"]) > 0 for r in group(scope))
            overall = one("all")
            drop = group("omit_condition")
            summary.append(dict(mode=mode, seed=seed, step=STEPS_24[-1],
                                vs_frozen_pct=overall["gain_frozen_pct"],
                                vs_shift_pct=overall["gain_shift_pct"], vs_zero_pct=overall["gain_zero_pct"],
                                original_pct=one("original")["gain_frozen_pct"],
                                rotated_pct=one("rotated")["gain_frozen_pct"],
                                without_pair_pct=one("omit_pair")["gain_frozen_pct"],
                                worst_omit_pct=min(r["gain_frozen_pct"] for r in drop),
                                rotations_won=wins("fold_donor"), donor_omissions_won=wins("omit_donor"),
                                fold_omissions_won=wins("omit_fold"), condition_omissions_won=wins("omit_condition")))
    return summary


def csv26(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def tables26(records, labels):
    paired = paired_errors(records, labels)
    results = comparisons(paired, labels)
    return {"paired_errors.csv": paired, "comparisons.csv": results, "endpoint.csv": endpoint26(results)}


def package26(session):
    """Rebuild the report from completed arms and use only known report members."""
    dest = session/"results"
    settings = json.loads((dest/"settings.json").read_text(encoding="utf8"))
    records = json.loads((dest/"curves.json").read_text(encoding="utf8"))
    tables = tables26(records, settings["labels"])
    path = session/"CellGemma_26_report.zip"
    tmp = path.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in REPORT_FILES:
            if name in tables:
                z.writestr(name, csv26(tables[name]))
            else:
                z.write(dest/name, name)
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None or tuple(z.namelist()) != REPORT_FILES:
            raise ValueError("Report failed verification")
    tmp.replace(path)
    return path, tables


def settings26(labels, hashes, device, packages):
    return dict(experiment=ROTATION_ID, model=MODEL, revision=REVISION, snapshot=SNAPSHOT,
                hashes=hashes, device=device, packages=packages, modes=list(MODES), seeds=list(SEEDS),
                checkpoints=list(STEPS_24), endpoint=STEPS_24[-1], trainable=13312,
                target="model.layers.41.self_attn.o_proj", rank=RANK, alpha=ALPHA,
                dropout=DROPOUT, lr=LR, decay=DECAY, clip=CLIP, micro=MICRO,
                control="roll training labels by +1 in both fit donors, validate on original mapping",
                labels=labels, omitted_pair=list(PAIR), outer_scored=False,
                index_note="Split indices, fold and condition IDs start at 0. Report donor IDs start at 1.",
                splits=[json.loads(json.dumps(asdict(s))) for s in rotations()])


def progress26(dest, settings):
    """Resume only complete arms from the same VM, same inputs and identical settings."""
    dest.mkdir(exist_ok=True)
    config = dest/"settings.json"
    data = dest/"curves.json"
    if config.exists():
        if json.loads(config.read_text(encoding="utf8")) != settings:
            raise ValueError("Settings changed. Use a fresh runtime.")
    elif data.exists():
        raise ValueError("Results have no corresponding settings")
    else:
        put_json(config, settings)
    records = json.loads(data.read_text(encoding="utf8")) if data.exists() else {}
    expected = {key26(*args): args for args in grid()}
    if not isinstance(records, dict) or not set(records) <= expected.keys():
        raise ValueError("Unexpected stored arm")
    for key, row in records.items():
        check_arm(row, *expected[key])
    return records


def fit_rotations(mode, folder, seq, pad, y, dest, records):
    require_hosted()
    import torch
    started = time.monotonic()
    before = len(records)
    torch.cuda.reset_peak_memory_stats()
    print("Loading", mode, flush=True)
    model, adapter = load_precision(folder, mode)
    y = torch.as_tensor(y, device=next(model.parameters()).device)
    total = len(grid())
    for base in splits():
        pending = [args for args in grid() if args[0] == mode and args[1].fold == base.fold
                   and key26(*args) not in records]
        if not pending:
            continue
        # Inputs are descriptions. The donors change measurements, never token sequences.
        adapter.reset()
        tc = capture(model, seq, pad, base.train)
        vc = capture(model, seq, pad, base.validation)
        for _, s, seed, shifted in pending:
            original, target = fold_data(y, s)
            key = key26(mode, s, seed, shifted)
            print(f"{len(records)+1}/{total}  {key}", end="  ", flush=True)
            rec = fit_curve(model, adapter, seq, pad, tc, vc, original, target, s, seed,
                            shifted, record_conditions=True)
            rec.update(mode=mode, validation_donor=s.validation_donor+1,
                       fit_donors=[d+1 for d in s.train_donors], condition_ids=list(s.validation))
            check_arm(rec, mode, s, seed, shifted)
            records[key] = rec
            put_json(dest/"curves.json", records)
            print(f"saved at {time.monotonic()-started:.0f}s for this precision", flush=True)
        del tc, vc
    return dict(mode=mode, arms=len(records)-before, seconds=time.monotonic()-started,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)


def run26(snapshot, session):
    require_hosted()
    import torch
    from transformers import AutoTokenizer
    session = Path(session).resolve()
    if session.parent != Path("/content") or not session.name.startswith("cellgemma26-"):
        raise RuntimeError("Use a new temporary workspace on hosted Colab")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Choose a hosted GPU with BF16 support")
    docs, y = load_panel(snapshot)
    with np.load(snapshot, allow_pickle=False) as data:
        labels = data["labels"].tolist()
    if len(set(labels)) != 22 or not set(PAIR).issubset(labels):
        raise ValueError("Condition labels do not match the design")
    dest = session/"results"
    folder = session/"verified_weights"
    hashes = download(folder)
    verify_snapshot_hashes(hashes)
    packages = {p: version(p) for p in ("torch", "transformers", "tokenizers", "accelerate",
                                        "bitsandbytes", "huggingface-hub", "safetensors", "numpy")}
    settings = settings26(labels, hashes, torch.cuda.get_device_name(), packages)
    records = progress26(dest, settings)
    print(len(records), "completed fits already present in this session")
    tok = AutoTokenizer.from_pretrained(folder, trust_remote_code=False, local_files_only=True, token=False)
    seq = tokenize(tok, docs)
    log = dest/"timings.json"
    timings = json.loads(log.read_text(encoding="utf8")) if log.exists() else []
    for mode in MODES:
        if any(key26(*args) not in records for args in grid() if args[0] == mode):
            gc.collect()
            torch.cuda.empty_cache()
            timings.append(fit_rotations(mode, folder, seq, tok.pad_token_id, y, dest, records))
            put_json(log, timings)
            gc.collect()
            torch.cuda.empty_cache()
    put_json(log, timings)
    if len(records) != len(grid()):
        raise ValueError("Incomplete rotation grid")
    print("Completed", len(records), "fits. The report can now be built.")
