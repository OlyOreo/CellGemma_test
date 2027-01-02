"""Notebook 24. Hosted-only learning curves for a last-block adapter.

Reuse the exact pilot input, split, objective, loader checks and adapter.
No outer test scoring. Files written by this module contain aggregate diagnostics.
"""
import gc
import json
import math
import time
import zipfile
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .qlora_pilot import (
    MODEL, REVISION, SNAPSHOT, SEEDS, RANK, ALPHA, DROPOUT, LR, DECAY, CLIP,
    MIN_GAIN, MICRO, splits, load_panel, tokenize, attach, require_hosted, download,
    embed, ridge, calibration, objective, ratio, split_train, put_json,
)

EXPERIMENT = "day7-precision-1"
MODES = ("nf4", "bf16")
STEPS_24 = (0, 1, 2, 4, 8, 16, 24, 32, 48, 64)
SHIFTS = (False, True)


def load_precision(folder, mode):
    require_hosted()
    import torch
    import bitsandbytes as bnb
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if mode not in MODES:
        raise ValueError("Unrecognized precision")
    options = {}
    if mode == "nf4":
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        folder, trust_remote_code=False, local_files_only=True, token=False,
        use_safetensors=True, device_map={"": 0}, dtype=torch.bfloat16,
        attn_implementation="sdpa", **options).eval()
    model.config.use_cache = False
    layers = model.base_model.layers
    proj = layers[-1].self_attn.o_proj
    if len(layers) != 42 or not proj.weight.is_cuda:
        raise ValueError("Unexpected architecture or device")
    if mode == "nf4":
        if (not isinstance(proj, bnb.nn.Linear4bit) or proj.weight.quant_state is None
                or proj.weight.quant_type != "nf4" or not proj.weight.quant_state.nested):
            raise RuntimeError("Expected double-quantized NF4")
    elif proj.weight.dtype != torch.bfloat16 or getattr(model, "is_loaded_in_4bit", False):
        raise RuntimeError("Expected an unquantized BF16 base")
    adapter = attach(model)
    if sum(p.numel() for p in model.parameters() if p.requires_grad) != 13312:
        raise RuntimeError("Unexpected adapter parameter count")
    return model, adapter


def replay(model, cache):
    """Run the original last layer and final normalization on saved inputs."""
    import torch
    layer = model.base_model.layers[-1]
    pooled = {}
    for keys, lengths, args, kwargs in cache["blocks"]:
        h = model.base_model.norm(layer(*args, **kwargs))
        for i, k in enumerate(keys):
            pooled[k] = h[i, 1:lengths[i]].float().mean(dim=0)
    return torch.stack([pooled[k] for k in cache["ids"]])


def verify_replay(full, cached):
    import torch
    if not torch.isfinite(full).all() or not torch.isfinite(cached).all():
        raise ValueError("Nonfinite pooled representations")
    torch.testing.assert_close(full, cached, rtol=1e-6, atol=1e-7)
    return float((full-cached).abs().max().item())


def capture(model, seq, pad, ids):
    """Save per-batch inputs before the last block. No checkpoint files are written."""
    require_hosted()
    import torch
    layer = model.base_model.layers[-1]
    calls = []
    def record(_layer, args, kwargs):
        if kwargs.get("cache") is not None:
            raise RuntimeError("Generation caching must be off")
        # Clone tensor views to avoid holding all 42 layer input slices.
        compact = tuple(x.detach().clone() if isinstance(x, torch.Tensor) else x for x in args)
        kw = dict(kwargs)
        if "shared_kv_states" in kw:
            kind = layer.self_attn.layer_type
            kw["shared_kv_states"] = {kind: tuple(v.detach() for v in kw["shared_kv_states"][kind])}
        calls.append((compact, kw))
    model.eval()
    hook = layer.register_forward_pre_hook(record, with_kwargs=True)
    try:
        with torch.no_grad():
            base = embed(model, seq, pad, ids)
    finally:
        hook.remove()
    order = sorted(ids, key=lambda i: len(seq[i]))
    groups = [order[i:i+MICRO] for i in range(0, len(order), MICRO)]
    blocks = [(keys, [len(seq[k]) for k in keys], args, kw)
              for keys, (args, kw) in zip(groups, calls, strict=True)]
    cache = dict(blocks=blocks, ids=ids, base=base)
    with torch.no_grad():
        cache["initial_error"] = verify_replay(base, replay(model, cache))
    return cache


def fold_data(y, split):
    """Only the two fitting donors and the validation donor enter this calculation."""
    train = split_train(y, split, False)
    reference = y[split.validation_donor, list(split.train)].mean(dim=0)
    measured = y[split.validation_donor, list(split.validation)]-reference
    return train, measured


def movement(down, up, initial_down):
    """Frobenius norm of (alpha / rank) BA via rank-sized products."""
    effective_sq = ((up.T @ up)*(down @ down.T)).sum().clamp_min(0.)
    return dict(delta_weight=float(effective_sq.sqrt().item())*ALPHA/RANK,
                down_drift=float((down-initial_down).norm().item()),
                up_norm=float(up.norm().item()))


def measure(model, adapter, train_cache, val_cache, fit, original, target, scale, initial,
            record_conditions=False):
    import torch
    model.eval()
    with torch.no_grad():
        z = replay(model, train_cache)
        val = replay(model, val_cache)
        # Keep the original mapping for validation, even when only the fitting
        # labels have been shifted. This isolates the effect of training.
        pred = scale*(ridge(z, val) @ original.mean(dim=0))
        diff = (pred-target).double()
        errors = diff.square().mean(dim=1)
        baseline = target.double().square().mean(dim=1)
        se = errors.sum().item()
        zero = baseline.sum().item()
        base = train_cache["base"]
        stats = movement(adapter.down.weight, adapter.up.weight, initial)
        stats.update(train_ratio=math.sqrt(objective(z, fit, scale).item()),
                     validation_ratio=ratio(se, zero), val_sse=se, zero_sse=zero,
                     embedding_drift=float(((z-base).norm()/base.norm().clamp_min(1e-12)).item()),
                     changed_fraction=float((z != base).float().mean().item()))
        if not all(math.isfinite(v) for v in stats.values()):
            raise ValueError("Invalid curve measurement")
        if record_conditions:
            stats.update(condition_mse=errors.tolist(), zero_mse=baseline.tolist())
        return stats


def fit_curve(model, adapter, seq, pad, train_cache, val_cache, original, target,
              split, seed, shifted, record_conditions=False):
    """Use a fixed horizon to observe training. Validation never stops an arm."""
    require_hosted()
    import torch
    if record_conditions and (tuple(train_cache["ids"]) != split.train
                              or tuple(val_cache["ids"]) != split.validation):
        raise ValueError("Cache order differs from the split")
    torch.manual_seed(seed+100*split.fold)
    model.eval()
    adapter.reset()
    params = [adapter.down.weight, adapter.up.weight]
    initial = params[0].detach().clone()
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=DECAY)
    fit = original.roll(shifts=1, dims=1) if shifted else original
    scale = calibration(original)
    if scale.item() <= 0:
        raise ValueError("No positive training calibration")
    curve, grad, clipped = [], None, 0
    for step in range(STEPS_24[-1]+1):
        if step:
            opt.zero_grad(set_to_none=True)
            adapter.drop.train()
            loss = objective(replay(model, train_cache), fit, scale)
            if not loss.requires_grad or not torch.isfinite(loss):
                raise RuntimeError("Training loss disconnected or nonfinite")
            loss.backward()
            if any(p.grad is None for p in params):
                raise RuntimeError("Missing adapter gradients")
            grad = torch.nn.utils.clip_grad_norm_(params, CLIP, error_if_nonfinite=True).item()
            if step == 1 and grad == 0:
                raise RuntimeError("Zero initial gradient")
            clipped += int(grad > CLIP)
            opt.step()
            del loss
        if step in STEPS_24:
            stats = measure(model, adapter, train_cache, val_cache, fit, original, target, scale,
                            initial, record_conditions=record_conditions)
            if step == 0 and (stats["delta_weight"] != 0 or stats["embedding_drift"] > 1e-6):
                raise RuntimeError("Adapter reset failed")
            if step == 1 and stats["delta_weight"] == 0:
                raise RuntimeError("The optimizer did not update the adapter")
            curve.append(dict(step=step, grad_norm=grad, clipped=clipped, **stats))
    with torch.no_grad():
        # Check actual updated representations against the complete backbone.
        errors = [verify_replay(embed(model, seq, pad, c["ids"]), replay(model, c))
                  for c in (train_cache, val_cache)]
    return dict(seed=seed, shifted=shifted, fold=split.fold, n_val=len(split.validation),
                calibration=scale.item(), curve=curve, max_replay_error=max(
                    *errors, train_cache["initial_error"], val_cache["initial_error"]))


def arm_id(mode, fold, seed, shifted):
    return f"{mode}_fold{fold}_{seed}_" + ("shifted" if shifted else "matched")


def summarize(records):
    """Use fixed endpoints and pool squared errors by validation condition."""
    expected = {arm_id(m, s.fold, k, h) for m in MODES for s in splits()
                for k in SEEDS for h in SHIFTS}
    if set(records) != expected:
        raise ValueError("Incomplete precision comparison")
    rows = []
    for mode in MODES:
        for seed in SEEDS:
            for shifted in SHIFTS:
                group = [records[arm_id(mode, s.fold, seed, shifted)] for s in splits()]
                for s, rec in zip(splits(), group, strict=True):
                    if ((rec["fold"], rec["seed"], rec["shifted"], rec["n_val"]) !=
                            (s.fold, seed, shifted, len(s.validation))
                            or tuple(r["step"] for r in rec["curve"]) != STEPS_24):
                        raise ValueError("Incorrect curve or split identity")
                    # All matched and shifted arms in a fold start at the identical
                    # frozen prediction. Only the fitting objective is shifted.
                    ref = records[arm_id(mode, s.fold, SEEDS[0], False)]["curve"][0]
                    if not math.isclose(rec["curve"][0]["validation_ratio"], ref["validation_ratio"],
                                        abs_tol=1e-7, rel_tol=0):
                        raise ValueError("Frozen predictions differ across restarts")
                start = [r["curve"][0] for r in group]
                n = sum(r["n_val"] for r in group)
                frozen_sse = sum(r["val_sse"] for r in start)
                for i, step in enumerate(STEPS_24):
                    points = [r["curve"][i] for r in group]
                    val_sse = sum(r["val_sse"] for r in points)
                    zero_sse = sum(r["zero_sse"] for r in points)
                    gains = [a["validation_ratio"]-b["validation_ratio"]
                             for a, b in zip(start, points, strict=True)]
                    train_pct = [100*(1-ratio(b["train_ratio"]**2, a["train_ratio"]**2))
                                 for a, b in zip(start, points, strict=True)]
                    rows.append(dict(mode=mode, seed=seed, shifted=shifted, step=step,
                                     mean_train_gain_pct=sum(train_pct)/len(group),
                                     validation_rmse=math.sqrt(val_sse/n),
                                     validation_vs_zero_pct=100*(1-ratio(val_sse, zero_sse)),
                                     validation_vs_frozen_pct=100*(1-ratio(val_sse, frozen_sse)),
                                     folds_improved=sum(x > 0 for x in gains),
                                     folds_over_margin=sum(x > MIN_GAIN for x in gains),
                                     mean_delta_weight=sum(r["delta_weight"] for r in points)/len(group),
                                     mean_embedding_drift=sum(r["embedding_drift"] for r in points)/len(group)))
    return rows


def fit_precision(mode, folder, seq, pad, y, dest, records):
    require_hosted()
    import torch
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    print("Loading", mode, flush=True)
    model, adapter = load_precision(folder, mode)
    y = torch.as_tensor(y, device=next(model.parameters()).device)
    for split in splits():
        adapter.reset()
        original, target = fold_data(y, split)
        tc = capture(model, seq, pad, split.train)
        vc = capture(model, seq, pad, split.validation)
        for seed in SEEDS:
            for shifted in SHIFTS:
                key = arm_id(mode, split.fold, seed, shifted)
                print("Running", key, flush=True)
                rec = fit_curve(model, adapter, seq, pad, tc, vc, original, target, split, seed, shifted)
                records[key] = rec
                put_json(dest/"curves.json", records)
                a, b = rec["curve"][0], rec["curve"][-1]
                print(f"  step {b['step']}  train {a['train_ratio']:.8f} → {b['train_ratio']:.8f}"
                      f"  validation {a['validation_ratio']:.8f} → {b['validation_ratio']:.8f}"
                      f"  update norm {b['delta_weight']:.6g}", flush=True)
        del tc, vc
    return dict(elapsed_seconds=time.monotonic()-started,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)


def verify_snapshot_hashes(hashes):
    expected = {
        "model-00001-of-00003.safetensors": "d32c67754e1bf17fe98d5905fe069f31e4d713dd22851bb8e45ee54ff8bbe5b9",
        "model-00002-of-00003.safetensors": "1169c1e380b2058920ef491f7d2ce07349d29ff0d7e8b7d628b65a287eeed088",
        "model-00003-of-00003.safetensors": "8ca25d2f8050af10a6837ff7b281f2e7a890b800f39284ec2c50687eeb5bae37",
    }
    if any(hashes.get(k) != v for k, v in expected.items()):
        raise ValueError("Shard digest differs from the completed Notebook 23 run")


def run_diagnostics(snapshot, session):
    require_hosted()
    import torch
    from transformers import AutoTokenizer
    session = Path(session).resolve()
    if session.parent != Path("/content") or not session.name.startswith("cellgemma24-"):
        raise RuntimeError("Use a new temporary workspace in the hosted VM")
    dest = session/"results"
    dest.mkdir(exist_ok=False)
    start = time.monotonic()
    docs, y = load_panel(snapshot)
    folder = session/"verified_weights"
    hashes = download(folder)
    verify_snapshot_hashes(hashes)
    tok = AutoTokenizer.from_pretrained(folder, trust_remote_code=False, local_files_only=True, token=False)
    seq = tokenize(tok, docs)
    settings = dict(experiment=EXPERIMENT, model=MODEL, revision=REVISION, hashes=hashes,
                    snapshot=SNAPSHOT, modes=MODES, seeds=SEEDS, checkpoints=STEPS_24,
                    trainable=13312, target="model.layers.41.self_attn.o_proj", rank=RANK,
                    alpha=ALPHA, dropout=DROPOUT, lr=LR, decay=DECAY, clip=CLIP, margin=MIN_GAIN,
                    micro=MICRO, device=torch.cuda.get_device_name(), outer_scored=False,
                    splits=[asdict(s) for s in splits()], packages={
                        p: version(p) for p in ("torch", "transformers", "accelerate", "bitsandbytes",
                                                "huggingface-hub", "safetensors")})
    put_json(dest/"settings.json", settings)
    records, timings = {}, {}
    for mode in MODES:
        timings[mode] = fit_precision(mode, folder, seq, tok.pad_token_id, y, dest, records)
        # No model, optimizer, activation cache or adapter escapes fit_precision.
        gc.collect()
        torch.cuda.empty_cache()
    summary = dict(curves=summarize(records), by_mode=timings, elapsed_seconds=time.monotonic()-start)
    put_json(dest/"summary.json", summary)
    return summary


def package_report(session):
    """Export an explicit list of aggregate JSON files only."""
    require_hosted()
    dest = session/"results"
    report = session/"CellGemma_24_report.zip"
    with zipfile.ZipFile(report, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ("settings.json", "curves.json", "summary.json"):
            archive.write(dest/name, name)
    return report
