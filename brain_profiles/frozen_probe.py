"""Frozen description representation benchmark for the locked 06 development set."""
import gc
import hashlib
import json
from pathlib import Path
import time
import zipfile
from uuid import uuid4

import numpy as np
import pandas as pd
from scipy import sparse

from . import reliability as rel, supervised as s

MODEL = "google/cellgemma-e4b"
METHOD = "bos-description-final-mean-fp32-v1"
BATCH_SIZE = 8


def pack(tokenizer, descriptions):
    """Right-pad the public descriptions, with one BOS and no chat template."""
    bos, pad = tokenizer.bos_token_id, tokenizer.pad_token_id
    if bos is None or pad is None:
        raise ValueError("Expected BOS and padding IDs on the pinned tokenizer")
    ids = tokenizer(descriptions, add_special_tokens=False, truncation=False)["input_ids"]
    lengths = np.array([len(x) for x in ids], dtype=np.int64)
    if (len(ids) != len(descriptions) or not len(ids) or lengths.min() < 1
            or lengths.max() + 1 > 16384):
        raise ValueError("Empty or out-of-context description. Nothing will be truncated.")
    tokens = np.full((len(ids), 1+int(lengths.max())), pad, dtype=np.int64)
    tokens[:, 0] = bos
    for i, seq in enumerate(ids):
        tokens[i, 1:len(seq)+1] = seq
    mask = (np.arange(tokens.shape[1])[None, :] <= lengths[:, None]).astype(np.int64)
    return tokens, mask, lengths


def forward(torch, model, tokenizer, texts):
    tokens, mask, lengths = pack(tokenizer, texts)
    with torch.inference_mode():
        out = model.base_model(input_ids=torch.as_tensor(tokens, device=model.device),
                               attention_mask=torch.as_tensor(mask, device=model.device),
                               use_cache=False, return_dict=True)
        h = out.last_hidden_state
        if tuple(h.shape[:2]) != tokens.shape:
            raise ValueError("Unexpected backbone sequence length")
        # No BOS or right-padding state contributes to the mean.
        vectors = torch.stack([h[i, 1:int(n)+1].float().mean(0) for i, n in enumerate(lengths)])
        return vectors.cpu().numpy(), lengths


class Extractor:
    def __init__(self):
        import torch
        from .cellgemma import FrozenCellGemma, MODEL as source
        if source != MODEL:
            raise ValueError("Check the pinned model ID")
        self.torch = torch
        self.engine = FrozenCellGemma(s.REVISION)
        self.engine._load()
        if self.engine.model.training or any(p.requires_grad for p in self.engine.model.parameters()):
            raise RuntimeError("Expected a frozen evaluation model")
        self.device = torch.cuda.get_device_name(0)
        self.architecture = type(self.engine.model.base_model).__name__

    def encode(self, texts):
        return forward(self.torch, self.engine.model, self.engine.tokenizer, texts)

    def close(self):
        self.engine = None
        gc.collect()
        self.torch.cuda.empty_cache()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check_arrays(x, lengths, count):
    if (x.ndim != 2 or x.shape[0] != count or not x.shape[1] or x.dtype != np.float32
            or not np.isfinite(x).all() or (np.linalg.norm(x, axis=1) == 0).any()
            or lengths.shape != (count,) or not np.issubdtype(lengths.dtype, np.integer)
            or (lengths < 1).any() or (lengths >= 16384).any()):
        raise ValueError("Invalid cached representation or token count")


def cached_chunk(path, key, count):
    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as item:
            x, lengths = item["vectors"], item["lengths"]
            check_arrays(x, lengths, count)
            if (item["key"].item() != key or
                    item["digest"].item() != hashlib.sha256(x.tobytes()+lengths.tobytes()).hexdigest()):
                raise ValueError("Content hash mismatch")
            return x, lengths, item["device"].item(), item["architecture"].item()
    except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile):
        print("Recomputing invalid cache chunk", path.name, flush=True)
        return None


def save_chunk(path, key, x, lengths, device, arch):
    tmp = path.with_suffix("." + uuid4().hex + ".tmp")
    checksum = hashlib.sha256(x.tobytes()+lengths.tobytes()).hexdigest()
    try:
        with tmp.open("wb") as f:
            np.savez(f, key=key, vectors=x, lengths=lengths, digest=checksum,
                     device=device, architecture=arch)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def extract(cache, names, descriptions, versions, batch_size=BATCH_SIZE):
    """Never pass an expression vector or outcome to the encoder."""
    if (not names or len(names) != len(set(names)) or batch_size < 1
            or any(s.zs.partition(t) != "development" for t in names)):
        raise ValueError("Expected only distinct development names and a positive batch size")
    records = [(t,descriptions[t].strip()) for t in names]
    if any(not desc for _,desc in records):
        raise ValueError("Missing reference description")
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    identity = dict(plan=s.PLAN_SHA, revision=s.REVISION, model=MODEL, method=METHOD,
                    precision="bf16", versions=versions)
    engine, blocks, logs = None, [], []
    total = (len(names)+batch_size-1)//batch_size
    try:
        for i in range(0,len(records),batch_size):
            group = records[i:i+batch_size]
            key = fingerprint([identity,group])
            path = cache/(key+".npz")
            result = cached_chunk(path, key, len(group))
            if result is None and engine is None:
                print("Loading the frozen BF16 checkpoint once for missing batches.", flush=True)
                engine = Extractor()
            start = time.perf_counter()
            if result is None:
                x, lengths = engine.encode([desc for _, desc in group])
                check_arrays(x, lengths, len(group))
                device, arch = engine.device, engine.architecture
                save_chunk(path, key, x, lengths, device, arch)
            else:
                x, lengths, device, arch = result
            if blocks and blocks[0].shape[1] != x.shape[1]:
                raise ValueError("Inconsistent hidden-state dimensions")
            blocks.append(x)
            logs.append(dict(chunk=len(blocks), key=key, count=len(group), cached=result is not None,
                             device=device, architecture=arch, width=x.shape[1],
                             min_tokens=int(lengths.min()), max_tokens=int(lengths.max()),
                             seconds=time.perf_counter()-start))
            label = "cached" if result is not None else "encoded"
            print(f"{len(blocks)}/{total} {label} | {i+len(group)}/{len(records)} descriptions", flush=True)
    finally:
        if engine is not None:
            engine.close()
    return np.concatenate(blocks), pd.DataFrame(logs)

def probe_weights(vectors, ntrain):
    """One row per target, train-only centering, unit lengths, fixed alpha."""
    if not 1 < ntrain < len(vectors) or not np.isfinite(vectors).all():
        raise ValueError("Check training split and feature values")
    x = vectors.astype(np.float64)
    x -= x[:ntrain].mean(axis=0)
    norm = np.linalg.norm(x, axis=1)
    if (norm <= 1e-12).any():
        raise ValueError("One or more centered representations collapsed to zero")
    x /= norm[:,None]
    tr, va = sparse.csr_matrix(x[:ntrain]), sparse.csr_matrix(x[ntrain:])
    return s.ridge_weights(tr, va)


def replay(root, data):
    """Check the original masked 06 baselines before spending GPU time."""
    keep = np.array([t not in data.descriptions for t in data.genes])
    weights = s.ridge_weights(*s.text_features(data.train,data.validation,data.descriptions))
    predicted = s.predict(data.treated["train"][...,keep].astype(float), weights)
    del predicted["no_change"]
    rows = [rel.error_row("06_"+name, s.SEED, data.treated["validation"][...,keep].astype(float),
                          predicted, [c[:,keep] for c in ctrls])
            for name, ctrls in data.controls.items()]
    return rel.verify_reference(root, pd.DataFrame(rows))


def specificity(data, weights):
    """Secondary diagnostic. Center both panels across validation targets only after prediction."""
    ctrl, val = data.controls["split"]
    keep = np.array([g not in data.descriptions for g in data.genes])
    train = data.treated["train"] - ctrl
    truth = rel.unit(rel.centered((data.treated["validation"]-val)[...,keep]))
    tfidf = s.ridge_weights(*s.text_features(data.train,data.validation,data.descriptions))
    rows = []
    for model, w in [("text_ridge", tfidf), ("frozen_ridge", weights)]:
        raw = s.predict(train, w)["text_ridge"][...,keep]
        diff = rel.centered(raw)
        if (np.ptp(diff,axis=-1) < 1e-12).any():
            rows.append(dict(model=model, status="constant prediction"))
            continue
        pred = rel.unit(diff)
        # One target assignment applies to all batches. Average before testing.
        grid = np.mean([pred[:,i] @ truth[:,i].T for i in range(len(s.BATCHES))], axis=0)
        summary = rel.summarize_grid(grid)
        test = rel.permutation_test([grid], [(0,1)], s.DRAWS, s.SEED)
        rows.append(dict(model=model, status="ok", **summary, **test))
    return pd.DataFrame(rows)


def evaluate(data, vectors):
    if len(vectors) != len(data.train) + len(data.validation):
        raise ValueError("Embedding count differs from the approved target list")
    w = probe_weights(vectors, len(data.train))
    tables = s.score(data, draws=s.DRAWS, frozen_weights=w)
    tables["specificity"] = specificity(data,w)
    return tables


def run(root, dest, environment, batch_size=BATCH_SIZE):
    state, plan = s.locked_plan(root)
    root, dest = Path(root), Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    meta = dict(audit=s.AUDIT_ID, plan_sha256=s.PLAN_SHA, study=s.STUDY, hgnc_sha256=state["hgnc_sha256"],
                checksum=state["studies"][s.STUDY]["checksum"], revision=s.REVISION,
                model=MODEL, method=METHOD, alpha=s.ALPHA, seed=s.SEED, draws=s.DRAWS,
                batch_size=batch_size, environment=environment, evaluated="validation",
                primary="split controls and masked genes, gain over text ridge")
    def checkpoint(stage):
        meta["status"] = stage
        (dest/"manifest.json").write_text(json.dumps(meta,indent=2),encoding="utf8")

    checkpoint("reconstructing")
    print("Checking the locked development panel and prior scores",flush=True)
    data = s.load_inputs(root,state,plan)
    names = data.train + data.validation
    if (set(names) != set(plan.target) or set(names) != set(data.descriptions)
            or set(data.train) != set(plan.loc[plan.role=="train","target"])
            or set(data.validation) != set(plan.loc[plan.role=="validation","target"])):
        raise ValueError("Development names or roles differ from the verified plan")
    meta["reference_check"] = replay(root, data)
    print(meta["reference_check"],flush=True)
    meta.update(training=len(data.train), validation=len(data.validation),
                target_order_sha256=fingerprint(names))
    checkpoint("extracting")
    versions = {k:environment["packages"][k] for k in ("transformers","torch","tokenizers")}
    vectors, log = extract(root/"supervised"/"frozen_cache", names,
                           data.descriptions,versions,batch_size)
    log.to_csv(dest/"extraction.csv",index=False)
    meta.update(width=vectors.shape[1], cached=int(log.loc[log.cached,"count"].sum()))
    checkpoint("scoring")
    tables = evaluate(data, vectors)
    tables["extraction"] = log
    s.audit.write_tables(dest,tables)
    meta["tables"] = {k:s.digest(dest/(k+".csv")) for k in tables}
    lines = ["07 | GSE152988 | validation only", "Plan SHA-256 " + s.PLAN_SHA,
             meta["reference_check"], f"{len(names)} descriptions | {vectors.shape[1]} dimensions",
             f"Frozen checkpoint {s.REVISION}", "Scoring uses disjoint controls and masked genes.",
             "Primary gain_text = text ridge RMSE minus frozen ridge RMSE.",
             "Validation was reviewed before this comparison. All results are exploratory."]
    for key in ["features","summary","assignment","specificity","agreement"]:
        lines.extend(["",key,tables[key].to_string(index=False,float_format="%.8f")])
    (dest/"review.txt").write_text("\n".join(lines)+"\n",encoding="utf8")
    meta["review_sha256"] = s.digest(dest/"review.txt")
    checkpoint("complete")
    return tables
