"""Frozen layer audit. Run after Notebook 18 with data, root and full in memory."""
from hashlib import sha256
import json
from pathlib import Path
import time
import zipfile

import numpy as np

REV = "6212145e0131d3744171739ea5232afc6aaa7c76"
VERSION = "layer-audit-1"


def geometry(x):
    """Layer x item x feature -> layer x item x item cosine matrices."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or not np.isfinite(x).all():
        raise ValueError("Invalid states")
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError("Zero state")
    unit = x/norm
    return unit @ unit.transpose(0, 2, 1)


def inputs(data, full):
    docs = [data.docs[k].strip() for k in data.labels]
    yield "description", docs, False
    yield "label", list(data.labels), False
    reversed_docs = []
    for doc in docs:
        lines = doc.splitlines()
        first = 1 if len(lines[0].split()) == 1 else 0
        reversed_docs.append("\n".join(lines[:first]+lines[first:][::-1]))
    yield "reverse", reversed_docs, False
    for (person, batch), source in full.f.sources(data):
        yield f"context_{person}_{batch}", list(full.prompts(data, source)), True


def pool(model, tok, text, context):
    import torch
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if not context:
        ids = [tok.bos_token_id]+ids
    if not 2 <= len(ids) <= 16384:
        raise ValueError("Input outside context")
    ids = torch.tensor([ids], device=model.device)
    out = model.base_model(input_ids=ids, attention_mask=torch.ones_like(ids),
                           use_cache=False, output_hidden_states=True, return_dict=True)
    states = out.hidden_states
    if len(states) != 43:
        raise ValueError(f"Expected input plus 42 block states, got {len(states)}")
    # Use the normalized last hidden state explicitly, as in Notebook 18.
    layers = (*states[1:-1], out.last_hidden_state)
    last = torch.stack([x[0, -1].float() for x in layers])
    mean = torch.stack([x[0, -32 if context else 1:].float().mean(0) for x in layers])
    return torch.stack([mean, last]).cpu().numpy()


def run(data, root, full, *, previous=None, minutes=75):
    import torch
    import transformers
    from brain_profiles.cellgemma import FrozenCellGemma
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A BF16 GPU runtime is required")
    if len(data.labels) != 22 or full.f.u.REVISION != REV:
        raise ValueError("Expected Notebook 18 inputs and pinned checkpoint")
    start = time.monotonic()
    engine = FrozenCellGemma(REV)
    jobs = list(inputs(data, full))
    device = torch.cuda.get_device_name(0)
    info = dict(version=VERSION, revision=REV, torch=str(torch.__version__),
                transformers=transformers.__version__, device=device,
                labels_sha256=sha256(json.dumps(list(data.labels)).encode()).hexdigest(),
                groups=[name for name, _, _ in jobs],
                input_sha256=sha256(json.dumps(jobs).encode()).hexdigest())
    ident = sha256(json.dumps(info,sort_keys=True).encode()).hexdigest()
    path = Path(root)/"phase20"/ident[:20]
    path.mkdir(exist_ok=True, parents=True)
    checks, done = {}, []
    print("Phase 20", device, "checkpoint directory", path, flush=True)
    try:
        for name, texts, context in jobs:
            target = path/(name+".npz")
            if not target.exists():
                if time.monotonic()-start > 60*minutes:
                    print("Time budget reached. Rerun to resume.")
                    break
                if engine.model is None:
                    print("Loading the pinned model once", flush=True)
                    engine._load()
                    if engine.model.training or any(p.requires_grad for p in engine.model.parameters()):
                        raise ValueError("Expected frozen weights")
                with torch.inference_mode():
                    states = np.stack([pool(engine.model, engine.tokenizer, t, context)
                                       for t in texts], axis=2)
                tmp = path/(name+".tmp.npz")
                np.savez_compressed(tmp, identity=ident, mean=geometry(states[0]), last=geometry(states[1]))
                tmp.replace(target)
            with np.load(target, allow_pickle=False) as saved:
                if saved["identity"].item() != ident:
                    raise ValueError("Mismatched cached inputs")
                for k in ["mean","last"]:
                    arr = saved[k]
                    if arr.shape != (42,22,22) or not np.isfinite(arr).all():
                        raise ValueError("Invalid saved matrices")
                if previous is not None and (name == "description" or context):
                    if context:
                        key = next(key for key in previous if f"context_{key[0]}_{key[1]}" == name)
                        ref = previous[key]["context"]
                    else:
                        ref = next(iter(previous.values()))["description"]
                    checks[name] = float(np.max(np.abs(geometry(ref[None])[0] -
                                                       saved["last" if context else "mean"][-1])))
            done.append(name)
            print(f"{len(done)}/{len(jobs)} {name} | {time.monotonic()-start:.0f}s", flush=True)
    finally:
        engine.model = None
        torch.cuda.empty_cache()
    if not done:
        raise RuntimeError("No completed groups")
    archive = path.parent/("layers_"+ident[:20]+f"_{len(done)}.zip")
    meta = dict(info, identity=ident, completed=done, agreement_max_error=checks,
                elapsed_seconds=time.monotonic()-start, files={})
    with zipfile.ZipFile(archive.with_suffix(".tmp"), "w") as z:
        for name in done:
            fn = name+".npz"
            payload = (path/fn).read_bytes()
            meta["files"][fn] = sha256(payload).hexdigest()
            z.writestr(fn, payload)
        z.writestr("manifest.json", json.dumps(meta, indent=2))
    archive.with_suffix(".tmp").replace(archive)
    print("Saved", archive, "max replay error", max(checks.values(), default=None))
    return archive
