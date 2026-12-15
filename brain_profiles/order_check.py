"""Sensitivity of the frozen final description embedding to line order."""
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

SEED = 20261216
DRAWS = 64
REV = "6212145e0131d3744171739ea5232afc6aaa7c76"


def permuted(doc, rng):
    lines = doc.strip().splitlines()
    if len(lines[0].split()) != 1 or any(len(x.split()) != 3 for x in lines[1:]):
        raise ValueError("Expected a label followed by graph facts")
    return "\n".join([lines[0], *rng.permutation(lines[1:]).tolist()])


def jobs(data):
    originals = [data.docs[k].strip() for k in data.labels]
    yield originals
    rng = np.random.default_rng(SEED)
    for _ in range(DRAWS):
        yield [permuted(doc, rng) for doc in originals]


def signature(data):
    # Bind to actual strings so cross-runtime differences are detected.
    return sha256(json.dumps(list(jobs(data))).encode()).hexdigest()


def run(data, root, previous, minutes=40):
    import torch
    import transformers
    from brain_profiles.cellgemma import FrozenCellGemma
    from brain_profiles.frozen_probe import forward
    from brain_profiles.representation_benchmark import cosine
    if len(data.labels) != 22 or not torch.cuda.is_available():
        raise ValueError("Expected Notebook 18 with a GPU")
    start = time.monotonic()
    identity = dict(revision=REV, signature=signature(data), draws=DRAWS, seed=SEED,
                    device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                    transformers=transformers.__version__)
    tag = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    folder = Path(root)/"phase20"/("order_"+tag)
    folder.mkdir(parents=True, exist_ok=True)
    engine = FrozenCellGemma(REV)
    sims, lengths = [], []
    ref = cosine(next(iter(previous.values()))["description"])
    print("Order check", folder, flush=True)
    try:
        for i, texts in enumerate(jobs(data)):
            dest = folder/f"{i:02d}.npz"
            if not dest.exists():
                if time.monotonic()-start > minutes*60:
                    print("Time budget reached. Rerun this cell to resume.")
                    break
                if engine.model is None:
                    engine._load()
                # Use the exact one-at-a-time, BOS-excluding pooling of Notebook 18.
                rows, sizes = [], []
                for text in texts:
                    x, n = forward(torch, engine.model, engine.tokenizer, [text])
                    rows.append(x[0])
                    sizes.append(int(n[0]))
                tmp = folder/f"{i:02d}.tmp.npz"
                np.savez(tmp, gram=cosine(rows), lengths=sizes, tag=tag, index=i)
                tmp.replace(dest)
            with np.load(dest, allow_pickle=False) as a:
                if a["tag"].item() != tag or a["index"].item() != i:
                    raise ValueError("Cache mismatch")
                sims.append(a["gram"])
                lengths.append(a["lengths"])
            if i == 0:
                np.testing.assert_allclose(sims[0], ref, atol=1e-5, rtol=0.)
            if i % 4 == 0:
                print(f"{i}/{DRAWS} randomized groups | {time.monotonic()-start:.1f}s", flush=True)
    finally:
        engine.model = None
        torch.cuda.empty_cache()
    identity["elapsed_seconds"] = time.monotonic()-start
    p = folder.parent/f"order_{tag}_{len(sims)-1}.npz"
    np.savez_compressed(p, grams=np.stack(sims), lengths=np.stack(lengths),
                        metadata=json.dumps(identity))
    print("Saved", p)
    return p
