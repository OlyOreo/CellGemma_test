"""Paired order sensitivity preserving the two parts of each graph description."""
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

N = 16
SEED = 20261217
MODES = ("original", "swap", "first", "second", "within")


def parts(doc):
    header, *lines = doc.strip().splitlines()
    n = sum(x.split()[0] == header for x in lines)
    if not n or any(x.split()[0] != header for x in lines[:n]):
        raise ValueError("Expected the named condition's facts first")
    return header, lines[:n], lines[n:]


def variants(docs):
    rng = np.random.default_rng(SEED)
    split = [parts(t) for t in docs]
    yield "original", 0, docs
    yield "swap", 0, ["\n".join([h, *y, *x]) for h, x, y in split]
    for i in range(N):
        perm = [(h, x, y, rng.permutation(x).tolist(), rng.permutation(y).tolist())
                for h, x, y in split]
        for mode in MODES[2:]:
            texts = ["\n".join([h, *(x if mode == "second" else px),
                                *(y if mode == "first" else py)]) for h, x, y, px, py in perm]
            yield mode, i, texts


def key(docs):
    return sha256(json.dumps(list(variants(docs))).encode()).hexdigest()


def run(data, root, geometry, minutes=35):
    import torch
    import transformers
    from brain_profiles.cellgemma import FrozenCellGemma
    from brain_profiles.frozen_probe import forward
    from brain_profiles.representation_benchmark import cosine
    rev = geometry.s.REVISION
    if rev != "6212145e0131d3744171739ea5232afc6aaa7c76" or not torch.cuda.is_available():
        raise ValueError("Check the pinned checkpoint and CUDA")
    groups = {"day7": [data.docs[k].strip() for k in data.labels],
              "validation": geometry.descriptions(root, fetch=True)[1]}
    start = time.monotonic()
    info = dict(revision=rev, torch=str(torch.__version__), transformers=transformers.__version__,
                inputs={k: key(docs) for k, docs in groups.items()}, seed=SEED, repeats=N)
    tag = sha256(json.dumps(info).encode()).hexdigest()[:20]
    folder = Path(root)/"phase20"/("grouped_"+tag)
    folder.mkdir(parents=True, exist_ok=True)
    engine = FrozenCellGemma(rev)
    out = {}
    try:
        for cohort, docs in groups.items():
            grams, lengths = [], []
            for j, (mode, i, texts) in enumerate(variants(docs)):
                p = folder/f"{cohort}_{mode}_{i}.npz"
                if not p.exists():
                    if time.monotonic()-start > 60*minutes:
                        raise TimeoutError("Budget reached. Rerun to resume.")
                    if engine.model is None:
                        engine._load()
                    features, sizes = [], []
                    for text in texts:
                        vec, n = forward(torch, engine.model, engine.tokenizer, [text])
                        features.append(vec[0])
                        sizes.append(int(n[0]))
                    tmp = p.with_suffix(".tmp.npz")
                    np.savez(tmp, gram=cosine(features), sizes=sizes, tag=tag)
                    tmp.replace(p)
                with np.load(p, allow_pickle=False) as f:
                    if f["tag"].item() != tag:
                        raise ValueError("Mismatched cache")
                    grams.append(f["gram"])
                    lengths.append(f["sizes"])
                if j % 5 == 0 or j == 1 + N*3:
                    print(cohort, j+1, "/", 2+N*3, round(time.monotonic()-start, 1), "s", flush=True)
            out[cohort] = np.stack(grams)
            out[cohort+"_lengths"] = np.stack(lengths)
    finally:
        engine.model = None
        torch.cuda.empty_cache()
    path = folder.parent/f"grouped_{tag}.npz"
    info["seconds"] = time.monotonic()-start
    np.savez_compressed(path, **out, metadata=json.dumps(info))
    print("Saved", path)
    return path
