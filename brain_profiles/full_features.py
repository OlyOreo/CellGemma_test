"""Colab path for a frozen full checkpoint. Cache by actual model input and version."""
from hashlib import sha256
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from . import frozen_features as f, zero_shot as z

BUDGET = 256


def prompts(data, source):
    genes = data.genes[data.panel]
    baseline = np.maximum(0., source + data.shift)
    tail = (f"\n\nSource: {z.rank_sentence(source, genes)}\n\n"
            f"Mean Global prediction: {z.rank_sentence(baseline, genes)}\nTarget: ")
    for name in data.labels:
        prompt = f"{z.PREAMBLE}\n\nGene knockdown: {data.docs[name].strip()}{tail}"
        yield f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def cached(folder, identity, operation, text, compute):
    key = sha256(json.dumps([identity, operation, text], ensure_ascii=False).encode()).hexdigest()
    path = folder / (key+".npz")
    if not path.exists():
        value = np.asarray(compute())
        tmp = folder / (uuid4().hex+".npz")
        np.savez(tmp, key=key, value=value)
        tmp.replace(path)
    with np.load(path, allow_pickle=False) as saved:
        value = saved["value"]
        if saved["key"].item() != key or value.ndim != 1 or not np.isfinite(value).all():
            raise ValueError("Corrupt feature cache")
        if operation.startswith("prefix"):
            if not 0 < len(value) <= BUDGET or value.dtype.kind not in "iu":
                raise ValueError("Invalid prefix")
        elif len(value) != 2560 or not value.any():
            raise ValueError("Invalid frozen state")
        return value


def extract(data, *, generate=False, cache_only=False):
    import torch
    from .cellgemma import FrozenCellGemma
    from .frozen_probe import forward
    engine = FrozenCellGemma(f.u.REVISION)
    identity = engine.identity + "/day7-v1"
    folder = data.folder / "full"
    folder.mkdir(parents=True, exist_ok=True)

    @torch.inference_mode()
    def compute(op, text):
        if cache_only:
            raise FileNotFoundError(f"Missing cached {op}. Run the GPU extraction first.")
        if engine.model is None:
            engine._load()
        model, tok = engine.model, engine.tokenizer
        if model.training or any(p.requires_grad for p in model.parameters()):
            raise RuntimeError("Expected frozen weights")
        if op == "description":
            return forward(torch, model, tok, [text])[0][0]
        batch = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
        n = batch.input_ids.shape[1]
        if n < 1 or n+BUDGET > 16384:
            raise ValueError("Unexpected prompt length")
        if op == "token":
            if n != 1:
                raise ValueError("Expected one gene token")
            return model.get_input_embeddings()(batch.input_ids)[0, 0].float().cpu().numpy()
        if op == "context":
            out = model.base_model(input_ids=batch.input_ids, attention_mask=batch.attention_mask,
                                   use_cache=False, return_dict=True)
            return out.last_hidden_state[0, -1].float().cpu().numpy()
        stops = [tok.eos_token_id, tok.convert_tokens_to_ids("<turn|>")]
        out = model.generate(**batch, max_new_tokens=BUDGET, do_sample=False, num_beams=1,
                             pad_token_id=tok.pad_token_id, eos_token_id=stops)
        return out[0, n:].cpu().numpy()

    def read(op, text):
        return cached(folder, identity, op, text, lambda: compute(op, text))

    vectors, prefixes = {}, {} if generate else None
    try:
        token = np.stack([read("token", name) for name in data.labels])
        desc = np.stack([read("description", data.docs[name].strip()) for name in data.labels])
        for key, source in f.sources(data):
            texts = list(prompts(data, source))
            ctx = np.stack([read("context", text) for text in texts])
            vectors[key] = dict(token=token, description=desc, context=ctx)
            print("Full frozen representations", key, flush=True)
        if generate:
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(str(f.asset(data.folder, "tokenizer.json", data.fetch)))
            for key, source in f.sources(data):
                if key[1] != "both":
                    continue
                pairs = []
                for text in prompts(data, source):
                    ids = read(f"prefix-greedy-{BUDGET}", text)
                    decoded = tok.decode(ids.tolist(), skip_special_tokens=True)
                    # A capped final word can be partial. Drop it conservatively.
                    words = decoded.split()
                    if len(ids) == BUDGET:
                        words = words[:-1]
                    up, down, _ = z.parse(" ".join(words), data.genes[data.panel])
                    pairs.append((up[:50], down[:50]))
                    print("Greedy prefix", key[0], len(pairs), "/", len(data.labels), flush=True)
                prefixes[key] = pairs
    finally:
        engine.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return vectors, prefixes
