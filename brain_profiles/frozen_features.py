"""Pinned frozen features for the public day-7 benchmark. No fitting in this module."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import unseen_condition as u

dp = u.dp
BASE = u.KG_URL.rsplit("/", 1)[0] + "/"
START, ROWS = 262144, 20096
DEC = "decoders/k562/"
FILES = {
    "tokenizer.json": "5a30584f1062c75d8817ebf2abc46f94293ecd38d0ad2de2b6a8fc9df8879bfe",
    "config.json": "5a5168fb3b261feb3af004084ee1f9335a113bbb3eaa065ba6abc6fdb73f595d",
    DEC+"mean_delta_global.json": "4ad1790a79ce45ee77a1b6b6d022492433d4837a11a8b2e758e969acbfb3d69c",
    DEC+"config.json": "d424d3f4e6637258a8dc82788c0d508d5cda845ce1c8eb2e77f368205a9714ce",
    DEC+"model.safetensors": "1e1b1eb065444018a47fad38250bac63d53dce702c07e5893fd8bd10d2791b67",
}
# Inclusive byte ranges of this revision only. Both headers are rechecked.
PARTS = {
    "head1": (1, 0, 65535, "133b1babbc1e965ef07c55f55a6063e1c783071635f12a2f9f13139598e8a5e0"),
    "head3": (3, 0, 65535, "8838337e045c9ba5b9c76994fec182c228289fd64464b5ad481450b4f7745b2d"),
    "token_table_1.bf16": (1, 1342213824, 1445105343, "6e3536ee9456943757274e8e14048e37b3d50bcab713a22afb3133e4d50cbeff"),
    "token_table_2.bf16": (2, 5637144728, 6069289111, "f613dfcb4bd8b33a3c083ee866b8ce5a483c9b2bc68cda75cf251ae8b3e91509"),
    "layer0_1.bf16": (1, 1445105344, 1631254209, "e3d802e043cc2ec02bee49939d32d2559886cd15e0a4578835660923522ae305"),
    "layer0_3.bf16": (3, 4383724734, 4438775485, "38db09cc81e0bdbed43d4a77f31151c2402bf73dd3bf80cec82f8f43053a6e6f"),
}


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def asset(folder, name, fetch):
    path = folder / name
    spec = PARTS.get(name)
    expected = spec[-1] if spec else FILES[name]
    if not path.exists():
        if not fetch:
            raise FileNotFoundError(path)
        path.parent.mkdir(exist_ok=True, parents=True)
        temp = path.with_suffix(path.suffix + ".part")
        if spec:
            shard, start, end, _ = spec
            url = BASE + f"model-{shard:05d}-of-00003.safetensors"
            size = end - start + 1
            if temp.exists() and temp.stat().st_size > size:
                raise ValueError(f"Unexpected partial file {temp}")
            with temp.open("ab") as out:
                while out.tell() < size:
                    left = start + out.tell()
                    right = min(end, left + (8 << 20) - 1)
                    with requests.get(url, headers={"Range": f"bytes={left}-{right}"},
                                      timeout=(30, 180), stream=True) as response:
                        marker = f"bytes {left}-{right}/"
                        if response.status_code != 206 or not response.headers.get(
                                "Content-Range", "").startswith(marker):
                            raise ValueError("Server did not return the requested model slice")
                        payload = response.content
                        if len(payload) != right - left + 1:
                            raise ValueError("Short model slice")
                        out.write(payload)
        else:
            r = requests.get(BASE + name, timeout=(30, 180))
            r.raise_for_status()
            temp.write_bytes(r.content)
        if digest(temp) != expected:
            raise ValueError(f"Bad download {temp}")
        temp.replace(path)
    elif digest(path) != expected:
        raise ValueError(f"Asset changed {name}")
    return path


@dataclass
class Data:
    y: np.ndarray
    coverage: pd.DataFrame
    info: dict
    controls: np.ndarray
    labels: list
    docs: dict
    genes: np.ndarray
    panel: np.ndarray
    shift: np.ndarray
    folder: Path
    fetch: bool


def prepare(root, fetch=False, *, prepared=None):
    root = Path(root)
    folder = root / "cache" / "cellgemma18"
    if prepared is None:
        prepared = dp.prepare(root, fetch, with_controls=True)
    y, coverage, info, controls = prepared
    raw, frame, _, plans = dp.a.load_metadata(root)
    blocks, labels = plans["IN"]
    src = root / "cache" / "ucsc_tf_screen"
    _, mask, _ = dp.files.axes(src, raw, set(frame.condition) - {dp.da.CONTROL})
    features = pd.read_csv(src / "features.tsv.gz", sep="\t", header=None, dtype=str,
                           keep_default_na=False)
    genes = features[int(features.shape[1] > 1)].str.strip().str.upper().to_numpy()[mask]
    order = [(sorted({d for d, _ in blocks}).index(d)+1, b) for d, b in blocks]
    if (order != list(zip(coverage.donor, coverage.batch)) or
            y.shape != (8, len(labels), len(genes)) or controls.shape != (8, len(genes))
            or not np.isfinite(y).all() or not np.isfinite(controls).all()
            or controls.min() < 0 or len(set(genes)) != len(genes)):
        raise ValueError("Check response, control and gene alignment")
    docs = u.descriptions(root, fetch)
    u.describe(labels, docs)
    if not all(label in docs for label in labels):
        raise ValueError("Missing descriptions")
    ref = json.loads(asset(folder, DEC+"mean_delta_global.json", fetch).read_bytes())
    panel = np.flatnonzero(np.isin(genes, list(ref)))
    shift = np.array([ref[g] for g in genes[panel]], dtype=float)
    if len(panel) < 200 or not np.isfinite(shift).all():
        raise ValueError("Check decoder reference")
    return Data(y, coverage, info, controls, labels, docs, genes, panel, shift, folder, fetch)


def sources(data):
    # Only the training portion of control folds enters any model.
    for strict in (False, True):
        for person, batch, train, _ in dp.folds(data.controls, data.coverage, strict):
            yield (person, batch), train.mean(axis=0)[data.panel]


def first_block(folder, ids, fetch):
    """Construct layer zero only, including its auxiliary embedding and projection."""
    import torch
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextConfig, Gemma4TextModel
    cfg = Gemma4TextConfig.from_dict(json.loads(asset(folder, "config.json", fetch).read_bytes()))
    cfg.vocab_size = cfg.vocab_size_per_layer_input = len(ids)+1
    cfg.num_hidden_layers = 1
    cfg.num_kv_shared_layers = 0
    cfg.layer_types = ["sliding_attention"]
    cfg._attn_implementation = "eager"
    model = Gemma4TextModel(cfg)
    model.norm = torch.nn.Identity()
    if model.layers[0].self_attn.head_dim != 256 or cfg.layer_types != ["sliding_attention"]:
        raise ValueError("Layer type changed")

    def mapped(name):
        path = asset(folder, name, fetch)
        return torch.from_file(str(path), shared=False, size=path.stat().st_size//2,
                               dtype=torch.bfloat16)

    state = {}
    rows = torch.tensor(ids) - START
    for i, key, width in [(1, "embed_tokens", 2560), (2, "embed_tokens_per_layer", 256)]:
        table = mapped(f"token_table_{i}.bf16").view(ROWS, -1)
        t = table[:, :width][rows]
        state[key+".weight"] = torch.cat([torch.zeros_like(t[:1]), t])
    for i in (1, 3):
        header = asset(folder, f"head{i}", fetch).read_bytes()
        size = int.from_bytes(header[:8], "little")
        path = f"layer0_{i}.bf16"
        offset = PARTS[path][1] - 8 - size
        values = mapped(path)
        for name, spec in json.loads(header[8:8+size]).items():
            if not name.startswith(("model.layers.0.", "model.per_layer_")):
                continue
            start, end = (x-offset for x in spec["data_offsets"])
            if spec["dtype"] != "BF16" or not 0 <= start < end <= 2*len(values):
                raise ValueError("Unexpected model tensor layout")
            t = values[start//2:end//2].view(spec["shape"])
            if name == "model.per_layer_model_projection.weight":
                t = t[:256]
            state[name.removeprefix("model.")] = t
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def compact(data):
    """Token and first-block controls. No templated text or generated features."""
    import torch
    folder = data.folder
    vocab = json.loads(asset(folder, "tokenizer.json", data.fetch).read_bytes())["model"]["vocab"]
    def tokens(names):
        return [vocab[g] for g in names if START <= vocab.get(g, -1) < START+ROWS]
    sequences = []
    for label in data.labels:
        ends = dict.fromkeys(w for line in data.docs[label].upper().splitlines()
                             for w in line.split()[::2] if w != label)
        if len(tokens([label])) != 1:
            raise ValueError("Missing condition token")
        sequences.append(tokens(ends)[:64] + [vocab[label]])
    prefixes = {k: tokens(data.genes[data.panel][np.argsort(-x, kind="stable")]
                           [:128])[:64] for k, x in sources(data)}
    if any(len(p) != 64 for p in prefixes.values()):
        raise ValueError("Insufficient context")
    ids = sorted({i for s in sequences+list(prefixes.values()) for i in s})
    remap = {v: i+1 for i, v in enumerate(ids)}
    model = first_block(folder, ids, data.fetch)

    @torch.inference_mode()
    def encode(prefix):
        result = []
        for j in range(0, len(sequences), 4):
            seq = [prefix + s for s in sequences[j:j+4]]
            x = torch.zeros((len(seq), max(map(len, seq))), dtype=torch.long)
            for i, s in enumerate(seq):
                x[i, :len(s)] = torch.tensor([remap[v] for v in s])
            # Right padding cannot affect any earlier query in causal attention.
            z = model(input_ids=x, use_cache=False).last_hidden_state
            result.extend(z[i, len(prefix):len(s)].mean(0).numpy() for i, s in enumerate(seq))
        return np.stack(result).astype(float)
    token = model.embed_tokens.weight[[remap[s[-1]] for s in sequences]].detach().numpy()
    desc = encode([])
    result = {}
    for k, prefix in prefixes.items():
        result[k] = dict(token=token, description=desc, context=encode(prefix))
        print("Frozen first block", k, flush=True)
    return result


def export_snapshot(data, path):
    """Portable aggregate inputs only. Never deserialize Python objects from a file."""
    np.savez_compressed(path, y=data.y, controls=data.controls, genes=data.genes.astype(str),
                        coverage=data.coverage.to_json(orient="records"), info=json.dumps(data.info),
                        labels=np.array(data.labels), revision=u.REVISION,
                        docs=np.array([data.docs[k] for k in data.labels]))


def load_snapshot(root, path, expected, fetch=False):
    from io import StringIO
    if digest(Path(path)) != expected:
        raise ValueError("Unexpected aggregate input SHA-256")
    folder = Path(root) / "cache" / "cellgemma18"
    with np.load(path, allow_pickle=False) as cache:
        y, controls, genes = cache["y"], cache["controls"], cache["genes"]
        info = json.loads(cache["info"].item())
        labels = cache["labels"].tolist()
        docs = dict(zip(labels, cache["docs"].tolist(), strict=True))
        coverage = pd.read_json(StringIO(cache["coverage"].item()), orient="records")
        if (cache["revision"].item() != u.REVISION or y.shape != (8, 22, 38549)
                or controls.shape != (8, 38549) or genes.shape != (38549,)
                or len(set(genes)) != 38549 or len(labels) != 22 or not np.isfinite(y).all()
                or not np.isfinite(controls).all() or controls.min() < 0):
            raise ValueError("Invalid aggregate input")
    u.describe(labels, docs)
    ref = json.loads(asset(folder, DEC+"mean_delta_global.json", fetch).read_bytes())
    panel = np.flatnonzero(np.isin(genes, list(ref)))
    shift = np.array([ref[g] for g in genes[panel]], dtype=float)
    return Data(y, coverage, info, controls, labels, docs, genes, panel, shift, folder, fetch)
