"""Notebook 23. Small, supervised QLoRA experiment on reviewed day-7 cultures.

The only trainable weights are a pair of low-rank matrices on the last
attention output. Score pooled descriptions through a fixed ridge rule.
No sequence generation, patient data, model-hub writes or reserved study rows.
"""
from dataclasses import dataclass, asdict
from hashlib import sha256
from pathlib import Path
import json
import math
import time

import numpy as np

MODEL = "google/cellgemma-e4b"
REVISION = "6212145e0131d3744171739ea5232afc6aaa7c76"
SNAPSHOT = "9ccbe97ef3d9658608f4b0284ed109821499adb82410636d08950bf7c9cabafa"
VERSION = "day7-qlora-1"
SEEDS = (2301, 2302)
RANK, ALPHA, DROPOUT = 2, 4, .10
LR, DECAY, CLIP = 1e-4, .01, .5
STEPS, PATIENCE, MIN_GAIN = 6, 2, .0001
MICRO = 2


@dataclass(frozen=True)
class Split:
    fold: int
    train_donors: tuple
    validation_donor: int
    test_donor: int
    train: tuple
    validation: tuple
    test: tuple


def splits():
    """Fixed partition independent of every outcome. Zero-based indices."""
    rng = np.random.default_rng(2300)
    groups = [tuple(map(int, x)) for x in np.array_split(rng.permutation(22), 4)]
    result = []
    for i in range(4):
        val = (i+1) % 4
        fit = tuple(j for j in range(4) if j not in (i, val))
        train = tuple(k for j in fit for k in groups[j])
        result.append(Split(i, fit, val, i, train, groups[val], groups[i]))
    return result


def load_panel(path):
    """Accept only the fixed Notebook 18 aggregate. Average batches within donor."""
    path = Path(path)
    if sha256(path.read_bytes()).hexdigest() != SNAPSHOT:
        raise ValueError("Expected the original day7_aggregate_inputs.npz")
    with np.load(path, allow_pickle=False) as a:
        y = a["y"]
        docs = [s.strip() for s in a["docs"].tolist()]
        coverage = json.loads(a["coverage"].item())
        if (a["revision"].item() != REVISION or y.shape != (8, 22, 38549)
                or len(set(docs)) != 22 or len(docs) != 22 or len(coverage) != 8
                or not np.isfinite(y).all()):
            raise ValueError("Unexpected aggregate layout")
    donors = []
    for d in range(1, 5):
        ix = [i for i, row in enumerate(coverage) if row["donor"] == d]
        if len(ix) != 2 or len({coverage[i]["batch"] for i in ix}) != 2:
            raise ValueError("Expected two batches per donor")
        donors.append(y[ix].mean(axis=0))
    return docs, np.stack(donors).astype(np.float32)


def tokenize(tok, docs):
    ids = tok(docs, add_special_tokens=False, truncation=False)["input_ids"]
    if (tok.bos_token_id is None or tok.pad_token_id is None or len(ids) != len(docs)
            or any(not seq or len(seq)+1 > 1024 for seq in ids)):
        raise ValueError("Unexpected description lengths or tokenizer. No truncation allowed.")
    return [[tok.bos_token_id, *s] for s in ids]


def attach(model):
    """A minimal equation-level LoRA wrapper. No global cast of the large embedding tables."""
    import torch
    from torch import nn
    model.requires_grad_(False).eval()
    attn = model.base_model.layers[-1].self_attn
    base = attn.o_proj

    class LowRank(nn.Module):
        def __init__(self):
            super().__init__()
            self.frozen = base
            self.drop = nn.Dropout(DROPOUT)
            opts = dict(bias=False, device=base.weight.device, dtype=torch.float32)
            self.down = nn.Linear(base.in_features, RANK, **opts)
            self.up = nn.Linear(RANK, base.out_features, **opts)
            self.reset()

        def reset(self):
            self.down.reset_parameters()
            nn.init.zeros_(self.up.weight)

        def forward(self, x):
            out = self.frozen(x)
            update = self.up(self.down(self.drop(x.float()))) * (ALPHA/RANK)
            return out+update.to(out.dtype)

        def state(self):
            return {k: v.detach().cpu().clone() for k, v in self.named_parameters()
                    if v.requires_grad}

        @torch.no_grad()
        def restore(self, state):
            if set(state) != {"down.weight", "up.weight"}:
                raise ValueError("Invalid adapter state")
            for key, param in self.named_parameters():
                if param.requires_grad:
                    if state[key].shape != param.shape or not torch.isfinite(state[key]).all():
                        raise ValueError("Invalid adapter weight")
                    param.copy_(state[key])

    adapter = LowRank()
    attn.o_proj = adapter
    adapter.eval()
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    if trainable != {id(adapter.down.weight), id(adapter.up.weight)}:
        raise RuntimeError("Unexpected trainable parameters")
    return adapter


def require_hosted():
    """Fail closed on ordinary local kernels. Runtime markers are not an attestation."""
    import os
    import sys
    if (sys.platform != "linux" or "google.colab" not in sys.modules
            or not os.environ.get("COLAB_RELEASE_TAG") or not Path("/content").is_dir()
            or Path.cwd().resolve() != Path("/content")):
        raise RuntimeError("Use a new Google-hosted Colab GPU runtime at /content. Local runs are disabled.")
    if Path("/content/drive/MyDrive").exists() or "drivefs" in Path("/proc/mounts").read_text():
        raise RuntimeError("Disconnect and delete the runtime. Use a new session without Drive.")
    if any(os.environ.get(k) for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACEHUB_API_TOKEN")):
        raise RuntimeError("Use a clean session without Hub credentials.")


PINNED = {
    "config.json": "5a5168fb3b261feb3af004084ee1f9335a113bbb3eaa065ba6abc6fdb73f595d",
    "tokenizer.json": "5a30584f1062c75d8817ebf2abc46f94293ecd38d0ad2de2b6a8fc9df8879bfe",
    "tokenizer_config.json": "089594a3924fcfd4cb1c596a7906fbf476193519e5198f780912eed02b177e42",
    "model.safetensors.index.json": "7b527e79e83963cb0665780e0a3ca4f4965004193285ca470f2a82bd75d98769",
}
SHARDS = tuple(f"model-{i:05d}-of-00003.safetensors" for i in range(1, 4))


def checksum(path):
    h = sha256()
    with path.open("rb") as stream:
        for buf in iter(lambda: stream.read(8*1024*1024), b""):
            h.update(buf)
    return h.hexdigest()


def download(folder):
    """Download just the seven files. Never fetch a Hub Python module or pickle."""
    require_hosted()
    from huggingface_hub import HfApi, snapshot_download
    info = HfApi(token=False).model_info(MODEL, revision=REVISION, files_metadata=True, token=False)
    if info.sha != REVISION:
        raise ValueError("Model revision mismatch")
    files = {s.rfilename: s for s in info.siblings}
    hashes = dict(PINNED)
    for k in SHARDS:
        if k not in files or not files[k].lfs or len(files[k].lfs.sha256) != 64:
            raise ValueError("Missing pinned shard metadata")
        hashes[k] = files[k].lfs.sha256
    snapshot_download(repo_id=MODEL, revision=REVISION, token=False,
                      allow_patterns=list(hashes), local_dir=folder, max_workers=3)
    if set(k.name for k in folder.iterdir())-set(hashes)-{".cache"}:
        raise ValueError("Unexpected checkpoint file")
    for k, expected in hashes.items():
        if (folder/k).is_symlink() or checksum(folder/k) != expected:
            raise ValueError(f"Verification failed for {k}")
    index = json.loads((folder/"model.safetensors.index.json").read_text())
    if set(index["weight_map"].values()) != set(SHARDS):
        raise ValueError("Unexpected checkpoint shard paths")
    return hashes


def load_gpu(docs, session):
    require_hosted()
    import torch
    import bitsandbytes as bnb
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Select a BF16 CUDA GPU. An A100 with 40 GB is recommended.")
    local = session/"verified_weights"
    hashes = download(local)
    tok = AutoTokenizer.from_pretrained(local, trust_remote_code=False, local_files_only=True, token=False)
    seq = tokenize(tok, docs)
    print("Input lengths with BOS", min(map(len, seq)), "to", max(map(len, seq)))
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        local, trust_remote_code=False, local_files_only=True, token=False, use_safetensors=True,
        device_map={"": 0}, dtype=torch.bfloat16, attn_implementation="sdpa",
        quantization_config=quant).eval()
    model.config.use_cache = False
    layers = model.base_model.layers
    proj = layers[-1].self_attn.o_proj
    if (len(layers) != 42 or not isinstance(proj, bnb.nn.Linear4bit)
            or proj.weight.quant_state is None or proj.weight.quant_type != "nf4"
            or not proj.weight.quant_state.nested or not proj.weight.is_cuda):
        raise RuntimeError("Expected the final NF4 projection on CUDA with double quantization")
    adapter = attach(model)
    print("Trainable", sum(p.numel() for p in model.parameters() if p.requires_grad),
          "parameters in the last output projection")
    return model, adapter, seq, tok.pad_token_id, hashes


def embed(model, seq, pad, ids, micro=MICRO):
    """Right pad, then mean-pool actual description tokens. Preserve adapter gradients."""
    import torch
    device = next(model.parameters()).device
    order = sorted(ids, key=lambda i: len(seq[i]))
    out = {}
    for j in range(0, len(order), micro):
        keys = order[j:j+micro]
        lengths = [len(seq[k]) for k in keys]
        x = torch.tensor([seq[k]+[pad]*(max(lengths)-len(seq[k])) for k in keys],
                         device=device, dtype=torch.long)
        mask = torch.arange(x.shape[1], device=device)[None, :] < torch.tensor(lengths, device=device)[:, None]
        h = model.base_model(input_ids=x, attention_mask=mask.long(), use_cache=False,
                             return_dict=True).last_hidden_state
        for i, k in enumerate(keys):
            out[k] = h[i, 1:lengths[i]].float().mean(dim=0)
    return torch.stack([out[k] for k in ids])


def ridge(train, query):
    """Unit-centered cosine analogue of Notebook 21. Works with batches of leave-outs."""
    import torch
    import torch.nn.functional as F
    train, query = F.normalize(train, dim=-1), F.normalize(query, dim=-1)
    center = train.mean(dim=-2, keepdim=True)
    a, b = F.normalize(train-center, dim=-1), F.normalize(query-center, dim=-1)
    gram = a @ a.transpose(-2, -1)
    w = torch.linalg.solve(gram+torch.eye(gram.shape[-1], device=a.device, dtype=a.dtype),
                           a @ b.transpose(-2, -1)).transpose(-2, -1)
    return w-w.mean(dim=-1, keepdim=True)


def calibration(y):
    """Scale fitted on the two training donors, bounded to [0,1]."""
    z = y-y.mean(dim=1, keepdim=True)
    return ((2*(z[0]*z[1]).sum())/z.square().sum().clamp_min(1e-12)).clamp(0., 1.)


def objective(z, y, scale):
    """Cross-donor, leave-one-condition-out loss using only training outcomes."""
    import torch
    n = len(z)
    ix = torch.arange(n, device=z.device)
    keep = ix.expand(n, n)[~torch.eye(n, device=z.device, dtype=torch.bool)].reshape(n, n-1)
    w = ridge(z[keep], z[:, None, :]).squeeze(1)
    w = z.new_zeros(n, n).scatter(1, keep, w)
    pred = scale*(w @ y.flip(0))
    target = (y-y.mean(dim=1, keepdim=True))*(n/(n-1))
    return (pred-target).square().mean()/target.square().mean().clamp_min(1e-12)


def errors(train_z, query_z, train_y, scale, truth, train_ids, query_ids):
    """The held donor supplies measurements for scoring only."""
    pred = scale*(ridge(train_z, query_z) @ train_y.mean(dim=0))
    target = truth[list(query_ids)]-truth[list(train_ids)].mean(dim=0)
    return (pred-target).square().mean(dim=1), target.square().mean(dim=1)


def ratio(error, zero):
    if not math.isfinite(error) or not math.isfinite(zero) or error < 0 or zero <= 0:
        raise ValueError("Nonfinite or degenerate score")
    return math.sqrt(error/zero)


def split_train(y, split, shuffled):
    train = y[list(split.train_donors)][:, list(split.train)]
    if shuffled:
        # A circular shift by a fixed nonzero offset breaks every training match.
        train = train.roll(shifts=1, dims=1)
    return train


def improve(best, score):
    return math.isfinite(score) and score < best-MIN_GAIN


def select(model, adapter, seq, pad, y, split, seed, shuffled):
    """Select on validation only. Return exactly the initial state if nothing wins."""
    require_hosted()
    import torch
    torch.manual_seed(seed+100*split.fold)
    model.eval()
    adapter.reset()
    opt = torch.optim.AdamW([adapter.down.weight, adapter.up.weight], lr=LR, weight_decay=DECAY)
    train = split_train(y, split, shuffled)
    scale = calibration(train)
    if scale.item() <= 0:
        raise RuntimeError("No positive cross-donor calibration in this fold. Stop the pilot.")
    history, best, stale = [], math.inf, 0
    best_state, chosen = None, 0
    for step in range(STEPS+1):
        grad = None
        if step:
            opt.zero_grad(set_to_none=True)
            adapter.drop.train()
            z = embed(model, seq, pad, split.train)
            loss = objective(z, train, scale)
            if not torch.isfinite(loss) or not loss.requires_grad:
                raise RuntimeError("Nonfinite or disconnected training loss")
            loss.backward()
            params = [adapter.down.weight, adapter.up.weight]
            grad = torch.nn.utils.clip_grad_norm_(params, CLIP, error_if_nonfinite=True).item()
            if grad == 0 or any(p.grad is not None for p in model.parameters() if not p.requires_grad):
                raise RuntimeError("Invalid adapter gradients")
            opt.step()
            if step == 1 and not torch.count_nonzero(adapter.up.weight).item():
                raise RuntimeError("The first update left the adapter unchanged")
            del loss, z
        model.eval()
        with torch.no_grad():
            z = embed(model, seq, pad, split.train)
            train_score = math.sqrt(objective(z, train, scale).item())
            v = embed(model, seq, pad, split.validation)
            e, zero = errors(z, v, train, scale, y[split.validation_donor], split.train, split.validation)
            val = ratio(e.mean().item(), zero.mean().item())
        if not math.isfinite(train_score):
            raise ValueError("Invalid training score")
        history.append(dict(step=step, train_ratio=train_score, validation_ratio=val, grad_norm=grad))
        print(f"  step {step}   training {train_score:.7f}   validation {val:.7f}", flush=True)
        if improve(best, val):
            best, best_state, chosen, stale = val, adapter.state(), step, 0
        else:
            stale += 1
        if stale >= PATIENCE:
            break
    adapter.restore(best_state)
    return dict(step=chosen, history=history, calibration=scale.item()), best_state


def evaluate(model, adapter, seq, pad, y, split, state, shuffled):
    """Only called after all validation choices have been committed."""
    require_hosted()
    import torch
    model.eval()
    adapter.restore(state)
    train = split_train(y, split, shuffled)
    with torch.no_grad():
        z = embed(model, seq, pad, split.train)
        v = embed(model, seq, pad, split.test)
        e, zero = errors(z, v, train, calibration(train), y[split.test_donor], split.train, split.test)
    ratio(e.mean().item(), zero.mean().item())
    return dict(fold=split.fold, n=len(e), sse=e.double().sum().item(),
                reference_sse=zero.double().sum().item())


def aggregate(rows):
    """Pool equally weighted conditions. Each fold has its own donor and test labels."""
    out = {}
    for name, values in rows.items():
        if sorted(r["fold"] for r in values) != list(range(4)) or sum(r["n"] for r in values) != 22:
            raise ValueError("Incomplete outer evaluation")
        mse = sum(r["sse"] for r in values)/22
        zero = sum(r["reference_sse"] for r in values)/22
        out[name] = dict(rmse=math.sqrt(mse), zero_rmse=math.sqrt(zero),
                         pct_vs_zero=100*(1-ratio(mse, zero)))
    ref = out["frozen"]["rmse"]
    for name, stats in out.items():
        stats["pct_vs_frozen"] = 100*(1-stats["rmse"]/ref)
        stats["folds_beating_frozen"] = sum(
            a["sse"] < b["sse"]-1e-12 for a, b in zip(
                sorted(rows[name], key=lambda r: r["fold"]),
                sorted(rows["frozen"], key=lambda r: r["fold"]), strict=True))
    return out


def put_json(path, obj):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def run(path, session):
    """One hosted pilot. Export only inert aggregate JSON, never the checkpoint."""
    require_hosted()
    import torch
    from safetensors.torch import save_file, load_file
    from importlib.metadata import version
    session = Path(session).resolve()
    if session.parent != Path("/content") or not session.name.startswith("cellgemma23-"):
        raise RuntimeError("Use an ephemeral session directory under /content")
    dest = session/"results"
    dest.mkdir(exist_ok=False)
    docs, y = load_panel(path)
    start = time.monotonic()
    model, adapter, seq, pad, hashes = load_gpu(docs, session)
    device = next(model.parameters()).device
    y = torch.as_tensor(y, device=device)
    frozen = adapter.state()
    configs = [("seed_"+str(seed), seed, False) for seed in SEEDS]+[("shifted", SEEDS[0], True)]
    manifest = dict(version=VERSION, model=MODEL, revision=REVISION, snapshot=SNAPSHOT, hashes=hashes,
                    device=torch.cuda.get_device_name(), lengths=list(map(len, seq)),
                    packages={k: version(k) for k in ("torch", "transformers", "bitsandbytes",
                                                       "safetensors", "accelerate", "huggingface-hub")},
                    splits=[asdict(s) for s in splits()], configs=configs,
                    rank=RANK, alpha=ALPHA, dropout=DROPOUT, lr=LR, decay=DECAY, clip=CLIP,
                    patience=PATIENCE, margin=MIN_GAIN, steps=STEPS, micro=MICRO,
                    target="model.layers.41.self_attn.o_proj",
                    trainable=sum(p.numel() for p in model.parameters() if p.requires_grad))
    put_json(dest/"settings.json", manifest)
    records = {}
    for split in splits():
        for key, seed, shuffled in configs:
            label = f"fold{split.fold}_{key}"
            print("Fitting", label, flush=True)
            result, state = select(model, adapter, seq, pad, y, split, seed, shuffled)
            # Only the adapter tensors stay in the remote session. Step zero means frozen.
            if result["step"]:
                save_file(state, str(dest/(label+".safetensors")))
            records[label] = result
            put_json(dest/"training.json", records)
            print("  selected step", result["step"], flush=True)
    print("All selections locked. Scoring the four outer splits.", flush=True)
    rows = {k: [] for k in ["frozen", *[c[0] for c in configs]]}
    for split in splits():
        rows["frozen"].append(evaluate(model, adapter, seq, pad, y, split, frozen, False))
        for key, _, shuffled in configs:
            label = f"fold{split.fold}_{key}"
            state = load_file(str(dest/(label+".safetensors"))) if records[label]["step"] else frozen
            rows[key].append(evaluate(model, adapter, seq, pad, y, split, state, shuffled))
    scores = aggregate(rows)
    summary = dict(scores=scores, folds=rows, elapsed_seconds=time.monotonic()-start,
                   peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                   selected_steps={k: v["step"] for k, v in records.items()})
    put_json(dest/"scores.json", summary)
    return summary
