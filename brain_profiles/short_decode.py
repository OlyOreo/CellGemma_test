"""Short, frozen decoding checks for notebook 04. GPU dependencies are lazy."""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from . import zero_shot as zs


@dataclass(frozen=True)
class Trial:
    condition: str
    do_sample: bool
    seed: int
    budget: int
    steps: int


# Force the same stopping point while varying the requested generation budget.
PROBE = (Trial("sample42", True, 42, 64, 64),
         Trial("repeat42", True, 42, 64, 64),
         Trial("sample43", True, 43, 64, 64),
         Trial("greedy", False, 42, 64, 64),
         Trial("repeat_greedy", False, 42, 64, 64),
         Trial("budget8192", True, 42, 8192, 64),
         Trial("budget11520", True, 42, 11520, 64))
PANEL = (Trial("sample42", True, 42, 256, 256),
         Trial("sample43", True, 43, 256, 256),
         Trial("greedy", False, 42, 256, 256))


def _save(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(row), encoding="utf8")
    tmp.replace(path)


def run_trials(active, ref, engine, mode, dest, reuse=True):
    """Fresh probe replicates. A separate per-condition cache resumes panel work."""
    if mode not in {"probe", "panel"}:
        raise ValueError("Select probe or panel")
    trials = PROBE if mode == "probe" else PANEL
    dest = Path(dest)
    cache = dest.parent / "panel_cache"
    session = uuid4().hex
    jobs = []
    for pair in sorted(active)[:1 if mode == "probe" else None]:
        ex = active[pair]
        if zs.partition(ex.target) != "development":
            raise ValueError("Development cases only")
        prompt, _ = zs.prepare(ex, ref)
        prompt_hash = zs.fingerprint(prompt)
        for trial in trials:
            spec = dict(schema=1, engine=engine.identity, trial=asdict(trial), prompt=prompt_hash)
            key = zs.fingerprint(json.dumps(spec, sort_keys=True))
            jobs.append((ex, prompt, prompt_hash, trial, key))
    if not jobs:
        raise ValueError("No cases to run")

    rows = []
    for i, (ex, prompt, prompt_hash, trial, key) in enumerate(jobs, 1):
        label = f"{i}/{len(jobs)} {ex.target} batch {ex.sample} {trial.condition}"
        path = cache / (key + ".json")
        hit = mode == "panel" and reuse and path.exists()
        if hit:
            print(label, "· cached", flush=True)
            r = json.loads(path.read_text(encoding="utf8"))
            if (r["key"] != key or r["prompt_hash"] != prompt_hash or r["condition"] != trial.condition
                    or not r["ids"] or len(r["ids"]) > trial.steps or not isinstance(r["text"], str)):
                raise ValueError("Invalid panel cache. Disable REUSE_PANEL to recompute.")
        else:
            result = engine.decode(prompt, trial, label)
            r = dict(result, session=session, key=key, prompt_hash=prompt_hash, **asdict(trial))
            if mode == "panel":
                _save(path, r)
        row = dict(r, sample=ex.sample, target=ex.target, cached=hit)
        _save(dest / "calls" / f"{i:03d}_{key}.json", row)
        rows.append(row)
    return rows


def validate_budget(n, trial):
    if n < 1 or not 0 < trial.steps <= trial.budget or n + trial.budget > 16384:
        raise ValueError(f"Invalid 16K context budget for {n} input tokens and {trial.budget} requested")


class CellGemmaEngine:
    """One BF16 model, one prompt at a time. Save exact IDs before decoding."""
    def __init__(self, revision):
        import torch
        from .cellgemma import FrozenCellGemma

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Choose a BF16 GPU runtime for probe or panel, or use replay.")
        self.generator = FrozenCellGemma(revision)
        self.identity = dict(model=self.generator.identity, gpu=torch.cuda.get_device_name(0),
                             cuda=torch.version.cuda, temperature=0.7)

    def decode(self, prompt, trial, label):
        import torch
        from tqdm.auto import tqdm
        from transformers import StoppingCriteria, StoppingCriteriaList

        g = self.generator
        if g.model is None:
            print("Loading the pinned checkpoint once. Loading time is excluded from throughput.", flush=True)
            g._load()
        tok = g.tokenizer
        text = f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"
        inputs = tok(text, return_tensors="pt", add_special_tokens=False).to(g.model.device)
        n = inputs["input_ids"].shape[1]
        validate_budget(n, trial)
        stops = [tok.eos_token_id, tok.convert_tokens_to_ids("<turn|>")]
        settings = dict(do_sample=trial.do_sample, max_new_tokens=trial.budget,
                        eos_token_id=stops, pad_token_id=tok.pad_token_id)
        if trial.do_sample:
            settings["temperature"] = 0.7
        utilization = []

        class Progress(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                count = input_ids.shape[-1] - n
                if count == 1 or count % 32 == 0:
                    try:
                        utilization.append(float(torch.cuda.utilization(0)))
                        bar.set_postfix_str(f"GPU {utilization[-1]:.0f}%", refresh=False)
                    except (ImportError, RuntimeError, AttributeError, OSError):
                        pass  # Driver monitoring is optional.
                bar.update(count - bar.n)
                return torch.full((input_ids.shape[0],), count >= trial.steps,
                                  dtype=torch.bool, device=input_ids.device)

        with torch.inference_mode(), tqdm(total=trial.steps, desc=label, unit="tok") as bar:
            torch.manual_seed(trial.seed)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            out = g.model.generate(**inputs, **settings, stopping_criteria=StoppingCriteriaList([Progress()]))
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            peak = torch.cuda.max_memory_allocated() / 2**30
        ids = out[0, n:].tolist()
        if not ids or len(ids) > trial.steps:
            raise RuntimeError("Unexpected output length for short probe")
        complete = ids[-1] in stops
        reason = ("eos" if complete else "other" if len(ids) < trial.steps else
                  "prefix_stop" if trial.steps < trial.budget else "token_cap")
        return dict(text=tok.decode(ids, skip_special_tokens=True).strip(), ids=ids,
                    input_tokens=n, generated=len(ids), complete=complete, stop_reason=reason,
                    elapsed_s=elapsed, tokens_s=len(ids) / elapsed, peak_gib=peak,
                    gpu_pct=sum(utilization)/len(utilization) if utilization else None)
