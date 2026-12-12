"""Frozen evaluation contracts. No observed outcome is passed into the predictor."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# Google LLC, 2026, Apache-2.0. Verbatim preamble from the repository's
# docs/notebooks/cellgemma-inference.ipynb. See docs/zero-shot.md for attribution.
PREAMBLE = (
    "Examine how the single-cell sample, captured in 'Source:', responds"
    " transcriptionally to the perturbation under the stated experimental"
    " conditions. You are given the dataset-wide average prediction in 'Mean"
    " Global prediction:' and you need to predict the residual from that mean"
    " to the true final expression."
)


def fingerprint(text):
    return sha256(text.encode()).hexdigest()


def partition(target):
    """Stable across batches and studies. Future fits may use development only."""
    return "holdout" if int(fingerprint(target.upper())[:8], 16) % 5 == 0 else "development"


@dataclass(frozen=True)
class Example:
    study: str
    sample: str
    target: str
    genes: tuple[str, ...]
    source: np.ndarray
    measured: np.ndarray | None = None
    controls: int | None = None
    treated: int | None = None

    def __post_init__(self):
        if not self.genes or len(set(self.genes)) != len(self.genes):
            raise ValueError("Require unique aligned symbols")
        for x in [self.source, self.measured]:
            if x is not None and (x.shape != (len(self.genes),)
                                  or not np.isfinite(x).all() or (x < 0).any()):
                raise ValueError("Invalid expression vector")


@dataclass(frozen=True)
class Generation:
    text: str
    complete: bool


class FrozenGenerator(Protocol):
    identity: str

    def generate(self, prompt: str, seed: int, limit: int) -> Generation: ...


class Decoder(Protocol):
    identity: str

    def reconstruct(self, up: list[int], down: list[int], baseline: np.ndarray) -> np.ndarray: ...


@dataclass
class Bundle:
    generator: FrozenGenerator
    decoder: Decoder
    global_shift: dict[str, float]
    descriptions: dict[str, str]


def rank_sentence(x, genes):
    return " ".join(genes[i] for i in np.argsort(-x, kind="stable")[:1000] if x[i] > 0)


def prepare(example, bundle):
    if example.target not in bundle.descriptions:
        raise ValueError("Missing knowledge-graph description")
    shift = np.array([bundle.global_shift[g] for g in example.genes], dtype=np.float32)
    base = np.maximum(0.0, example.source + shift)
    if not np.isfinite(base).all() or not base.any() or not example.source.any():
        raise ValueError("Invalid source or reference shift")
    text = bundle.descriptions[example.target].strip()
    if not text:
        raise ValueError("Empty knowledge-graph description")
    prompt = (f"{PREAMBLE}\n\nGene knockdown: {text}\n\n"
              f"Source: {rank_sentence(example.source, example.genes)}\n\n"
              f"Mean Global prediction: {rank_sentence(base, example.genes)}\nTarget: ")
    return prompt, base


def parse(text, genes):
    lookup = {g: i for i, g in enumerate(genes)}
    seen, up, down, ignored = set(), [], [], 0
    for token in text.split():
        idx = lookup.get(token[1:].upper())
        if token[0] not in "+-" or idx is None or idx in seen:
            ignored += 1
            continue
        (up if token[0] == "+" else down).append(idx)
        seen.add(idx)
    return up, down, ignored


def generate_cached(generator, prompt, seed, limit, cache):
    key = fingerprint(json.dumps([generator.identity, prompt, seed, limit]))
    path = Path(cache) / f"{key}.json"
    if path.exists():
        return Generation(**json.loads(path.read_text(encoding="utf8"))), key
    result = generator.generate(prompt, seed, limit)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(vars(result)), encoding="utf8")
    tmp.replace(path)
    return result, key


def metrics(pred, actual):
    varying = np.ptp(pred) > 0 and np.ptp(actual) > 0
    return dict(pearson_delta=float(np.corrcoef(pred, actual)[0, 1]) if varying else np.nan,
                spearman_delta=float(spearmanr(pred, actual).statistic) if varying else np.nan,
                rmse_delta=float(np.sqrt(np.mean((pred-actual)**2))))


def rank_agreement(up, down, truth, top_k=50):
    # Compare residuals to residuals. Count missing predictions as misses.
    k = min(top_k, int(np.count_nonzero(truth)))
    if not k:
        return np.nan
    hits = 0
    for sign, ids in [(1, up), (-1, down)]:
        possible = np.flatnonzero(truth * sign > 0)
        best = possible[np.argsort(-sign * truth[possible], kind="stable")[:k]]
        hits += len(set(ids[:len(best)]).intersection(best))
    return hits / (min(k, int((truth > 0).sum())) + min(k, int((truth < 0).sum())))


def evaluate(example, bundle, cache, seed=42, limit=8192):
    prompt, ref = prepare(example, bundle)
    gen, key = generate_cached(bundle.generator, prompt, seed, limit, cache)
    up, down, ignored = parse(gen.text, example.genes)
    status = "complete" if gen.complete else "truncated"
    if not (up or down):
        status = "empty" if gen.complete else status
    row = dict(study=example.study, sample=example.sample, target=example.target,
               partition=partition(example.target), generator=bundle.generator.identity,
               decoder=bundle.decoder.identity, seed=seed, limit=limit, key=key,
               n_controls=example.controls, n_treated=example.treated,
               features=len(ref), positive=int((example.source > 0).sum()),
               up=len(up), down=len(down), ignored=ignored, status=status,
               measured=example.measured is not None)
    if status != "complete":
        return row, None
    predicted = bundle.decoder.reconstruct(up, down, ref.copy())
    if predicted.shape != ref.shape or not np.isfinite(predicted).all() or (predicted < 0).any():
        raise ValueError("Invalid decoder reconstruction")
    # Save predictions separately from the generation cache to permit decoder swaps.
    result = pd.DataFrame(dict(source=example.source, mean_shift=ref, predicted=predicted,
                               predicted_delta=predicted-example.source),
                          index=pd.Index(example.genes, name="gene"))
    if example.measured is not None:
        truth = example.measured - example.source
        result["observed_delta"] = truth
        row["residual_hit_fraction_50"] = rank_agreement(up, down, example.measured-ref)
        row.update(metrics(predicted-example.source, truth))
        row.update({"reference_" + k: v for k, v in metrics(ref-example.source, truth).items()})
        row["no_change_rmse"] = metrics(np.zeros_like(truth), truth)["rmse_delta"]
        row["rmse_gain_over_reference"] = row["reference_rmse_delta"] - row["rmse_delta"]
    return row, result


def run(examples, bundle, folder, seeds=(42,), limit=8192):
    """Write after each completed call. Restart with identical options to reuse generations."""
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    rows = []
    for ex in examples:
        for seed in seeds:
            row, result = evaluate(ex, bundle, folder.parent / "generations", seed, limit)
            row["vector_file"] = ""
            if result is not None:
                row["vector_file"] = f"prediction_{len(rows):04}.csv.gz"
                result.to_csv(folder / row["vector_file"])
            rows.append(row)
            pd.DataFrame(rows).to_csv(folder / "scores.csv", index=False)
    if not rows:
        raise ValueError("No eligible examples. Review coverage, labels and cell filters.")
    return pd.DataFrame(rows)


def summarize(scores):
    """Average repeats within batch, batches within target, then targets equally."""
    good = scores[(scores.status == "complete") & scores.measured]
    if good.empty:
        return pd.DataFrame()
    metrics = ["pearson_delta", "reference_pearson_delta", "spearman_delta",
               "rmse_delta", "reference_rmse_delta", "no_change_rmse",
               "rmse_gain_over_reference", "residual_hit_fraction_50"]
    by = ["study", "generator", "decoder", "partition"]
    batch = good.groupby(by + ["target", "sample"])[metrics].mean()
    targets = batch.groupby(level=by + ["target"]).mean()
    output = targets.groupby(level=by).mean()
    output["targets"] = targets.groupby(level=by).size()
    output["defined_pearson"] = targets.groupby(level=by).pearson_delta.count()
    return output.reset_index()
