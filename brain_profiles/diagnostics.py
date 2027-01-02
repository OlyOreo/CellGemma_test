"""Read-only diagnostics for saved development runs. No checkpoint or inference."""
import csv
import json
from itertools import combinations
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import neuronal as n, zero_shot as zs


def _read(path):
    return json.loads(path.read_text(encoding="utf8"))


def inventory(root, study, seed=42, limit=8192):
    """Count distinct saved keys across retries. Never combine different runs for scoring."""
    root = Path(root)
    runs, rows, problems, cache = [], [], [], {}
    for folder in sorted(root.glob("benchmark_*"), reverse=True):
        try:
            cfg = _read(folder / "run.json")
            if cfg["mode"] != "benchmark" or cfg["partition"] != "development":
                continue
            revision = cfg["inputs"]["revision"]
            if limit != cfg["token_limit"] or seed not in cfg["seed_list"]:
                continue
            with (folder / "scores.csv").open(encoding="utf8", newline="") as f:
                records = list(csv.DictReader(f))
        except (OSError, ValueError, KeyError, TypeError, csv.Error) as err:
            problems.append((folder.name, str(err)))
            continue
        keys = set()
        for r in records:
            if r.get("study") != study or r.get("seed") != str(seed):
                continue
            try:
                key = r["key"]
                if not re.fullmatch("[0-9a-f]{64}", key):
                    raise ValueError("Invalid cache key")
                if (r["partition"] != "development" or r["limit"] != str(limit)
                        or r["generator"] != cfg["generator"] or r["decoder"] != cfg["decoder"]
                        or zs.partition(r["target"]) != "development"):
                    raise ValueError("Inconsistent saved metadata")
                if key not in cache:
                    data = _read(root / "generations" / (key + ".json"))
                    if not isinstance(data["text"], str) or type(data["complete"]) is not bool:
                        raise ValueError("Malformed generation")
                    cache[key] = data
                data = cache[key]
                expected = "truncated"
                if data["complete"]:
                    expected = "complete" if int(r["up"]) + int(r["down"]) else "empty"
                if expected != r["status"]:
                    raise ValueError("Status disagrees with cached completion flag")
                words = data["text"].split()
                if len(words) != sum(int(r[k]) for k in ("up", "down", "ignored")):
                    raise ValueError("Saved entry counts disagree with cache")
                sample, target = r["sample"], r["target"]
                if key in keys:
                    continue
                keys.add(key)
                rows.append(dict(run=folder.name, key=key, sample=sample,
                                 target=target, status=expected, entries=len(words),
                                 up=int(r["up"]), down=int(r["down"]), ignored=int(r["ignored"]),
                                 distinct_last_50=len(set(words[-50:]))))
            except (KeyError, OSError, ValueError, TypeError) as err:
                problems.append((folder.name, f"{r.get('target')} / {r.get('sample')}: {err}"))
        if keys:
            runs.append(dict(run=folder.name, saved=len(keys), revision=revision))
    if not runs:
        raise ValueError(f"No readable development cache for {study}, seed {seed}, limit {limit}. "
                         f"Check the Drive path and filters. {problems[:3]}")
    summary = pd.DataFrame(runs).sort_values(["saved", "run"], ascending=False).reset_index(drop=True)
    return summary, pd.DataFrame(rows), pd.DataFrame(problems, columns=["run", "problem"])


def select(root, summary, rows, run=""):
    name = run.strip() or summary.run.iloc[0]
    if name not in set(summary.run):
        raise ValueError("Select a folder name from the inventory")
    selected = rows[rows.run == name].copy()
    if selected.duplicated(["target", "sample"]).any():
        raise ValueError("Conflicting keys within one run for the same case")
    return _read(Path(root) / name / "run.json"), selected


def reference(revision, controls=True):
    """Only public JSON assets from the run's revision. No weights or tokenizer."""
    from huggingface_hub import hf_hub_download

    def asset(name):
        return _read(Path(hf_hub_download("google/cellgemma-e4b", name, revision=revision)))

    shift = asset("decoders/k562/mean_delta_global.json")
    descriptions = asset("kg_sentences.json")
    ref = SimpleNamespace(global_shift={k.upper(): float(v) for k, v in shift.items()},
                          descriptions={k.upper(): v for k, v in descriptions.items()
                                        if isinstance(v, str) and v.strip()})
    control = asset("controls_sample.json")["k562"] if controls else None
    return ref, control


def restore(root, study, cfg, ref):
    """Use a private staging directory so existing Drive inputs are never overwritten."""
    from shutil import copyfile
    from tempfile import TemporaryDirectory

    inputs = cfg["inputs"]
    with TemporaryDirectory() as tmp:
        for name in ("hgnc_complete_set.txt", n.STUDIES[study]):
            for suffix in ("", ".json"):
                source = Path(root) / "cache" / (name + suffix)
                if source.is_file():
                    copyfile(source, Path(tmp) / source.name)
        coding, hgnc = n.coding_genes(tmp)
        if hgnc != inputs["hgnc_sha256"]:
            raise ValueError("HGNC changed. Restore the original HGNC file and its .json stamp.")
        x, obs, symbols, checksum = n.public_study(study, tmp)
    if checksum != inputs["dataset_checksum"]:
        raise ValueError("Study checksum differs from the saved run")
    cases, report = n.benchmark(study, x, obs, symbols, ref, coding,
                                min_features=cfg["min_features"], min_cells=cfg["min_cells"],
                                max_targets=cfg["max_targets"], split="development")
    if any(report[k] != inputs[k] for k in ("selected", "shared_features", "passing_rows")):
        raise ValueError("Reconstructed study coverage differs from notebook 02")
    # Describe individual controls from each matching batch on the same gene panel.
    ix, genes = n.align(symbols, ref, coding)
    batches = obs.batch.astype(str).to_numpy()
    controls = obs.perturbation.astype(str).str.strip().str.upper().to_numpy() == "CONTROL"
    singles = []
    for batch in sorted({e.sample for e in cases}):
        ids = np.flatnonzero(controls & (batches == batch))
        mat = n.check_counts(x[ids][:, ix])
        mat.eliminate_zeros()
        ids = np.flatnonzero(mat.getnnz(axis=1) >= cfg["min_features"])
        for row in np.random.default_rng(42).permutation(ids)[:50]:
            singles.append((batch, n.expression(mat.getrow(row).toarray())))
    return cases, singles


def _signed(x, k):
    """Return no comparison if either sign has insufficient support."""
    result = set()
    for sign in (1, -1):
        idx = np.flatnonzero(sign * x > 0)
        if len(idx) < k:
            return None
        top = idx[np.argsort(-sign * x[idx], kind="stable")[:k]]
        result.update((sign, int(i)) for i in top)
    return result


def _hits(a, b):
    return len(a & b) if a is not None and b is not None else np.nan


def _ignored(words, genes):
    valid, seen = set(genes), set()
    counts = dict(malformed=0, outside_panel=0, repeated=0)
    for word in words:
        name = word[1:].upper()
        if word[0] not in "+-" or not name:
            counts["malformed"] += 1
        elif name not in valid:
            counts["outside_panel"] += 1
        elif name in seen:
            counts["repeated"] += 1
        else:
            seen.add(name)
    return counts


def evaluate(root, cfg, selected, cases, ref, seed=42):
    """Score saved prefixes separately. Never impute missing ranks or decode a partial list."""
    lookup = {(e.target, e.sample): e for e in cases}
    ranks, baselines, groups = [], [], {}
    for r in selected.itertuples():
        e = lookup.get((r.target, r.sample))
        if e is None or e.measured is None:
            raise ValueError(f"Missing measured case for {r.target} / {r.sample}")
        prompt, baseline = zs.prepare(e, ref)
        key = zs.fingerprint(json.dumps([cfg["generator"], prompt, seed, cfg["token_limit"]]))
        if key != r.key:
            raise ValueError(f"Prompt mismatch for {r.target} / {r.sample}. No score assigned.")
        gen = _read(Path(root) / "generations" / (key + ".json"))
        words = gen["text"].split()
        u, d, ignored = zs.parse(gen["text"], e.genes)
        if ((len(u), len(d), ignored) != (r.up, r.down, r.ignored)
                or gen["complete"] != (r.status != "truncated")):
            raise ValueError("Saved counts or completion flag disagree with replay")
        # The last decoded field may be cut mid-symbol, even if it looks valid.
        if not gen["complete"]:
            u, d, _ = zs.parse(" ".join(words[:-1]), e.genes)
        delta, residual = e.measured - e.source, e.measured - baseline
        identity = dict(target=r.target, sample=r.sample)
        row = dict(**identity, key=key, status=r.status, entries=len(words),
                   used_up=len(u), used_down=len(d), **_ignored(words, e.genes))
        for k in (50, 100):
            pred = ({(1, i) for i in u[:k]} | {(-1, i) for i in d[:k]}
                    if min(len(u), len(d)) >= k else None)
            row[f"hits_of_{2*k}"] = _hits(pred, _signed(residual, k))
            row[f"uniform_expected_{2*k}"] = 2 * k * k / len(e.genes)
        ranks.append(row)
        zero = float(np.sqrt(np.mean(delta**2)))
        shifted = float(np.sqrt(np.mean(residual**2)))
        baselines.append(dict(**identity, n_control=e.controls, n_treated=e.treated,
                              no_change_rmse=zero, reference_rmse=shifted,
                              gain_over_no_change=zero - shifted))
        groups.setdefault(e.target, []).append((e, delta, residual, e.source - baseline))

    pairs = []
    for target, group in groups.items():
        for left, right in combinations(group, 2):
            if left[0].genes != right[0].genes:
                raise ValueError("Batch feature order differs")
            pair = dict(target=target, first=left[0].sample, second=right[0].sample)
            for field, x, y in zip(("change", "residual", "reference_only"), left[1:], right[1:]):
                pair[field + "_hits_of_100"] = _hits(_signed(x, 50), _signed(y, 50))
            pairs.append(pair)
    return pd.DataFrame(ranks), pd.DataFrame(baselines), pd.DataFrame(pairs)


def input_profiles(cases, singles, control=None):
    """Descriptive sparsity on an identical feature panel for all available inputs."""
    genes = cases[0].genes
    idx = np.arange(len(genes))
    vectors = []
    if control is not None:
        names = pd.Index([g.upper() for g in control["genes"]])
        unique = ~names.duplicated(keep=False)
        lookup = {g: j for j, g in enumerate(names) if unique[j]}
        idx = np.array([i for i, g in enumerate(genes) if g in lookup], dtype=int)
        if not len(idx):
            raise ValueError("No common K562 genes")
        panel = [lookup[genes[i]] for i in idx]
        vectors.append(("K562 example", "0", np.asarray(control["cells"][0]["expression"])[panel]))
    vectors.extend(("Neuron control", b, x[idx]) for b, x in singles)
    for batch, e in {e.sample: e for e in cases}.items():
        vectors.append(("Neuron pooled", batch, e.source[idx]))
    return pd.DataFrame([dict(source=source, batch=b, genes=len(x),
                              positive=int(np.count_nonzero(x > 0)),
                              zero_percent=100 * float(np.mean(x == 0)))
                         for source, b, x in vectors])
