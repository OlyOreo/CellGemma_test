"""Paired controls for the development benchmark. No model imports on CPU."""
from itertools import combinations, permutations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import diagnostics as diag, zero_shot as zs


def recover(root, cfg, rows, examples, ref, seed=42):
    """Verify all historical prompt keys using 03 and reuse each selected case once."""
    _, baselines, agreement = diag.evaluate(root, cfg, rows, examples, ref, seed)
    lookup = {(e.sample, e.target): e for e in examples}
    saved, active = [], {}
    for r in rows.itertuples():
        case = (r.sample, r.target)
        if case in active or zs.partition(r.target) != "development":
            raise ValueError("Expected unique development cases")
        active[case] = lookup[case]
        raw = json.loads((Path(root) / "generations" / f"{r.key}.json").read_text())
        saved.append(dict(sample=r.sample, target=r.target, condition="historical",
                          key=r.key, text=raw["text"], complete=raw["complete"]))
    return active, saved, baselines, agreement


def signed_lists(result, genes):
    """Discard a possibly cut final field. Keep ranks and the first sign per gene."""
    words = result["text"].split()
    if not result["complete"]:
        words = words[:-1]
    return zs.parse(" ".join(words), genes)[:2]


def _signed_set(ranked, k):
    up, down = ranked
    if min(len(up), len(down)) < k:
        return None
    return {(1, i) for i in up[:k]} | {(-1, i) for i in down[:k]}


def assignment(matrix):
    """Enumerate one shared target mapping across batches. Include the observed mapping."""
    m = np.asarray(matrix)
    if (m.ndim != 2 or m.shape[0] != m.shape[1] or not 2 <= len(m) <= 7
            or not np.isfinite(m).all()):
        raise ValueError("Exact assignment requires a complete square panel of 2 to 7 targets")
    idx = np.arange(len(m))
    totals = np.array([m[idx, p].sum() for p in permutations(idx)])
    matched = m.trace()
    beats = int((totals >= matched).sum())
    lo, hi = np.quantile(totals, [.05, .95], method="nearest")
    return dict(matched=int(matched), shuffle_mean=float(totals.mean()),
                shuffle_p05=int(lo), shuffle_p95=int(hi), best=int(totals.max()),
                tying_or_beating=beats, assignments=len(totals), tail=beats / len(totals))


def ranking_tables(active, ref, predictions, depths):
    """Report every case, skip assignments with missing comparisons, never fill with zeros."""
    names = sorted({t for b, t in active})
    batches = sorted({b for b, t in active})
    if len({e.genes for e in active.values()}) != 1:
        raise ValueError("Case gene panels or gene order differ")
    if not depths or any(k < 1 for k in depths):
        raise ValueError("Use positive rank depths per sign")
    residuals = {}
    for pair, ex in active.items():
        if ex.measured is None or zs.partition(ex.target) != "development":
            raise ValueError("Use measured development examples")
        residuals[pair] = ex.measured - zs.prepare(ex, ref)[1]

    by_mode = {}
    for item in predictions:
        pair = item["sample"], item["target"]
        mode = by_mode.setdefault(item["condition"], {})
        if pair not in active or pair in mode:
            raise ValueError("Unknown or repeated case within one condition")
        mode[pair] = signed_lists(item, active[pair].genes)

    cases, contrasts, grids, tests = [], [], [], []
    for k in depths:
        truth = {p: diag._signed(x, k) for p, x in residuals.items()}
        for condition, mode in by_mode.items():
            tag = dict(condition=condition, per_sign=k)
            pred = {p: _signed_set(r, k) for p, r in mode.items()}
            matrix = np.zeros((len(names), len(names)), dtype=int)
            valid = True
            for b in batches:
                for i, t in enumerate(names):
                    pair = b, t
                    ranked = mode.get(pair, ([], []))
                    hits = np.array([diag._hits(pred.get(pair), truth.get((b, u))) for u in names])
                    full = np.isfinite(hits).all()
                    if full:
                        matrix[i] += hits.astype(int)
                    else:
                        valid = False
                    other = float(np.delete(hits, i).mean()) if full and len(names) > 1 else np.nan
                    cases.append(dict(**tag, sample=b, target=t, up=len(ranked[0]), down=len(ranked[1]),
                                      hits=hits[i], other_mean=other, matched_gain=hits[i]-other,
                                      uniform_expected=(2*k*k / len(active[pair].genes)
                                                        if pair in active else np.nan)))
            if not valid:
                tests.append(dict(**tag, status="missing pair or insufficient ranks"))
            elif not 2 <= len(names) <= 7:
                tests.append(dict(**tag, status="exact test needs 2 to 7 targets"))
            else:
                tests.append(dict(**tag, status="ok", **assignment(matrix)))
                for label, values in zip(names, matrix):
                    grids.append(dict(**tag, predicted=label, **dict(zip(names, values))))
        for left, right in combinations(by_mode, 2):
            for pair in active:
                x, y = by_mode[left].get(pair), by_mode[right].get(pair)
                if x is None or y is None:
                    continue
                counts = [len(set(a[:k]) & set(b[:k])) if min(len(a), len(b)) >= k else np.nan
                          for a, b in zip(x, y)]
                contrasts.append(dict(sample=pair[0], target=pair[1], per_sign=k,
                                      left=left, right=right, shared_up=counts[0],
                                      shared_down=counts[1], overlap=(counts[0]+counts[1])/(2*k)))
    return dict(case_scores=pd.DataFrame(cases), assignment=pd.DataFrame(tests),
                matrices=pd.DataFrame(grids), overlap=pd.DataFrame(contrasts))


def prefix_checks(group):
    """Compare actual token IDs from one fresh probe session, never re-tokenized text."""
    tests = [("sample42", "repeat42"), ("greedy", "repeat_greedy"),
             ("sample42", "sample43"), ("sample42", "greedy"),
             ("sample42", "budget8192"), ("sample42", "budget11520")]
    data = {r["condition"]: r for r in group}
    if (len(data) != len(group) or len({r["session"] for r in group}) != 1
            or len({r["prompt_hash"] for r in group}) != 1):
        raise ValueError("Prefix checks require one session, one prompt and distinct trials")
    rows = []
    for a, b in tests:
        if a not in data or b not in data:
            continue
        x, y = data[a]["ids"], data[b]["ids"]
        if not x or not y:
            raise ValueError("No generated tokens")
        common = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), min(len(x), len(y)))
        rows.append(dict(first=a, second=b, length_a=len(x), length_b=len(y),
                         identical=x == y, common_prefix=common))
    return pd.DataFrame(rows)
