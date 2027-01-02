"""Crossed leave-one-condition and leave-one-donor-out benchmark for public day-7 data."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from . import donor_prediction as dp

REVISION = "6212145e0131d3744171739ea5232afc6aaa7c76"
KG_URL = f"https://huggingface.co/google/cellgemma-e4b/resolve/{REVISION}/kg_sentences.json"
KG_SHA = "789851c4a58e60f2affce93b10bcafddb6b30000aeba1f62714a02afd1e697d3"
SEED = 1717
DRAWS = 10000
PENALTY = 1.


def descriptions(root, fetch=False):
    path = Path(root) / "cache" / "kg_sentences.json"
    if path.is_file():
        data = path.read_bytes()
    elif fetch:
        response = requests.get(KG_URL, timeout=(30, 180))
        response.raise_for_status()
        data = response.content
    else:
        raise FileNotFoundError("Missing kg_sentences.json. Check the cache or enable fetch.")
    if hashlib.sha256(data).hexdigest() != KG_SHA:
        raise ValueError("CellGemma description checksum mismatch")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return {k.upper(): v for k, v in json.loads(data).items() if isinstance(v, str) and v.strip()}


def describe(labels, docs):
    """Cosine similarity of distinct endpoints in the supplied graph sentences."""
    if len(set(labels)) != len(labels) or len(labels) < 3:
        raise ValueError("Expected distinct condition labels")
    features = []
    for label in labels:
        terms = set()
        for line in docs.get(label, "").splitlines():
            fields = line.upper().split()
            if not fields or fields == [label]:
                continue
            if len(fields) != 3 or fields[1] != "FUNCTIONAL":
                raise ValueError("Unexpected reference description format")
            terms.update((fields[0], fields[2]))
        features.append(terms - {label})
    sims = np.array([[len(a & b) / np.sqrt(len(a)*len(b)) if a and b else 0.
                      for b in features] for a in features])
    return sims


def transfer_weights(similarity):
    """Ridge on training deviations. No cross-similarity implies exactly zero deviation."""
    n = len(similarity)
    weights = np.zeros((n, n))
    for t in range(n):
        train = np.arange(n) != t
        gram = similarity[np.ix_(train, train)]
        w = np.linalg.solve(gram + PENALTY*np.eye(n-1), similarity[t, train])
        weights[t, train] = w - w.mean()
    return weights


def predictors(train, weights):
    """Each row predicts one label. Its scale factors and mean exclude that label."""
    n = train.shape[1]
    if (weights.shape != (n, n) or np.any(weights.diagonal() != 0)
            or not np.allclose(weights.sum(axis=1), 0., atol=1e-12)):
        raise ValueError("Weights must exclude each test condition and sum to zero")
    donors_mean = train.mean(axis=0)
    blind = np.empty_like(donors_mean)
    scales = np.empty((n, 2))
    for t in range(n):
        fit = train[:, np.arange(n) != t, :]
        blind[t] = fit.mean(axis=(0, 1))
        # Equivalent to the two inner-donor scales from Notebook 16. Compute the
        # condition Gram as a sum of centered donor products, without test labels.
        shared = fit.mean(axis=1)
        deviations = (fit - shared[:, None]).reshape(len(fit), -1)
        scales[t] = dp.weight(shared @ shared.T), dp.weight(deviations @ deviations.T)
    baseline = scales[:, 0, None] * blind
    kg = baseline + scales[:, 1, None] * (weights @ donors_mean)
    models = dict(no_change=np.zeros_like(blind), train_mean=blind, shrunk_mean=baseline, kg_ridge=kg)
    return models, scales


def permute_gain(terms, weights, draws=DRAWS, seed=SEED):
    """Relabel whole descriptions once per draw, consistently across all outer folds."""
    n = len(weights)
    if draws < 1 or not terms:
        raise ValueError("Need positive draws and held-out folds")
    rng = np.random.default_rng(seed)
    gains = []
    # Since the penalty and features are fixed, reassigning documents permutes
    # both axes of the full leave-one-out weight matrix. The response-only
    # shrinkage and training means do not depend on descriptor assignment.
    for start in range(0, draws+1, 250):
        order = rng.random((min(250, draws+1-start), n)).argsort(axis=1)
        if start == 0:
            order[0] = np.arange(n)
        w = weights[order[:, :, None], order[:, None, :]]
        total = np.zeros(len(order))
        for gram, cross, scales in terms:
            h = w * scales[None, :, None]
            total += np.sum(h * (2*cross - h @ gram), axis=(1, 2)) / n
        gains.extend(total / len(terms))
    null = np.array(gains[1:])
    ties = int(np.sum((null >= gains[0]) | np.isclose(null, gains[0], rtol=1e-12, atol=1e-16)))
    return dict(mse_gain=gains[0], null_mean=null.mean(), null_p95=np.quantile(null, .95),
                draws=draws, seed=seed, ties_or_better=ties, p_mc=(ties+1)/(draws+1))


def evaluate(y, coverage, similarity, draws=DRAWS):
    if (y.ndim != 3 or not np.isfinite(y).all() or y.shape[1] < 3
            or similarity.shape != (y.shape[1], y.shape[1])
            or not np.isfinite(similarity).all() or not np.allclose(similarity, similarity.T)):
        raise ValueError("Review the expression profiles and description alignment")
    w = transfer_weights(similarity)
    scores, breadth, terms, shrinkage = [], [], [], []
    for scope in ("donor", "exclude_batch"):
        losses = []
        for person, lane, train, truth in dp.folds(y, coverage, scope == "exclude_batch"):
            models, scales = predictors(train, w)
            if scope == "donor":
                mean = train.mean(axis=0)
                residual = truth - models["shrunk_mean"]
                terms.append((mean @ mean.T / mean.shape[1], residual @ mean.T / mean.shape[1],
                              scales[:, 1]))
            shrinkage.append(dict(analysis=scope, donor=person, test_batch=lane,
                                  mean_common_scale=scales[:, 0].mean(),
                                  mean_condition_scale=scales[:, 1].mean()))
            loss = {}
            for name, predicted in models.items():
                result = dp.score(predicted, truth)
                scores.append(result.assign(analysis=scope, donor=person, model=name))
                loss[name] = result.mse.to_numpy()
            losses.append(pd.DataFrame(loss).to_numpy())
        averages = pd.DataFrame(np.mean(losses, axis=0), columns=list(models))
        for ref in ("no_change", "shrunk_mean"):
            gain = averages[ref] - averages.kg_ridge
            breadth.append(dict(analysis=scope, reference=ref, conditions=len(gain),
                                better=int((gain > 0).sum()), tied=int((gain == 0).sum()),
                                worse=int((gain < 0).sum()), median_mse_gain=gain.median(),
                                mean_mse_gain=gain.mean()))
    scores = pd.concat(scores, ignore_index=True)
    summary = dp.summarize(scores, ["analysis", "model"])
    donors = dp.summarize(scores, ["analysis", "donor", "model"])
    test = permute_gain(terms, w, draws)
    observed = summary.loc[summary.analysis == "donor"].set_index("model").mse
    np.testing.assert_allclose(test["mse_gain"], observed.shrunk_mean-observed.kg_ridge,
                               rtol=1e-8, atol=1e-14)
    return dict(summary=summary, donors=donors, breadth=pd.DataFrame(breadth),
                permutation=pd.DataFrame([test]), scales=pd.DataFrame(shrinkage))


def reference(root, fetch=False):
    if not fetch and not (Path(root) / "cache" / "ucsc_tf_screen" / "meta.tsv").exists():
        raise FileNotFoundError("Missing UCSC metadata")
    labels = dp.a.load_metadata(root)[3]["IN"][1]
    docs = descriptions(root, fetch)
    sim = describe(labels, docs)
    support = np.count_nonzero(transfer_weights(sim), axis=1) > 0
    return sim, dict(conditions=len(labels), descriptions=sum(t in docs for t in labels),
                     transferable=int(support.sum()), fallback=int((~support).sum()))


def report(y, coverage, info, similarity, support, dest):
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    if (y.shape != (8, info["conditions"], info["scored_genes"])
            or info["conditions"] != support["conditions"]
            or info["annotation"] != "IN" or info["day"] != "D7"):
        raise ValueError("Expected the Notebook 16 inhibitory-neuron cohort")
    results = evaluate(y, coverage, similarity)
    results["coverage"] = coverage
    dest.mkdir(parents=True)
    for name, table in results.items():
        table.to_csv(dest / (name + ".csv"), index=False)
    lines = ["17 | Previously unobserved condition and donor, day-7 inhibitory neurons",
             "Each prediction excludes its donor and its condition from all fitted outcomes.",
             "Graph reference only. No model weights or generated responses.",
             "Description coverage", pd.DataFrame([support]).to_string(index=False),
             "", results["summary"].drop(columns="mse").round(7).to_string(index=False),
             "", "Per-donor RMSE",
             results["donors"].pivot(index=["analysis", "donor"], columns="model",
                                     values="rmse").round(7).to_string(),
             "", "Condition counts and MSE gains for kg_ridge",
             results["breadth"].to_string(index=False),
             "", "Reassignment test of MSE gain over shrunk_mean in the donor analysis",
             results["permutation"].to_string(index=False),
             "Positive gains favor the graph model. Four donors, overlapping training folds."]
    (dest / "review.txt").write_text("\n".join(lines)+"\n", encoding="utf8")
    record = dict(info, status="complete", seed=SEED, draws=DRAWS, penalty=PENALTY,
                  description_source=KG_URL, description_sha256=KG_SHA, support=support,
                  statistic="MSE(shrunk_mean) - MSE(kg_ridge)", primary="donor",
                  train_conditions=info["conditions"]-1, train_donors=3)
    (dest / "manifest.json").write_text(json.dumps(record, indent=2)+"\n", encoding="utf8")
    return results


def run(root, dest, *, fetch=False):
    similarity, support = reference(root, fetch)
    y, coverage, info = dp.prepare(root, fetch=fetch)
    return report(y, coverage, info, similarity, support, dest)
