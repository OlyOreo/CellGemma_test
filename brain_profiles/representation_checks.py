"""CPU-only post hoc checks on the locked public 07 description benchmark."""
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from . import frozen_probe as fp, supervised as s

GAUSSIAN_DRAWS = 256
TRAIN_SHUFFLES = 1000
CONTROL_SEED = 704
MODELS = ("no_change", "train_mean", "text_ridge", "frozen_ridge")


def source_run(root, run_id=""):
    parent = Path(root)/"supervised"/"frozen_probe"
    if run_id and not re.fullmatch(r"[0-9]{8}T[0-9]{12}Z", run_id):
        raise ValueError("Use the timestamp folder name from 07")
    options = [parent/run_id] if run_id else sorted(parent.glob("*"), reverse=True)
    for folder in options:
        path = folder/"manifest.json"
        if not path.is_file():
            continue
        meta = json.loads(path.read_text(encoding="utf8"))
        if meta.get("status") != "complete":
            continue
        expected = dict(study=s.STUDY, plan_sha256=s.PLAN_SHA, revision=s.REVISION,
                        evaluated="validation", method=fp.METHOD, model=fp.MODEL,
                        alpha=s.ALPHA, audit=s.AUDIT_ID, seed=s.SEED,
                        training=s.SIZES["train"], validation=s.SIZES["validation"])
        if any(meta.get(k) != v for k,v in expected.items()):
            raise ValueError(f"Source {folder.name} differs from the 07 protocol. Check RUN_ID.")
        for key in ("extraction","summary","validation_cases","assignment"):
            if s.digest(folder/(key+".csv")) != meta["tables"][key]:
                raise ValueError(f"Checksum failed for 07 {key}. Restore the original report.")
        return folder, meta
    raise FileNotFoundError("No completed 07 report found. Check Drive and RUN_ID.")


def read_cache(root, folder, meta, data):
    """Rebuild keys with the ORIGINAL GPU package versions, never call the model."""
    names = data.train + data.validation
    if (fp.fingerprint(names) != meta["target_order_sha256"] or set(names) != set(data.descriptions)
            or len(names) != len(set(names)) or any(s.zs.partition(t) != "development" for t in names)):
        raise ValueError("Unexpected targets or ordering in 07")
    packages = meta["environment"]["packages"]
    identity = dict(plan=s.PLAN_SHA, revision=s.REVISION, model=fp.MODEL, method=fp.METHOD,
                    precision="bf16", versions={k:packages[k] for k in ("transformers","torch","tokenizers")})
    log = pd.read_csv(folder/"extraction.csv", dtype={"key":str})
    size = meta["batch_size"]
    if size < 1 or len(log) != (len(names)+size-1)//size:
        raise ValueError("Unexpected number of cached batches")
    blocks = []
    for i,row in enumerate(log.itertuples()):
        group = [(t,data.descriptions[t].strip()) for t in names[i*size:(i+1)*size]]
        key = fp.fingerprint([identity,group])
        if (row.chunk,row.key,row.count,row.width) != (i+1,key,len(group),meta["width"]):
            raise ValueError("Cache log disagrees with the ordered descriptions")
        path = Path(root)/"supervised"/"frozen_cache"/(key+".npz")
        item = fp.cached_chunk(path,key,len(group))
        if item is None or item[0].shape[1] != row.width:
            raise ValueError(f"Missing or damaged 07 batch {i+1}. Restore the 07 cache or resume 07.")
        blocks.append(item[0])
    return np.concatenate(blocks)


def geometry(x, name):
    """Unnormalized, training-only geometry. The covariance spectrum uses centered rows."""
    x = np.asarray(x,dtype=float)
    lengths = np.linalg.norm(x,axis=1)
    valid = x[lengths > 0]/lengths[lengths > 0,None]
    gram = valid @ valid.T
    cosine = gram[np.triu_indices(len(valid),1)]
    z = x-x.mean(axis=0)
    eig = np.linalg.eigvalsh(z @ z.T)[::-1]
    eig = eig[eig > max(eig[0],0)*max(x.shape)*np.finfo(float).eps]
    if not len(eig):
        raise ValueError("No variance in training features")
    share = eig/eig.sum()
    return dict(features=name, dimensions=x.shape[1], train_rows=len(x), nonzero=len(valid),
                rank=len(eig), effective_rank=np.exp(-(share*np.log(share)).sum()),
                pc1_fraction=share[0], pcs_for_90=int(np.searchsorted(np.cumsum(share),.9)+1),
                mean_cosine=cosine.mean() if len(cosine) else np.nan)


def dense_weights(x, n):
    """Dense equivalent of 07's sparse ridge calculation for simulated designs."""
    x = np.asarray(x,dtype=float)
    x = x-x[:n].mean(axis=0)
    norms = np.linalg.norm(x,axis=1)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
        raise ValueError("Collapsed or nonfinite features")
    x /= norms[:,None]
    x -= x[:n].mean(axis=0)
    a = x[:n]
    return np.linalg.solve(a@a.T + s.ALPHA*np.eye(n), a@x[n:].T).T


class Panel:
    """Small inner-product matrices reproduce the full masked RMSE, per target and batch."""
    def __init__(self, data):
        a,b = data.controls["split"]
        keep = np.array([g not in data.descriptions for g in data.genes])
        y = (data.treated["train"]-a)[...,keep].astype(float)
        self.truth = (data.treated["validation"]-b)[...,keep].astype(float)
        self.mean = y.mean(axis=0)
        self.residual = y-self.mean
        ref = self.truth-self.mean
        # Batch-first shapes. Each control draw needs only training and validation Gram matrices.
        tr = self.residual.transpose(1,0,2)
        val = ref.transpose(1,0,2)
        self.gram = (tr @ tr.transpose(0,2,1))/tr.shape[2]
        self.cross = (val @ tr.transpose(0,2,1))/tr.shape[2]
        self.zero = np.sqrt((self.truth**2).mean(axis=2))
        self.base = (ref**2).mean(axis=2)

    def terms(self, w):
        size = ((w @ self.gram)*w).sum(axis=-1).T
        alignment = (self.cross*w).sum(axis=-1).T
        return np.maximum(0,size), alignment

    def errors(self, w):
        size, align = self.terms(w)
        return np.sqrt(np.maximum(0,self.base+size-2*align))

    def grid(self, w):
        # Rows index predicted targets, columns index measured targets.
        size, _ = self.terms(w)
        overlap = w @ self.cross.transpose(0,2,1)
        mse = self.base.T[:,None,:] + size.T[:,:,None] - 2*overlap
        return np.sqrt(np.maximum(0,mse)).mean(axis=0)

    def predict(self, w):
        shape = self.truth.shape
        return self.mean + (w @ self.residual.reshape(len(self.residual),-1)).reshape(shape)

    def describe(self, w):
        size, align = self.terms(w)
        return dict(rmse=self.errors(w).mean(), deviation_rms=np.sqrt(size.mean()),
                    size_cost=size.mean(), alignment_credit=2*align.mean(),
                    mse_gain_mean=2*align.mean()-size.mean())


def matched(w, panel, rms):
    current = np.sqrt(panel.terms(w)[0].mean())
    if current <= 1e-14 or rms <= 1e-14:
        raise ValueError("Cannot scale a prediction with zero deviation")
    return w * (rms/current)


def verify_replay(folder, data, errors):
    old = pd.read_csv(folder/"validation_cases.csv",dtype={"batch":str},keep_default_na=False)
    summary = pd.read_csv(folder/"summary.csv")
    if (set(old.model) != set(MODELS) or set(old.panel) != {"masked"}
            or set(old.controls) != {"split"} or len(summary)!=len(MODELS)):
        raise ValueError("Expected exactly the four masked 07 comparisons")
    index = pd.MultiIndex.from_product([data.validation,s.BATCHES],names=["target","batch"])
    report = []
    for model in MODELS:
        rows = old[old.model==model].set_index(["target","batch"])
        actual = errors[model].ravel()
        if len(rows)!=len(index) or not rows.index.is_unique or not rows.index.difference(index).empty:
            raise ValueError("Changed 07 target or batch grid")
        previous = rows.loc[index,"rmse"].to_numpy(dtype=float)
        mean = float(summary.set_index("model").at[model,"rmse"])
        if (not np.allclose(actual,previous,atol=1e-7,rtol=0)
                or not np.isclose(actual.mean(),mean,atol=1e-7,rtol=0)):
            raise ValueError(f"Failed to reproduce the 07 errors for {model}")
        report.append(dict(model=model,cases=len(actual),rmse=actual.mean(),
                           max_abs_diff=np.max(np.abs(actual-previous))))
    return pd.DataFrame(report)

def simulations(panel, frozen, width, random_draws, shuffles):
    if min(random_draws,shuffles)<1:
        raise ValueError("Use positive simulation counts")
    nval,ntrain = frozen.shape
    reference = panel.describe(frozen)
    rms = reference["deviation_rms"]
    rows = []
    for kind,count,seed in [("Gaussian",random_draws,CONTROL_SEED),
                            ("shuffled_train",shuffles,CONTROL_SEED+1)]:
        print("Running",count,kind,"comparisons",flush=True)
        rng = np.random.default_rng(seed)
        for i in range(count):
            if kind=="Gaussian":
                w = dense_weights(rng.standard_normal((ntrain+nval,width)),ntrain)
            else:
                # Reorder columns once for all batches. Equivalent to shuffling training features
                # against labels and refitting the dual ridge system with the same validation rows.
                w = frozen[:,rng.permutation(ntrain)]
            for name,weights in [("original",w), ("matched",matched(w,panel,rms))]:
                rows.append(dict(control=kind,scale=name,draw=i,**panel.describe(weights)))
    draws = pd.DataFrame(rows)
    summary = []
    for (control,scale),part in draws.groupby(["control","scale"]):
        errors = part.rmse.to_numpy()
        wins = int((errors <= reference["rmse"]+1e-14).sum())
        summary.append(dict(control=control,scale=scale,draws=len(errors),
                            median_rms=part.deviation_rms.median(), median_rmse=np.median(errors),
                            p05=np.quantile(errors,.05),p95=np.quantile(errors,.95),
                            median_minus_frozen=np.median(errors)-reference["rmse"],
                            ties_or_better=wins, fraction=wins/len(errors)))
    return pd.DataFrame(summary),draws


def assignment_checks(panel, frozen, text, permutations, folder):
    grid = panel.grid(frozen)
    idx = np.arange(len(frozen))
    observed = grid.diagonal().mean()
    values = grid[idx,permutations].mean(axis=1)
    wins = int(np.sum(values <= observed+1e-14))
    primary = pd.DataFrame([dict(rmse=observed, shuffled_mean=values.mean(),
                    advantage=values.mean()-observed, draws=len(values), ties_or_better=wins,
                    p_mc=(wins+1)/(len(values)+1))])
    # Compare hits using identical mappings across models and batches.
    pred_f = panel.predict(frozen)
    pred_t = panel.predict(text)
    saved = pd.read_csv(folder/"assignment.csv")
    contrasts = []
    for k in (50,100):
        a = s.hit_grid(pred_f,panel.truth,k)
        b = s.hit_grid(pred_t,panel.truth,k)
        if a is None or b is None:
            contrasts.append(dict(depth=2*k,status="insufficient ranks"))
            continue
        for model, scores in [("frozen_ridge",a),("text_ridge",b)]:
            prev = saved[(saved.depth==2*k) & (saved.model==model)]
            if len(prev)!=1 or scores[0].trace()!=prev.matched.iloc[0]:
                raise ValueError("07 signed hits changed. Check the source run and package versions.")
        delta = s.assignment(a[0]-b[0],permutations)
        contrasts.append(dict(depth=2*k,status="ok",frozen=int(a[0].trace()),text=int(b[0].trace()),
                            difference=delta["matched"], shuffled_difference=delta["null_mean"],
                            p_mc=delta["p_mc"]))
    return primary,pd.DataFrame(contrasts)


def uncertainty(errors,bootstrap,empty):
    base = errors["frozen_ridge"].mean(axis=1)
    comparisons = []
    for model, values in errors.items():
        if model=="frozen_ridge":
            continue
        gain = values.mean(axis=1)-base
        avg,lo,hi = s.interval(gain,bootstrap)
        leave = (gain.sum()-gain)/(len(gain)-1)
        comparisons.append(dict(comparator=model, wins=int((gain>0).sum()), n=len(gain),
                                avg_gain=avg, median_gain=np.median(gain), lo=lo, hi=hi,
                                omit_one_min=leave.min(),omit_one_max=leave.max()))
    coverage = []
    for label,take in [("empty",empty), ("nonempty",~empty)]:
        if take.any():
            gain = errors["text_ridge"].mean(axis=1)[take]-base[take]
            coverage.append(dict(vocabulary=label,targets=len(gain),wins=int((gain>0).sum()),
                                 avg_gain=gain.mean(),median_gain=np.median(gain)))
    return pd.DataFrame(comparisons),pd.DataFrame(coverage)


def evaluate(data, vectors, folder, random_draws, shuffles):
    panel = Panel(data)
    ntrain = len(data.train)
    x,v = s.text_features(data.train,data.validation,data.descriptions)
    text = s.ridge_weights(x,v)
    frozen = fp.probe_weights(vectors,ntrain)
    if not np.allclose(frozen,dense_weights(vectors,ntrain),atol=1e-10,rtol=1e-9):
        raise ValueError("Dense and sparse forms of the 07 fit disagree")
    errors = dict(no_change=panel.zero, train_mean=np.sqrt(panel.base),
                  text_ridge=panel.errors(text), frozen_ridge=panel.errors(frozen))
    replay = verify_replay(folder,data,errors)
    print("Verified",int(replay.cases.sum()),"individual 07 errors",flush=True)
    rms = panel.describe(frozen)["deviation_rms"]
    scaled = matched(text,panel,rms)
    errors["text_matched"] = panel.errors(scaled)
    sizes = pd.DataFrame([dict(model=model,**panel.describe(w)) for model,w in
                          [("text_ridge",text),("text_matched",scaled),("frozen_ridge",frozen)]])
    geom = pd.DataFrame([geometry(vectors[:ntrain],"frozen"),geometry(x.toarray(),"TF-IDF")])
    rng = np.random.default_rng(s.SEED)
    n = len(frozen)
    permutations = np.stack([rng.permutation(n) for _ in range(s.DRAWS)])
    bootstrap = rng.integers(0,n,size=(s.DRAWS,n))
    paired,coverage = uncertainty(errors,bootstrap,v.getnnz(axis=1)==0)
    assignment,signed = assignment_checks(panel,frozen,text,permutations,folder)
    controls, draws = simulations(panel,frozen,vectors.shape[1],random_draws,shuffles)
    return dict(replay=replay,assignment=assignment,magnitude=sizes,controls=controls,
                paired=paired,vocabulary=coverage,geometry=geom,signed=signed,simulations=draws)


def run(root,dest,environment=None,run_id=""):
    state,plan = s.locked_plan(root)
    folder,meta = source_run(root,run_id)
    if (meta["checksum"] != state["studies"][s.STUDY]["checksum"]
            or meta["hgnc_sha256"] != state["hgnc_sha256"]):
        raise ValueError("Study or HGNC digest differs from the 07 run")
    dest = Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    manifest = dict(study=s.STUDY,audit=s.AUDIT_ID,plan_sha256=s.PLAN_SHA,revision=s.REVISION,
                    source_run=folder.name,source_sha256=s.digest(folder/"manifest.json"),
                    environment=environment,validation_only=True,seed=s.SEED,draws=s.DRAWS,
                    gaussian_seed=CONTROL_SEED,train_shuffle_seed=CONTROL_SEED+1,
                    random_draws=GAUSSIAN_DRAWS,train_shuffles=TRAIN_SHUFFLES,
                    main_check="frozen validation RMSE under target reassignment")
    def checkpoint(status):
        manifest["status"] = status
        (dest/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    checkpoint("checking inputs")
    print("Restoring",folder.name,"on CPU",flush=True)
    data = s.load_inputs(root,state,plan)
    vectors = read_cache(root,folder,meta,data)
    manifest.update(width=vectors.shape[1],vectors=len(vectors))
    print("Verified cached vectors",vectors.shape,flush=True)
    checkpoint("running diagnostics")
    tables = evaluate(data,vectors,folder,GAUSSIAN_DRAWS,TRAIN_SHUFFLES)
    s.audit.write_tables(dest,tables)
    manifest["tables"] = {k:s.digest(dest/(k+".csv")) for k in tables}
    lines = ["07B | GSE152988 | exploratory validation diagnostics", "07 run " + folder.name,
             "Plan SHA-256 " + s.PLAN_SHA, f"Frozen vectors {vectors.shape}",
             "All comparisons use masked genes and disjoint controls.",
             "Positive paired gains favor frozen vectors. Lower RMSE is better.",
             "Control fractions count simulated errors at or below frozen RMSE.",
             "Signed tests compare the difference in hits using the same random mappings.",
             "No holdout or external scores. No new checkpoint inference."]
    for key,frame in tables.items():
        if key != "simulations":
            lines.extend(["",key,frame.to_string(index=False,float_format="%.9f")])
    (dest/"review.txt").write_text("\n".join(lines)+"\n",encoding="utf8")
    manifest["review_sha256"] = s.digest(dest/"review.txt")
    checkpoint("complete")
    return tables
