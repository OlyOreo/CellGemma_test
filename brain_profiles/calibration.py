"""Training-only coefficient estimation on the locked healthy-neuron development panel."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from . import representation_checks as rc, supervised as s

SOURCE = "20261212T192544964165Z"
FOLDS = 4
REPEATS = 8
SEED = 808
METHODS = ("text", "frozen")


def partitions(names):
    """Keep each target and all its batches together in a deterministic fold."""
    if len(set(names)) != len(names) or len(names) < 2*FOLDS:
        raise ValueError("Need distinct targets and enough observations per fold")
    if any(s.zs.partition(t) != "development" for t in names):
        raise ValueError("Only development targets may enter calibration")
    order = sorted(range(len(names)), key=lambda j: s.zs.fingerprint("calibration-v1|" + names[j]))
    indices = np.arange(len(names))
    for test in np.array_split(order, FOLDS):
        yield np.setdiff1d(indices,test), test


def inner_controls(training, expected):
    """For each split, use both directions with disjoint, equally sized control subsets."""
    rng = np.random.default_rng(SEED)
    if set(training) != set(s.BATCHES):
        raise ValueError("Missing training control group")
    blocks, log = [], []
    for i,b in enumerate(s.BATCHES):
        x = training[b]
        half = x.shape[0]//2
        if half < 2 or not np.array_equal(s.n.expression(x.sum(axis=0,dtype=float)),expected[i]):
            raise ValueError("Control pool does not reproduce the original training baseline")
        pairs = []
        for _ in range(REPEATS):
            ids = rng.permutation(x.shape[0])[:2*half]
            left,right = ids[:half],ids[half:]
            if np.intersect1d(left,right).size:
                raise ValueError("Shared inner control cells")
            c = [s.n.expression(x[t].sum(axis=0,dtype=float)) for t in (left,right)]
            pairs.extend([c,c[::-1]])
        blocks.append(np.asarray(pairs))
        log.append(dict(batch=b, training_controls=x.shape[0], inner_per_arm=half,
                        unused_per_split=x.shape[0]-2*half, reused_within_pair=0))
    # Axes are rotation, fit versus score, batch, gene.
    return np.stack(blocks,axis=2),pd.DataFrame(log)


def weights(train,valid,descriptions,vectors):
    x,v = s.text_features(train,valid,descriptions)
    return dict(text=s.ridge_weights(x,v), frozen=rc.dense_weights(vectors,len(train)))


def products(x,y):
    return np.einsum("...g,...g->...",x,y)/x.shape[-1]


def training_moments(names, descriptions, vectors, treated, controls):
    """Return per-case loss terms. No outer validation data is accepted here."""
    if (set(names) != set(descriptions) or len(names) != len(vectors)
            or treated.shape[:2] != (len(names),len(s.BATCHES))
            or controls.shape != (2*REPEATS,2,*treated.shape[1:])):
        raise ValueError("Mismatched training-only arrays")
    records, folds = [], []
    for number,(fit,test) in enumerate(partitions(names),1):
        fit_names, test_names = [[names[i] for i in block] for block in (fit,test)]
        coefficients = weights(fit_names,test_names,descriptions,vectors[np.r_[fit,test]])
        # Centering treated profiles cancels their common within-batch control.
        center = treated[fit].mean(axis=0,dtype=np.float64)
        deviations = (treated[fit]-center).reshape(len(fit),-1)
        offsets = {k:(w @ deviations).reshape(len(test),*center.shape)
                   for k,w in coefficients.items()}
        squared = {k:products(v,v) for k,v in offsets.items()}
        held = treated[test].astype(float)
        terms = []
        for a,b in controls:
            m = center-a
            y = held-b
            base = [products(y,y), np.broadcast_to(products(m,m),y.shape[:2]), products(y,m)]
            for k in METHODS:
                d = offsets[k]
                base.extend((squared[k],products(y,d),products(m,d)))
            terms.append(np.stack(base,axis=-1))
        records.append(np.stack(terms))
        folds.append(dict(fold=number, fit_targets=len(fit), score_targets=len(test),
                          overlap=len(set(fit_names)&set(test_names)),
                          score_group_sha256=rc.fp.fingerprint(test_names)))
    terms = np.concatenate(records,axis=1)
    if not np.isfinite(terms).all():
        raise ValueError("Nonfinite calibration data")
    return terms,pd.DataFrame(folds)


def loss(terms, a, b=0., method="text"):
    """Mean case RMSE for a * mean + b * target-specific deviation."""
    j = 3 + 3*METHODS.index(method)
    yy,mm,ym = np.moveaxis(terms[...,:3],-1,0)
    dd,yd,md = np.moveaxis(terms[...,j:j+3],-1,0)
    mse = yy + a*a*mm - 2*a*ym + b*b*dd - 2*b*yd + 2*a*b*md
    return float(np.sqrt(np.maximum(mse,0)).mean())


def minimum(fn):
    """Include exact endpoints and prefer zero when the loss is flat."""
    result = minimize_scalar(fn, bounds=(0.,1.), method="bounded",options={"xatol":1e-9})
    if not result.success:
        raise ValueError("Coefficient fit failed")
    candidates = [(z,fn(z)) for z in (0.,1.,float(result.x))]
    best = min(v for _,v in candidates)
    return next(z for z,v in candidates if v <= best+1e-13)


def fit(terms):
    a = minimum(lambda z:loss(terms,z))
    return dict(mean=a, **{k:minimum(lambda z:loss(terms,a,z,k)) for k in METHODS})


def calibrate(names, descriptions, vectors, treated, controls):
    terms,folds = training_moments(names,descriptions,vectors,treated,controls)
    params = fit(terms)
    a = params["mean"]
    rows = [dict(model="no_change",mean_weight=0.,target_weight=0.,inner_rmse=loss(terms,0.)),
            dict(model="train_mean",mean_weight=1.,target_weight=0.,inner_rmse=loss(terms,1.)),
            dict(model="scaled_mean",mean_weight=a,target_weight=0.,inner_rmse=loss(terms,a))]
    for k in METHODS:
        rows.append(dict(model="scaled_"+k,mean_weight=a,target_weight=params[k],
                         inner_rmse=loss(terms,a,params[k],k)))
    by_split = pd.DataFrame([dict(split=i+1,**fit(terms[2*i:2*i+2])) for i in range(REPEATS)])
    return params,dict(coefficients=pd.DataFrame(rows),folds=folds,control_sensitivity=by_split)


def reassignment(truth, common, offset, permutations):
    """Test the final locked predictions by reassigning whole validation targets."""
    n = len(truth)
    if np.max(np.ptp(offset,axis=0)) <= 1e-14:
        return dict(advantage=0.,p_mc=1.,ties_or_better=len(permutations),status="no target variation")
    residual = truth-common
    mse = products(offset,offset)[:,None,:]+products(residual,residual)[None,:,:]
    mse -= 2*np.einsum("ibg,jbg->ijb",offset,residual,optimize=True)/truth.shape[-1]
    grid = np.sqrt(np.maximum(mse,0)).mean(axis=2)
    observed = grid.diagonal().mean()
    null = grid[np.arange(n),permutations].mean(axis=1)
    hits = int(np.sum(null<=observed+1e-14))
    return dict(advantage=float(null.mean()-observed),p_mc=(1+hits)/(1+len(null)),
                ties_or_better=hits,status="ok")

def validation(data, vectors, params, folder):
    if set(params) != {"mean",*METHODS} or not all(0 <= v <= 1 for v in params.values()):
        raise ValueError("Expected three locked shrinkage weights")
    panel = rc.Panel(data)
    w = weights(data.train,data.validation,data.descriptions,vectors)
    errors = dict(no_change=panel.zero,train_mean=np.sqrt(panel.base),
                  text_ridge=panel.errors(w["text"]), frozen_ridge=panel.errors(w["frozen"]))
    replay = rc.verify_replay(folder,data,errors)
    rng = np.random.default_rng(s.SEED)
    n = len(data.validation)
    permutations = np.stack([rng.permutation(n) for _ in range(s.DRAWS)])
    boot = rng.integers(0,n,(s.DRAWS,n))
    common = params["mean"]*panel.mean
    residual = panel.truth-common
    errors["scaled_mean"] = np.sqrt(products(residual,residual))
    assignment = []
    for k in METHODS:
        offset = params[k]*(panel.predict(w[k])-panel.mean)
        delta = residual-offset
        errors["scaled_"+k] = (np.sqrt(products(delta,delta)) if params[k] else
                               errors["scaled_mean"].copy())
        assignment.append(dict(model="scaled_"+k,**reassignment(panel.truth,common,offset,permutations)))
    scores = []
    batches = []
    for name,err in errors.items():
        scores.append(dict(model=name,rmse=err.mean(),gain_zero=(errors["no_change"]-err).mean(),
                           gain_scaled_mean=(errors["scaled_mean"]-err).mean()))
        for j,b in enumerate(s.BATCHES):
            batches.append(dict(model=name,batch=b,rmse=err[:,j].mean(),
                                gain_scaled_mean=(errors["scaled_mean"][:,j]-err[:,j]).mean()))
    contrasts = []
    for name,base in [("scaled_frozen","scaled_mean"),("scaled_frozen","no_change"),
                      ("scaled_frozen","scaled_text"),("scaled_text","scaled_mean"),
                      ("scaled_mean","no_change"),("scaled_frozen","frozen_ridge"),
                      ("scaled_text","text_ridge")]:
        gain = (errors[base]-errors[name]).mean(axis=1)
        avg,lo,hi = s.interval(gain,boot)
        tol = 1e-12
        contrasts.append(dict(model=name,comparator=base,gain=avg,lo=lo,hi=hi,
                              wins=int((gain>tol).sum()),ties=int((np.abs(gain)<=tol).sum()),
                              losses=int((gain < -tol).sum())))
    return dict(replay=replay,scores=pd.DataFrame(scores),contrasts=pd.DataFrame(contrasts),
                assignment=pd.DataFrame(assignment),batches=pd.DataFrame(batches))


def run(root,dest,environment=None,run_id=SOURCE):
    state,plan = s.locked_plan(root)
    folder,source = rc.source_run(root,run_id)
    if (source["checksum"] != state["studies"][s.STUDY]["checksum"]
            or source["hgnc_sha256"] != state["hgnc_sha256"]):
        raise ValueError("Study or HGNC digest changed since notebook 07")
    dest = Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    manifest = dict(study=s.STUDY,plan_sha256=s.PLAN_SHA,revision=s.REVISION,audit=s.AUDIT_ID,
                    source_run=folder.name,source_sha256=s.digest(folder/"manifest.json"),
                    input_checksum=source["checksum"],hgnc_sha256=source["hgnc_sha256"],
                    environment=environment,alpha=s.ALPHA,folds=FOLDS,fold_rule="calibration-v1",
                    control_splits=REPEATS,control_seed=SEED,evaluation_seed=s.SEED,draws=s.DRAWS,
                    primary="scaled_frozen versus scaled_mean",evaluated="validation")
    def checkpoint(stage):
        manifest["status"] = stage
        (dest/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    checkpoint("checking inputs")
    ctrl = {}
    print("Reading locked audit and cached 07 representations",folder.name,flush=True)
    data = s.load_inputs(root,state,plan,training_controls=ctrl.__setitem__)
    vectors = rc.read_cache(root,folder,source,data)
    if (set(data.train) != set(plan.loc[plan.role=="train","target"])
            or set(data.validation) != set(plan.loc[plan.role=="validation","target"])
            or set(data.train) & set(data.validation)):
        raise ValueError("Unexpected train or validation membership")
    rotations,sizes = inner_controls(ctrl,data.controls["split"][0])
    keep = np.array([g not in data.descriptions for g in data.genes])
    manifest.update(train=len(data.train),validation=len(data.validation),masked_panel=int(keep.sum()))
    checkpoint("calibrating")
    print("Fitting training-only weights with",FOLDS,"folds and",len(rotations),"control rotations",flush=True)
    params,tables = calibrate(data.train,{t:data.descriptions[t] for t in data.train},
                              vectors[:len(data.train)],data.treated["train"][...,keep],
                              rotations[...,keep])
    tables["control_sizes"] = sizes
    s.audit.write_tables(dest,tables)
    manifest["weights"] = params
    checkpoint("weights locked")
    print("Weights locked before validation",params,flush=True)
    tables.update(validation(data,vectors,params,folder))
    s.audit.write_tables(dest,tables)
    manifest["tables"] = {name:s.digest(dest/(name+".csv")) for name in tables}
    lines = ["08 | GSE152988 | training-only calibration, exploratory validation",
             "07 source " + folder.name,"Plan SHA-256 " + s.PLAN_SHA,
             f"{len(data.train)} training and {len(data.validation)} validation targets",
             "Positive gains favor the row model. Lower RMSE is better.",
             "The primary contrast is scaled_frozen versus scaled_mean.",
             "Inner fit errors are descriptive. Control rotations are dependent.",
             "No holdout or external outcomes were scored."]
    for name,table in tables.items():
        if name != "folds":
            lines.extend(["",name,table.to_string(index=False,float_format="%.10f")])
    (dest/"review.txt").write_text("\n".join(lines)+"\n",encoding="utf8")
    manifest["review_sha256"] = s.digest(dest/"review.txt")
    checkpoint("complete")
    return tables
