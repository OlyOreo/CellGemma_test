"""CPU comparison of training objectives on the 12 Notebook 26 development rotations."""
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from . import generalization_audit as audit

vs, dr, nr = audit.vs, audit.dr, audit.nr
HEADS = (*nr.BANDS, "unit42")
OBJECTIVES = ("pooled", "equal_donor", "cell_support", "worst_donor")
REG = nr.REG


def readouts(layers, train, query):
    """Return one matrix of centered prediction weights per fixed kernel."""
    t, v = list(train), list(query)
    if (len(set(t)) != len(t) or len(t)<2 or not v or set(t) & set(v)
            or len(set(v)) != len(v) or min(t+v)<0 or max(t+v)>=layers.shape[1]):
        raise ValueError("Require distinct fitting and query labels")
    centered = nr.rg.normalize(layers, t, "trace")
    kernels = np.stack([*[centered[s].mean(axis=0) for s in nr.BANDS.values()],
                        nr.rg.normalize(layers[-1], t, "unit")])
    return np.stack([nr.rg.ridge_row(kernels, np.array(t), j) for j in v], axis=1)


def inner_weights(layers):
    """For each query condition, omit it from the reference, kernel fit and centering."""
    n = layers.shape[1]
    w = np.zeros((len(HEADS), n, n))
    for j in range(n):
        other = np.flatnonzero(np.arange(n)!=j)
        w[:, j, other] = readouts(layers, other, [j])[:, 0]
    return w


def support(counts):
    """Effective support of a difference from the remaining training conditions."""
    counts = np.asarray(counts, float)
    if (counts.ndim!=3 or counts.shape[:2]!=(2,2) or counts.shape[2]<3
            or not np.isfinite(counts).all() or np.min(counts)<=0):
        raise ValueError("Two fitting donors with two positive captures each required")
    inv = (1/counts).sum(axis=1)
    return 4/(inv+(inv.sum(axis=1,keepdims=True)-inv)/(counts.shape[-1]-1)**2)


def moments(train, w):
    """Per-donor, per-condition quadratic loss terms from training measurements only."""
    donors, n, p = train.shape
    if donors != 2 or w.shape != (len(HEADS),n,n) or not np.isfinite(train).all():
        raise ValueError("Invalid training grid")
    if np.any(w.diagonal(axis1=1,axis2=2)) or not np.allclose(w.sum(axis=2),0,atol=1e-12):
        raise ValueError("Inner weights use query labels or an uncentered reference")
    target = nr.contrasts(train)
    q, b = [], []
    for d in (0,1):
        source = train[1-d]
        gram = source @ source.T/p
        cross = target[d] @ source.T/p
        q.append((w @ gram).transpose(1,0,2))
        b.append(np.einsum("ait,it->ia",w,cross))
    q = np.einsum("diat,bit->diab",np.array(q),w)
    return q, np.array(b), (target**2).mean(axis=-1)


def quadratic(Q, B):
    """Enumerate the faces of the five-head simplex, including the origin."""
    p = len(B)
    h = Q + REG*np.eye(p)
    best = np.zeros(p)
    value = 0.
    for mask in range(1,1 << p):
        ids = [i for i in range(p) if mask >> i & 1]
        u = h[np.ix_(ids,ids)]
        b = B[ids]
        x,d = np.linalg.solve(u,np.column_stack([b,np.ones(len(ids))])).T
        if x.sum()>1:
            x = x-d*((x.sum()-1)/d.sum())
        if x.min() < -1e-12:
            continue
        x = x.clip(min=0.)
        score = x @ u @ x - 2*b @ x
        if score < value:
            best[:] = 0.
            best[ids] = x
            value = score
    return best


def minimax(Q, B):
    """Solve the two-donor problem through its one-dimensional concave dual."""
    lo, hi = 0., 1.
    for step in range(55):
        w = (0.,1.)[step] if step<2 else (lo+hi)/2
        beta = quadratic(w*Q[0]+(1-w)*Q[1],w*B[0]+(1-w)*B[1])
        loss = np.array([beta @ q @ beta - 2*b @ beta for q,b in zip(Q,B,strict=True)])
        gap = loss.max() - (w*loss[0]+(1-w)*loss[1])
        if gap < 1e-12:
            return beta
        if loss[0] > loss[1]:
            lo = w
        else:
            hi = w
    raise ValueError("Nonzero minimax primal-dual gap")


def fit_objective(terms, precision, objective):
    """Constrained quadratic regression with the same heads and regularizer for every loss."""
    q, b, zero = terms
    if (objective not in OBJECTIVES or zero.shape!=precision.shape or np.any(zero<=0)
            or np.any(precision<=0) or any(not np.isfinite(x).all() for x in (*terms,precision))):
        raise ValueError("Invalid training objective or moments")
    # Balance relative error by donor or use inverse-variance weights.
    # A common unweighted trace sets the regularization scale within each fit.
    weights = np.ones_like(zero)
    if objective == "cell_support":
        weights = precision/precision.mean()
    elif objective in ("equal_donor","worst_donor"):
        weights = weights*zero.mean()/zero.mean(axis=1,keepdims=True)
    scale = np.trace(q.mean(axis=(0,1)))
    if scale <= 0:
        return np.zeros(q.shape[-1])
    Q = (q*weights[:,:,None,None]).mean(axis=1)/scale
    B = (b*weights[:,:,None]).mean(axis=1)/scale
    if objective == "worst_donor":
        return minimax(Q, B)
    return quadratic(Q.mean(axis=0), B.mean(axis=0))


def fit(train, counts, layers):
    """Only the two fitting donors and their training conditions reach the optimizer."""
    precision = support(counts)
    if train.shape[:2] != precision.shape or layers.shape != (42,train.shape[1],train.shape[1]):
        raise ValueError("Training inputs do not agree")
    w = inner_weights(layers)
    out = {}
    for shifted in (False, True):
        data = np.roll(train,1,axis=1) if shifted else train
        degree = np.roll(precision,1,axis=1) if shifted else precision
        terms = moments(data,w)
        for key in OBJECTIVES:
            out[key,shifted] = fit_objective(terms,degree,key)
            q,b,z = terms
            unit = fit_objective((q[:,:,-1:,-1:],b[:,:,-1:],z),degree,key)
            out["scale_"+key,shifted] = np.r_[np.zeros(len(HEADS)-1),unit]
    return out


def evaluate_split(y, counts, layers, split):
    """Score the fixed validation donor and conditions once coefficients have been fitted."""
    t, v = list(split.train), list(split.validation)
    d, donors = split.validation_donor, list(split.train_donors)
    if (len(donors)!=2 or len(set(donors+[d,split.test_donor]))!=4
            or (set(t)|set(v)) & set(split.test) or set(t)&set(v)):
        raise ValueError("Invalid or overlapping split")
    train = y[donors][:,t]
    coeff = fit(train,counts[donors][:,:,t],layers[:,t][:,:,t])
    w = readouts(layers,t,v)
    x = train-train.mean(axis=1,keepdims=True)
    den = np.square(x).sum()
    scale = np.clip(2*(x[0]*x[1]).sum()/den,0,1) if den>0 else 0.
    basis = w @ train.mean(axis=0)
    truth = y[d,v]-y[d,t].mean(axis=0)
    def mse(pred):
        return np.square(truth-pred).mean(axis=1)
    zero, fixed = mse(0.), mse(scale*basis[-1])
    rows, fits = [], []
    for name in (*OBJECTIVES,*["scale_"+k for k in OBJECTIVES]):
        errors = {}
        for shifted in (False,True):
            beta = coeff[name,shifted]
            errors["shifted" if shifted else "matched"] = mse(np.tensordot(beta,basis,axes=1))
            fits.append(dict(fold=split.fold,donor=d+1,objective=name,shifted=shifted,
                             fixed_scale=scale,unused=1-beta.sum(),**dict(zip(HEADS,beta,strict=True))))
        for j, k in enumerate(v):
            rows.append(dict(fold=split.fold,donor=d+1,condition_id=k,objective=name,
                             zero=zero[j],fixed=fixed[j],matched=errors["matched"][j],
                             shifted=errors["shifted"][j]))
    return rows, fits


def summarize(pairs):
    if (len(pairs)!=264 or pairs.duplicated(["objective",*audit.KEY]).any()
            or set(pairs.objective)!=set(OBJECTIVES) or not np.isfinite(
                pairs[["zero","matched","fixed","shifted"]]).all().all()):
        raise ValueError("Expected four complete comparable development grids")
    expected = {(s.fold, s.validation_donor+1, k) for s in dr.rotations() for k in s.validation}
    if (set(pairs[audit.KEY].itertuples(index=False,name=None)) != expected
            or (pairs[["zero","matched","fixed","shifted"]] < 0).any().any()
            or pairs.groupby(audit.KEY)[["zero","fixed"]].nunique().ne(1).any().any()):
        raise ValueError("Development pair identities or baselines differ")
    results, omissions, rotations, conditions = [], [], [], []
    def scores(g):
        return dict(n=len(g),rmse=np.sqrt(g.matched.mean()),
                    **{"vs_"+b+"_pct":audit.gain(g,b=b) for b in ("fixed","zero","shifted")})
    for name,g in pairs.groupby("objective",sort=False):
        if len(g)!=66 or not (g.groupby("condition_id").size()==3).all():
            raise ValueError("Expected three validators per condition")
        by_rot = []
        for (f,d),sub in g.groupby(["fold","donor"]):
            rec = dict(objective=name,fold=f,donor=d,**scores(sub))
            by_rot.append(rec)
            rotations.append(rec)
        drops = []
        for field in ("donor","fold","condition_id"):
            for k in sorted(g[field].unique()):
                rec = dict(objective=name,field=field,omitted=k,**scores(g[g[field]!=k]))
                omissions.append(rec)
                if field=="donor":
                    drops.append(rec)
        for k,sub in g.groupby("condition_id"):
            conditions.append(dict(objective=name,condition_id=k,**scores(sub)))
        results.append(dict(objective=name,**scores(g),
                            without_d3_pct=audit.gain(g[g.donor!=3],b="fixed"),
                            worst_donor_omission_pct=min(r["vs_fixed_pct"] for r in drops),
                            equal_rotation_pct=np.mean([r["vs_fixed_pct"] for r in by_rot]),
                            rotations_won=sum(int(min(r["vs_"+k+"_pct"] for k in
                                ("zero","fixed","shifted"))>0) for r in by_rot),
                            conditions_won=sum(int(audit.gain(x,b="fixed")>0)
                                               for _,x in g.groupby("condition_id"))))
    return dict(summary=pd.DataFrame(results),omissions=pd.DataFrame(omissions),
                rotations=pd.DataFrame(rotations),conditions=pd.DataFrame(conditions))


def run(folder,dest):
    folder, dest = Path(folder),Path(dest)
    snap, layer_file, meta = folder/audit.SNAPSHOT, folder/vs.LAYER_FILE, folder/"meta.tsv"
    blocks, coverage, labels, last = vs.inputs(snap,layer_file)
    counts = vs.support(meta,coverage,labels).reshape(4,2,-1)
    with ZipFile(layer_file) as z, np.load(io.BytesIO(z.read("description.npz")),allow_pickle=False) as a:
        layers = a["mean"].astype(float)
    if (layers.shape!=(42,22,22) or not np.isfinite(layers).all()
            or not np.allclose(layers,layers.transpose(0,2,1)) or not np.array_equal(layers[-1],last)):
        raise ValueError("Unexpected frozen layers")
    y = blocks.reshape(4,2,*blocks.shape[1:]).mean(axis=1)
    gram = vs.products(y)
    pairs, fits = [], []
    for split in dr.rotations():
        rows, weights = evaluate_split(y,counts,layers,split)
        # Separate CPU replay of the original frozen readout in Gram space.
        fixed, zero, _ = vs.predict(gram,last,split.train_donors,split.validation_donor,
                                    split.train,split.validation)
        for key, ref in (("fixed",fixed),("zero",zero)):
            np.testing.assert_allclose([r[key] for r in rows],np.tile(ref,2*len(OBJECTIVES)),
                                       rtol=1e-9,atol=1e-14)
        pairs.extend(rows)
        fits.extend(weights)
    df = pd.DataFrame(pairs)
    df["condition"] = df.condition_id.map(dict(enumerate(labels)))
    scale = df[df.objective.str.startswith("scale_")].copy()
    scale["objective"] = scale.objective.str.removeprefix("scale_")
    tables = dict(**summarize(df[df.objective.isin(OBJECTIVES)]),pairs=df,
                  coefficients=pd.DataFrame(fits))
    tables.update({"scale_"+k:v for k,v in summarize(scale).items()})
    for name in ("conditions", "scale_conditions"):
        tables[name]["condition"] = tables[name].condition_id.map(dict(enumerate(labels)))
    dest.mkdir(parents=True,exist_ok=False)
    for key,frame in tables.items():
        frame.to_csv(dest/(key+".csv"),index=False)
    manifest = dict(files={f.name:vs.q.checksum(f) for f in (snap,layer_file,meta)},
                    heads=list(HEADS), objectives=list(OBJECTIVES),regularization=REG,
                    outer_scored=False,backbone_updated=False,training_donors_per_split=2,
                    scale_only_exploratory=True, validation_pairs_per_method=66, rotations=12,
                    reference_vs_zero_pct=audit.gain(df[df.objective=="pooled"],a="fixed",b="zero"),
                    numpy=np.__version__,pandas=pd.__version__)
    (dest/"run.json").write_text(json.dumps(manifest,indent=2),encoding="utf8")
    return tables
