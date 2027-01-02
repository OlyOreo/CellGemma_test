"""Archive verification and CPU replay for Notebooks 31 to 35."""
from pathlib import Path
import json
from zipfile import ZipFile
from io import BytesIO

import numpy as np
import pandas as pd

from . import dev19 as dev, lineage_prediction as lp, lineage_replication as lr
from . import validation_sensitivity as vs, unseen_condition as u

GPU = "CellGemma_32_report.zip"


def prepare(folder,cache):
    """Build a portable NumPy-only cache from checked public development inputs."""
    folder, cache = Path(folder),Path(cache)
    blocks,_,labels,_ = vs.inputs(folder/lr.SNAPSHOT,folder/vs.LAYER_FILE)
    x,train,_ = lp.design(blocks,labels)
    with np.load(folder/lr.SNAPSHOT,allow_pickle=False) as a:
        K = u.describe(labels,dict(zip(labels,a["docs"].tolist(),strict=True)))
    with ZipFile(folder/vs.LAYER_FILE) as z:
        with np.load(BytesIO(z.read("description.npz")),allow_pickle=False) as a:
            kernels = a["mean"].astype(float)
    X = x.reshape(76,-1)
    data = dict(graph=K[np.ix_(train,train)], means=X.mean(axis=1),moments=X@X.T/X.shape[1])
    for layer in dev.LAYERS:
        data[f"layer{layer}"] = kernels[layer-1][np.ix_(train,train)]
    cache.parent.mkdir(parents=True,exist_ok=True)
    with cache.open("xb") as h:
        np.savez_compressed(h,version=dev.VERSION,**data)
    return dev.load(cache),[labels[i] for i in train]


def gpu_report(path,data,labels):
    path = Path(path)
    if path.stat().st_size > 500000:
        raise ValueError("Oversize report")
    with ZipFile(path) as z:
        if z.namelist()!=["weights.json"] or z.infolist()[0].file_size>400000:
            raise ValueError("Expected one readout file")
        obj = json.loads(z.read("weights.json"))
    s,rows = obj["settings"],obj["records"]
    wanted = dict(experiment="development-32-v1",snapshot=lr.ORIGINAL,revision=vs.q.REVISION,
                  labels=labels,seed=2301,steps=64,lr=1e-4,dropout=.10,lineage_loaded=False,
                  outer_scored=False)
    if (any(s.get(k)!=v for k,v in wanted.items()) or set(labels)&set(lr.TARGETS)
            or len(set(labels))!=19 or s["versions"]["transformers"]!="5.27.1"
            or s["versions"]["bitsandbytes"]!="0.49.2"):
        raise ValueError("Wrong development run")
    if (set(s["files"])!=set(vs.q.PINNED)|set(vs.q.SHARDS)
            or any(s["files"][k]!=v for k,v in vs.q.PINNED.items())):
        raise ValueError("Unexpected model files")
    vs.diag.verify_snapshot_hashes(s["files"])
    req = {f"{i}.{k}_proj" for i in range(38,42) for k in ("q","o")}
    if not req <= set(s["projections"]) <= req|{f"{i}.v_proj" for i in range(38,42)}:
        raise ValueError("Unexpected attention projections")
    grid = [(i,m,b) for i in range(4) for m in ("small","wide") for b in (False,True)]
    if [(r["fold"],r["mode"],r["shifted"]) for r in rows]!=grid:
        raise ValueError("Incomplete fit grid")
    out = {name:{} for name in ("nf4","small","wide","shifted_small","shifted_wide")}
    for r in rows:
        f = r["fold"]
        t,q,donors,_ = dev.split(f)
        if (type(r["shifted"]) is not bool or (r["train"],r["query"],r["donors"])!=(t,q,donors)
                or not np.isclose(r["scale"],dev.design(data,f)[4],rtol=2.e-5,atol=1.e-7)
                or (r["mode"]=="small" and r["parameters"]!=13312)
                or (r["mode"]=="wide" and r["parameters"]<=13312)):
            raise ValueError("Different split or training plan")
        a = np.array([r["initial"],r["final"],r["replay_error"],r["peak_gib"]])
        if not np.isfinite(a).all() or a.min()<0 or r["replay_error"]>1.e-4:
            raise ValueError("Invalid training diagnostics")
        for key in ("frozen","weights"):
            w = np.asarray(r[key],float)
            if (w.shape!=(len(q),len(t)) or not np.isfinite(w).all() or np.abs(w).max()>1.001
                    or not np.allclose(w.sum(axis=1),0,atol=1.e-5)):
                raise ValueError("Invalid readout")
            if key=="frozen":
                if f in out["nf4"] and not np.array_equal(w,out["nf4"][f]):
                    raise ValueError("Frozen control changed")
                out["nf4"][f]=w
            else:
                out[("shifted_" if r["shifted"] else "")+r["mode"]][f]=w
    return out,pd.DataFrame(rows).drop(columns=["weights","frozen"]),s


def run(folder,dest,report=None):
    dest = Path(dest)
    dest.mkdir(parents=True,exist_ok=False)
    data,labels = prepare(folder,dest/"dev19.npz")
    methods = {name:name for name in dev.BASES}
    manifest = dict(snapshot=lr.ORIGINAL,layers=vs.LAYER_SHA,training_labels=labels,
                    original_outer_protocol_run=False,lineage_scored=False,experiment=dev.VERSION,
                    cache_sha256=vs.q.checksum(dest/"dev19.npz"),gpu_sha256=None)
    if report is not None:
        extra,training,meta = gpu_report(report,data,labels)
        methods.update(extra)
        manifest.update(gpu_sha256=vs.q.checksum(Path(report)),device=meta["device"],
                        projections=meta["projections"],seed=meta["seed"])
        training.to_csv(dest/"training.csv",index=False)
    with np.load(Path(folder)/lr.SNAPSHOT,allow_pickle=False) as snapshot:
        original = snapshot["labels"].tolist()
    exclude = {(s.test_donor,labels.index(original[i])) for s in vs.q.splits()
               for i in s.test if original[i] in labels}
    manifest["overlap_with_prior_test_assignments"] = sum((d,i) in exclude for f in range(4)
        for d in dev.split(f)[3] for i in dev.split(f)[1])
    manifest["scope"] = "Repeated development data. No independent evaluation."
    scores,details,filtered = [],[],[]
    for name,model in methods.items():
        s,rows = dev.evaluate(data,model)
        scores.append(dict(model=name,**s))
        alt,_ = dev.evaluate(data,model,exclude=exclude)
        filtered.append(dict(model=name,**alt))
        details.extend(dict(model=name,**row) for row in rows)
    frame = pd.DataFrame(scores).set_index("model")
    for baseline in ("graph","layer42","small","nf4"):
        if baseline in frame.index:
            frame[f"gain_vs_{baseline}_pct"] = 100*(1-frame.rmse/frame.loc[baseline,"rmse"])
    frame.to_csv(dest/"summary.csv")
    pd.DataFrame(filtered).to_csv(dest/"without_prior_assignments.csv",index=False)
    pd.DataFrame(details).to_csv(dest/"donor_folds.csv",index=False)
    (dest/"manifest.json").write_text(json.dumps(manifest,allow_nan=False,indent=2),encoding="utf8")
    return frame


def review(dest):
    """Development screen only. This function cannot launch or evaluate another cohort."""
    dest = Path(dest)
    s = pd.read_csv(dest/"summary.csv",index_col="model")
    alt = pd.read_csv(dest/"without_prior_assignments.csv",index_col="model")
    if set(s.index)!=set(alt.index) or not (s.n.eq(38).all() and alt.n.eq(27).all()):
        raise ValueError("Different evaluation design")
    compare = {"decoder4":["zero","graph","layer42","shifted_decoder4"],
               "residual":["zero","graph","layer42","shifted_residual"]}
    if "wide" in s.index:
        compare["wide"] = ["zero","graph","layer42","nf4","small","shifted_wide"]
    decision = []
    for name,refs in compare.items():
        checks = dict(beats_references=bool(s.loc[name,"rmse"]<s.loc[refs,"rmse"].min()),
                      positive_after_omission=bool(s.loc[name,"min_omit_gain_pct"]>0),
                      at_least_three_positive_folds=bool(s.loc[name,"positive_folds"]>=3),
                      beats_references_filtered=bool(alt.loc[name,"rmse"]<alt.loc[refs,"rmse"].min()))
        decision.append(dict(model=name,**checks,eligible_for_independent_study=all(checks.values())))
    result = pd.DataFrame(decision)
    return result


def plot_comparison(dest):
    """Fold and donor views of exactly the same validation errors."""
    import matplotlib.pyplot as plt
    data = pd.read_csv(Path(dest)/"donor_folds.csv")
    if "wide" not in set(data.model):
        raise ValueError("Notebook 32 readouts are required")
    fig,axes = plt.subplots(1,2,figsize=(11.3,5.1),sharex=True)
    fig.subplots_adjust(left=.114,right=.96,top=.695,bottom=.23,wspace=.32)
    ink = "#16334a"
    fig.text(.032,.905,"The wider adapter improved every fold, but missed one donor",
             fontsize=16,weight="bold",color=ink)
    fig.text(.032,.827,"Each point shows the percentage reduction in RMSE relative to the named comparison.",
             fontsize=10,color=ink)
    for ax,key,title in zip(axes,["fold","donor"],["Grouped by fold","Grouped by validation donor"]):
        errors = data.groupby([key,"model"]).error.sum().unstack()
        ax.axvline(0,c=ink,lw=1)
        ax.set_axisbelow(True)
        ax.grid(axis="x",color="#e1e9ed",lw=.8)
        for off,base,color,marker,label in [(-.17,"small","#0a7778","o","Small adapter"),
                                            (0,"nf4","#4061a7","s","Frozen NF4"),
                                            (.17,"shifted_wide","#b15924","D","Shifted wide adapter")]:
            values = 100*(1-np.sqrt(errors.wide/errors[base]))
            ax.scatter(values,np.arange(4)+off,color=color,s=43,label=label,marker=marker,zorder=3)
        ax.set_title(title,loc="left",fontsize=11,color=ink,weight="bold",pad=12)
        ax.set_yticks(range(4),[f"{key.title()} {i}" for i in errors.index])
        ax.set_ylim(3.45,-.45)
        ax.set_xticks([-.02,-.01,0,.01,.02,.03,.04])
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=ink,length=0,pad=6,labelsize=9)
    axes[0].legend(frameon=False,ncol=3,bbox_to_anchor=(.01,.105),loc="lower left",
                   bbox_transform=fig.transFigure,labelcolor=ink)
    fig.text(.032,.056,"Positive favors the wider adapter. Both panels regroup the same 38 development rows.",
             fontsize=9,color=ink)
    return fig
