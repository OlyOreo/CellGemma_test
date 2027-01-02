"""Small numerical benchmark for 19 development conditions. NumPy is the only dependency."""
from pathlib import Path
import json
from zipfile import ZipFile
import numpy as np

VERSION = "cellgemma-dev19-v1"
LAYERS = (14,28,38,42)
KEYS = ("graph", "layer14","layer28","layer38","layer42")
BASES = ("zero","graph","layer14","layer28","layer38","layer42",
         "decoder4","residual","shifted_decoder4","shifted_residual")
CARDS = {f"{family}-{l}-p{int(reg*10)}": (family,l,reg)
         for family in ("decoder2","decoder4","residual","mix")
         for l in LAYERS for reg in (.5,1.,2.)}


def load(path):
    """Read the small project-specific cache without deserializing Python objects."""
    with ZipFile(path) as z:
        expected = {k+".npy" for k in (*KEYS,"moments","means","version")}
        if (set(z.namelist()) != expected or len(z.infolist()) != len(expected)
                or sum(i.file_size for i in z.infolist()) > 200000):
            raise ValueError("Invalid development cache")
    with np.load(path,allow_pickle=False) as f:
        if f["version"].item() != VERSION:
            raise ValueError("Unexpected version")
        data = {k:np.asarray(f[k],float) for k in (*KEYS,"moments","means")}
    for key, value in data.items():
        shape = {"moments":(76,76),"means":(76,)}.get(key,(19,19))
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError("Invalid array "+key)
        if key != "means" and (not np.allclose(value,value.T,atol=1e-9)
                               or np.linalg.eigvalsh(value).min() < -1e-6):
            raise ValueError("Invalid kernel "+key)
    return data


def split(f):
    if f not in range(4):
        raise ValueError("Unknown fold")
    return ([i for i in range(19) if i%4!=f], [i for i in range(19) if i%4==f],
            [f,(f+1)%4], [(f+2)%4,(f+3)%4])


def center(n):
    return np.eye(n)-np.ones((n,n))/n


def kernel_weights(kernel,t,q,penalty=1.):
    """Center on training features and renormalize before solving."""
    m = kernel[:,t].mean(axis=1)
    k = kernel-m[:,None]-m[None,:]+m[t].mean()
    length = np.sqrt(np.maximum(np.diag(k),0))
    d = np.outer(length,length)
    k = np.divide(k,d,out=np.zeros_like(k),where=d>1.e-12)
    a = k[np.ix_(t,t)]+penalty*np.eye(len(t))
    return np.linalg.solve(a,k[np.ix_(t,q)]).T @ center(len(t))


def design(data,f):
    t,q,fit,valid = split(f)
    eye = np.eye(76).reshape(4,19,76)
    left,right = center(len(t)) @ eye[fit][:,t]
    M = data["moments"]
    inner = lambda a,b: np.trace(a @ M @ b.T)
    scale = 2*inner(left,right)/(inner(left,left)+inner(right,right))
    if not 0 < scale <= 1+1e-9:
        raise ValueError("Missing donor agreement")
    source = (left+right)/2
    truth = center(len(q)) @ eye[valid][:,q]
    return t,q,source,truth,min(1.,scale)


def weights(data,f,model):
    t,q,x,_,_ = design(data,f)
    if model=="zero":
        return np.zeros((len(q),len(t)))
    if model in KEYS:
        return kernel_weights(data[model],t,q)
    shifted = model.startswith("shifted_")
    tag = model.removeprefix("shifted_")
    family,layer,reg = CARDS.get(tag,(tag,42,1.))
    w = kernel_weights(data[f"layer{layer}"],t,q,reg)
    g = kernel_weights(data["graph"],t,q)
    if family in ("decoder2","decoder4"):
        # Reduced-rank regression from descriptions into a training-only expression basis.
        # Z @ Z.T / genes has the same left singular vectors as Z. No gene matrix needed.
        C = x @ data["moments"] @ x.T
        u = np.linalg.eigh((C+C.T)/2)[1][:,-int(family[-1]):]
        result = w @ u @ u.T
    elif family=="residual":
        # First fit graph ridge. Predict its training residuals from the frozen kernel.
        smoother = kernel_weights(data["graph"],t,t)
        result = g + w @ (np.eye(len(t))-smoother)
    elif family=="mix":
        result = .5*(g+w)
    else:
        raise ValueError("Unknown readout")
    # Misalign the training outcome labels for the entire readout.
    if shifted:
        if family.startswith("decoder"):
            result = w @ np.roll(np.eye(len(t)),1,axis=0) @ u @ u.T
        else:
            result = np.roll(result,-1,axis=1)
    return result


def stats(data,f,readout,exclude=()):
    t,q,x,ys,scale = design(data,f)
    w = np.asarray(readout,float)
    if w.shape != (len(q),len(t)) or not np.isfinite(w).all():
        raise ValueError("Invalid readout")
    p = scale*center(len(q)) @ w @ x
    M = data["moments"]
    R = M-np.outer(data["means"],data["means"])
    values = []
    full_pred = p
    for donor,y in zip(split(f)[3],ys):
        keep = [j for j,i in enumerate(q) if (donor,i) not in exclude]
        n = len(keep)
        if n < 2:
            raise ValueError("Need two remaining labels per donor")
        p = center(n) @ full_pred[keep]
        y = center(n) @ y[keep]
        pp,yy,py = [float(np.trace(a @ M @ b.T)) for a,b in ((p,p),(y,y),(p,y))]
        row = dict(fold=f,donor=donor+1,n=n,scale=float(scale),pp=pp,yy=yy,py=py,
                   error=pp+yy-2*py)
        if pp>1e-25:
            grid = (p@R@y.T)/np.sqrt(np.outer(np.diag(p@R@p.T), np.diag(y@R@y.T)))
            diag = np.diag(grid)
            row.update(matched=float(diag.sum()),gap=float((n*diag.sum()-grid.sum())/(n-1)),
                       first=int((diag>np.where(np.eye(n,dtype=bool),-np.inf,grid).max(1)+1e-12).sum()))
        values.append(row)
    return values


def summarize(rows):
    total = lambda key: sum(r[key] for r in rows)
    pp,yy,py,n = (total(k) for k in ("pp","yy","py","n"))
    if not n or not yy>0:
        raise ValueError("Empty validation set")
    best = max(0.,py/pp) if pp>1e-25 else 0.
    gain = lambda e: 100*(1-np.sqrt(max(0.,e)/yy))
    out = dict(n=n,rmse=float(np.sqrt(total("error")/n)),gain_pct=float(gain(total("error"))),
               amplitude=float(np.sqrt(pp/yy)))
    if pp>1e-25:
        out.update(matched=total("matched")/n,gap=total("gap")/n,first=total("first"),
                   oracle_factor=best,oracle_gain_pct=float(gain(yy+best*best*pp-2*best*py)))
    return out


def evaluate(data,method,exclude=()):
    rows = []
    for f in range(4):
        w = weights(data,f,method) if isinstance(method,str) else method[f]
        rows.extend(stats(data,f,w,exclude))
    s = summarize(rows)
    s["min_omit_gain_pct"] = min(summarize([r for r in rows if r["donor"]!=i])["gain_pct"]
                                 for i in range(1,5))
    s["positive_folds"] = sum(summarize([r for r in rows if r["fold"]==i])["gain_pct"]>0
                              for i in range(4))
    return s,rows
