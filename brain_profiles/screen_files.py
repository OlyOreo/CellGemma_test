"""Transfer and alignment guards for the public UCSC TF screen export."""
import gzip
import hashlib
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd
import requests
from scipy import sparse
from contextlib import contextmanager
from urllib3.exceptions import HTTPError

from . import donor_audit as da

# Size and ten-character MD5 prefixes published in the UCSC dataset.json.
FILES = {"barcodes.tsv.gz": (761707, "085a6e3b3f"), "features.tsv.gz": (98597, "cf016b8cf3"),
         "matrix.mtx.gz": (1611363322, "86a68e8d85")}
BASE = da.URL.rsplit("/", 1)[0] + "/"


@contextmanager
def progress(desc, total, initial=0):
    done, last = initial, time.monotonic()
    def update(n):
        nonlocal done, last
        done += n
        if time.monotonic()-last >= 15 or done == total:
            print(f"{desc} {done/total:.1%}", flush=True)
            last = time.monotonic()
    print(f"{desc} {initial/total:.1%}", flush=True)
    yield update


def verify(path, spec):
    size, prefix = spec
    if path.stat().st_size != size:
        raise ValueError(f"Unexpected byte length for {path.name}")
    md5, sha = hashlib.md5(usedforsecurity=False), hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            md5.update(block)
            sha.update(block)
    if not md5.hexdigest().startswith(prefix):
        raise ValueError(f"UCSC version mismatch for {path.name}")
    return sha.hexdigest()


def fetch(folder, name, attempts=3, *, source=None):
    """Keep interrupted transfers. Never append a full response or an unrelated range."""
    path = Path(folder) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    base, specs = (BASE, FILES) if source is None else source
    spec = specs[name]
    size = spec[0]
    temp = path.with_name(name+".part")
    if path.is_file():
        verify(path, spec)
        return path
    for attempt in range(attempts):
        start = temp.stat().st_size if temp.is_file() else 0
        if start >= size:
            break
        headers = {"Accept-Encoding": "identity"}
        if start:
            headers["Range"] = f"bytes={start}-"
        try:
            with requests.get(base+name, stream=True, timeout=(20, 120), headers=headers) as r:
                if r.status_code in (429, 503):
                    raise RuntimeError(f"UCSC rate limit or outage. Keep {temp.name} and retry later.")
                r.raise_for_status()
                if r.status_code == 206:
                    expected = f"bytes {start}-{size-1}/{size}"
                    if r.headers.get("Content-Range") != expected:
                        raise ValueError("Bad partial response. Existing bytes preserved.")
                elif r.status_code == 200:
                    start = 0
                else:
                    raise ValueError("Unexpected response")
                if int(r.headers.get("Content-Length", size-start)) != size-start:
                    raise ValueError("UCSC file size changed")
                with progress(name, size, start) as update:
                    with temp.open("ab" if start else "wb") as out:
                        for part in r.raw.stream(2**20, decode_content=False):
                            if out.tell()+len(part) > size:
                                raise ValueError("Unexpected bytes in response")
                            out.write(part)
                            update(len(part))
            if temp.stat().st_size == size:
                break
        except (requests.RequestException, OSError, HTTPError) as exc:
            if attempt+1 == attempts:
                raise RuntimeError(f"Retry later with {temp.name} in place") from exc
        time.sleep(2**attempt)
    fingerprint = verify(temp, spec)
    temp.replace(path)
    print(name, "SHA-256", fingerprint)
    return path


def axes(path, raw, excluded):
    """Map by exact cell IDs. Remove direct study labels from every score."""
    read = lambda name: pd.read_csv(Path(path)/name, sep="\t", header=None, dtype=str,
                                    keep_default_na=False)
    bc, genes = read("barcodes.tsv.gz"), read("features.tsv.gz")
    if bc.shape[1] != 1 or genes.shape[1] not in (1, 2, 3):
        raise ValueError("Unexpected barcode or feature schema")
    ids = pd.Index(bc[0])
    if (not ids.is_unique or not raw.cellId.is_unique or len(ids) != len(raw)
            or (ids == "").any() or not ids.isin(raw.cellId).all()):
        raise ValueError("Barcode mismatch. Refusing positional alignment.")
    symbols = genes[1 if genes.shape[1] > 1 else 0].str.strip().str.upper()
    if not (set(excluded) & set(symbols)):
        raise ValueError("No study symbols recognized. Verify feature annotations.")
    score = symbols.ne("") & ~symbols.duplicated(keep=False) & ~symbols.isin(excluded)
    return ids, score.to_numpy(), len(set(excluded) & set(symbols))


def read_matrix(path, n_genes, selected, chunksize=1500000):
    """Read feature x cell Matrix Market triplets, retaining only selected cells."""
    selected = np.asarray(selected, bool)
    if not selected.any():
        raise ValueError("No selected cells")
    remap = np.cumsum(selected, dtype=np.int32)-1
    rows, cols, data = [], [], []
    seen = 0
    with gzip.open(path, "rb") as f:
        if not re.fullmatch(rb"%%matrixmarket matrix coordinate (integer|real) general",
                            f.readline().strip().lower()):
            raise ValueError("Unsupported Matrix Market header")
        line = f.readline()
        while line.startswith(b"%"):
            line = f.readline()
        g, n, nnz = map(int, line.split())
        if (g, n) != (n_genes, len(selected)):
            raise ValueError("Matrix dimensions do not match both axes")
        with progress("Checking matrix", nnz) as update:
            for block in pd.read_csv(f, sep=r"\s+", header=None, engine="c", chunksize=chunksize,
                                     dtype={0:"int32", 1:"int32", 2:"float64"}):
                if block.shape[1] != 3:
                    raise ValueError("Invalid triplets")
                i, j, v = (block[k].to_numpy() for k in range(3))
                if (i.min()<1 or i.max()>g or j.min()<1 or j.max()>n or v.min()<0
                        or not np.isfinite(v).all()):
                    raise ValueError("Invalid coordinates or negative/nonfinite values")
                take = selected[j-1] & (v > 0)
                if take.any():
                    rows.append(remap[j[take]-1])
                    cols.append(i[take]-1)
                    data.append(v[take])
                seen += len(block)
                update(len(block))
    if seen != nnz or not data:
        raise ValueError("Truncated matrix or no usable entries")
    x = sparse.csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(int(selected.sum()), n_genes))
    if x.nnz != sum(map(len, data)) or np.any(np.diff(x.indptr) == 0):
        raise ValueError("Repeated coordinates or empty selected cells")
    return x


def normalized(x, meta):
    """Recognize raw counts, constant-sum normalization or its natural log1p form."""
    detected = np.diff(x.indptr)
    expected = meta[["Expressed Genes", "n_genes_by_counts"]].astype(float)
    matches = [k for k in expected if np.array_equal(detected, expected[k].to_numpy())]
    if not matches:
        raise ValueError("Detected feature counts disagree with metadata. Review matrix provenance.")
    depth = np.asarray(x.sum(axis=1)).ravel()
    if np.all(x.data == np.floor(x.data)):
        mode = "integer counts"
    elif np.allclose(depth, np.median(depth), rtol=.002):
        mode = "constant-sum linear"
    elif x.data.max() < 25:
        linear = x.copy()
        linear.data = np.expm1(linear.data)
        sums = np.asarray(linear.sum(axis=1)).ravel()
        if not np.allclose(sums, np.median(sums), rtol=.002):
            raise ValueError("Unverified transformation. No scores produced.")
        x, depth, mode = linear, sums, "log1p constant-sum"
    else:
        raise ValueError("Unverified expression units")
    result = x.multiply((10000./depth)[:, None]).tocsr()
    result.data = np.log1p(result.data)
    return result, dict(units=mode, matched_fields=matches, selected_cells=x.shape[0])
