"""Public CROP-seq lane metadata and a training-only expression alignment audit."""
from pathlib import Path
import re

import numpy as np
import pandas as pd
import requests
from scipy import sparse

from . import supervised as s
from .data import digest, get
from .independent import EXTERNAL

LANES = {
    s.STUDY: ("GSM4632022", "GSM4632023", "GSM4632025", "GSM4632026"),
    EXTERNAL: ("GSM3543622", "GSM3543623"),
}
SAMPLE = 64
PREFIX = "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM4632nnn"


def metadata():
    return pd.DataFrame([
        dict(study=study, lane=str(i), accession=acc, day=10 if study == s.STUDY else 7,
             unit="10x capture lane", donor_independence="unverified",
             source="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=" + acc)
        for study, records in LANES.items() for i, acc in enumerate(records, 1)])


def _barcode(name):
    # Allow a prefix and AnnData's uniqueness suffix. Never break an ambiguous tie.
    hits = re.findall(r"(?<![ACGT])[ACGT]{16}(?![ACGT])", str(name).upper())
    return hits[0] if len(hits) == 1 else None


def _unique(names):
    ix = pd.Index([_barcode(n) for n in names])
    duplicate = ix.duplicated(keep=False)
    return {v: i for i, v in enumerate(ix) if v and not duplicate[i]}


def compare(matrix, names, x, genes, seed):
    """Compare only the selected barcodes in a Cell Ranger v3 matrix, in symbol order."""
    raw = _unique(matrix["barcodes"].asstr()[:])
    local = _unique(names)
    shared = sorted(set(raw) & set(local))
    symbols = pd.Index([str(v).strip().upper() for v in matrix["features/name"].asstr()[:]])
    unique = ~symbols.duplicated(keep=False)
    positions = pd.Series(np.flatnonzero(unique), index=symbols[unique]).reindex(genes)
    good = positions.notna().to_numpy()
    cols = positions.dropna().astype(int).to_numpy()
    out = dict(eligible=len(names), matched=len(shared), genes=len(cols), checked=0, exact=0)
    if not shared or len(cols) < .95 * len(genes):
        return dict(out, status="insufficient alignment")
    sample = np.random.default_rng(seed).choice(shared, min(len(shared), SAMPLE), replace=False)
    ptr = matrix["indptr"][:]
    for code in sorted(sample, key=raw.get):
        i = raw[code]
        a, b = int(ptr[i]), int(ptr[i+1])
        original = sparse.csr_matrix((matrix["data"][a:b], matrix["indices"][a:b], [0, b-a]),
                                     shape=(1, len(symbols))).toarray()[0, cols]
        observed = x[local[code]].toarray()[0, good]
        if original.sum() == 0 or observed.sum() == 0:
            continue
        out["checked"] += 1
        out["exact"] += int(np.array_equal(original, observed))
    if out["exact"] < out["checked"]:
        status = "count mismatch"
    elif out["checked"] < min(SAMPLE, len(names)) or len(shared) < .95 * len(names):
        status = "partial alignment"
    else:
        status = "sample matched"
    return dict(out, status=status)


def check(cache, x, rows, ids, genes, enabled):
    result = []
    for number, acc in enumerate(LANES[s.STUDY], 1):
        lane = str(number)
        idx = np.sort(np.concatenate([v for (b, _), v in rows.items() if b == lane]))
        filename = f"{acc}_CRISPRi_filtered_feature_bc_matrix_lib{lane}.h5"
        url = f"{PREFIX}/{acc}/suppl/{filename}"
        row = dict(lane=lane, accession=acc, eligible=len(idx), status="skipped", url=url)
        if enabled:
            import h5py
            print("Checking training barcodes", acc, flush=True)
            try:
                path = get(url, Path(cache) / "geo10" / filename)
                row["sha256"] = digest(path)
                with h5py.File(path, "r") as handle:
                    row.update(compare(handle["matrix"], np.asarray(ids)[idx], x[idx],
                                       genes, 3100 + number))
            except (requests.RequestException, OSError, KeyError, ValueError) as exc:
                row["status"] = "unverified " + type(exc).__name__
                print(acc, row["status"], str(exc)[:160], flush=True)
        result.append(row)
    return pd.DataFrame(result)
