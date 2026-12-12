"""Public reference data only. Download into the caller's cache, one sample at a time."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import time
from urllib.parse import unquote

import numpy as np
import pandas as pd
import requests
from scipy import sparse, io

from .core import check_counts

GEO = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi"
AGES = ("https://raw.githubusercontent.com/LieberInstitute/spatialdACC/"
        "922537b6dce0951a27f70ea5fcf88f6fe48ff3a6/raw-data/sample_info/demographicInfo_Geo.csv")
DACC = ["Br2720", "Br6432", "Br6471", "Br6522", "Br2743", "Br3942", "Br6423",
        "Br8325", "Br8492", "Br8667"]
CONTROLS = {"GSM8851499": 30, "GSM8851503": 30, "GSM8851500": 60, "GSM8851504": 60}
SAMPLES = {
    "GSE205642": ["GSM6215859", "GSM6215860"],
    "GSE296731": [f"GSM{8975421+i}" for i in range(10)],
    "GSE292169": list(CONTROLS),
    "GSE253889": ["GSM8029856"],
    "GSE104276": ["GSE104276"],
}


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def get(url, path):
    """Atomic cache writes. Verify cached bytes against the first successful download."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = path.with_name(path.name + ".json")
    if path.exists() and stamp.exists():
        info = json.loads(stamp.read_text())
        if info["url"] == url and info["sha256"] == digest(path):
            return path
    tmp = path.with_name(path.name + ".part")
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=(15, 180)) as r:
                r.raise_for_status()
                with open(tmp, "wb") as out:
                    for chunk in r.iter_content(1024**2):
                        out.write(chunk)
            with tmp.open("rb") as f:
                head = f.read(100)
            if not head or b"<html" in head.lower() or b"<!doctype" in head.lower():
                raise IOError(f"Unexpected response for {path.name}")
            if path.suffix == ".gz" and not head.startswith(b"\x1f\x8b"):
                raise IOError(f"Expected gzip for {path.name}")
            os.replace(tmp, path)
            stamp.write_text(json.dumps({"url": url, "sha256": digest(path)}))
            return path
        except (OSError, requests.RequestException):
            tmp.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def supplement_url(code, filename):
    family = "series" if code.startswith("GSE") else "samples"
    return f"https://ftp.ncbi.nlm.nih.gov/geo/{family}/{code[:-3]}nnn/{code}/suppl/{filename}"


def tenx_files(code, folder):
    # GEO sample pages list actual filenames, including lab-specific prefixes.
    page = get(f"{GEO}?acc={code}&targ=self&form=text&view=full", folder / "record.soft")
    data = unquote(page.read_text(errors="replace"))
    names = re.findall(r"/suppl/([^/\s]+)", data)
    files = {}
    for suffix in ("matrix.mtx.gz", "features.tsv.gz", "barcodes.tsv.gz"):
        matches = {name for name in names if name.startswith(code + "_") and name.endswith(suffix)}
        if len(matches) != 1:
            raise ValueError(f"Check GEO record {code} for {suffix}: {matches}")
        name = matches.pop()
        files[suffix] = get(supplement_url(code, name), folder / name)
    return files, data


def read_mtx(files):
    genes = pd.read_csv(files["features.tsv.gz"], sep="\t", header=None, dtype=str)
    bars = pd.read_csv(files["barcodes.tsv.gz"], sep="\t", header=None, dtype=str)
    with gzip.open(files["matrix.mtx.gz"], "rb") as stream:
        x = io.mmread(stream).T.tocsr()
    if x.shape != (len(bars), len(genes)):
        raise ValueError("10x barcode or feature length mismatch")
    var = pd.DataFrame({"feature_id": genes[0].values}, index=genes[1].astype(str))
    var.index.name = None
    # The unfiltered 10x files can contain millions of empty droplets.
    nonempty = np.diff(x.indptr) > 0
    return x[nonempty], pd.DataFrame(index=bars[0].to_numpy()[nonempty]), var


def columns(table):
    return {re.sub("[^a-z0-9]", "", str(c).lower()): c for c in table}


def parse_forebrain(folder):
    code = "GSM8029856"

    def file(tail):
        name = code + "_" + tail
        return get(supplement_url(code, name), folder / name)
    cells = pd.read_csv(file("cell_metadata.csv.gz"))
    genes = pd.read_csv(file("all_genes.csv.gz"))
    with gzip.open(file("DGE.mtx.gz"), "rb") as f:
        x = io.mmread(f).tocsr()
    if x.shape == (len(genes), len(cells)):
        x = x.T.tocsr()
    if x.shape != (len(cells), len(genes)):
        raise ValueError("Parse matrix and metadata sizes disagree")
    fields = columns(genes)
    symbol = next((fields[k] for k in ("genename", "genesymbol", "symbol", "gene", "name")
                   if k in fields), None)
    if symbol is None:
        raise ValueError(f"Check gene symbol column in {fields}")
    genes.index = genes[symbol].fillna("").astype(str)
    cells.index = cells.index.astype(str)
    return x, cells, genes


def read_prenatal(folder):
    name = "GSE104276_all_pfc_2394_UMI_count_NOERCC.xls.gz"
    path = get(supplement_url("GSE104276", name), folder / name)
    with gzip.open(path, "rb") as f:
        header = f.read(8)
        f.seek(0)
        if header.startswith((b"PK", b"\xd0\xcf")):
            df = pd.read_excel(f, index_col=0)
        else:
            df = pd.read_csv(f, sep="\t", index_col=0)
    if len(df.columns) != 2394:
        raise ValueError("Check prenatal counts and gene annotation columns against GEO")
    return sparse.csr_matrix(df.to_numpy(dtype=float).T), pd.DataFrame(index=df.columns), \
        pd.DataFrame(index=df.index.astype(str))


def load(study, code, cache):
    """Return AnnData with unchanged counts plus explicit sample metadata."""
    import anndata as ad
    if code not in SAMPLES[study]:
        raise ValueError("Sample is outside the public baseline manifest")
    folder = Path(cache) / study / code
    meta = dict(study=study, source="adult", sample=code, unit=code, batch="", stage="adult",
                day=np.nan, age_years=np.nan, protocol="snRNA-seq")
    if study in {"GSE205642", "GSE296731"}:
        files, data = tenx_files(code, folder)
        x, obs, var = read_mtx(files)
        if study == "GSE296731":
            donor = DACC[SAMPLES[study].index(code)]
            if donor not in data:
                raise ValueError(f"Donor mismatch for {code}")
            ages = pd.read_csv(get(AGES, folder.parent / "ages.csv")).set_index("brnum")
            meta.update(unit=donor, age_years=float(ages.loc[donor, "age"]), region="dACC")
        else:
            age = re.search(r"characteristics_ch1\s*=\s*age:\s*([\d.]+)", data, re.I)
            meta.update(age_years=float(age[1]) if age else np.nan, region="OFC")
    elif study == "GSE292169":
        import scanpy as sc
        day = CONTROLS[code]
        rep = 1 if code in {"GSM8851499", "GSM8851500"} else 2
        name = f"{code}_hDCHS1_D{day}_CTRL{rep}_filtered_feature_bc_matrix.h5"
        if day == 30:
            page = get(f"{GEO}?acc={code}&targ=self&form=text&view=full", folder / "record.soft")
            names = re.findall(r"/suppl/([^/\s]+\.h5)", unquote(page.read_text()))
            name, = [f for f in names if f.startswith(code + "_")]
        a = sc.read_10x_h5(get(supplement_url(code, name), folder / name))
        x, obs, var = a.X, a.obs.copy(), a.var.copy()
        meta.update(source="organoid", unit="409-B2", day=day, stage="", protocol="10x cerebral",
                    batch="2" if day == 60 else "")
    elif study == "GSE253889":
        x, obs, var = parse_forebrain(folder)
        meta.update(source="organoid", unit="IMR90", stage="", sample="", protocol="Parse")
    else:
        x, obs, var = read_prenatal(folder)
        meta.update(source="prenatal", stage="prenatal", sample="", unit="", protocol="scRNA-seq")
        name = "GSE104276_readme_sample_barcode.xlsx"
        get(supplement_url(code, name), folder / name)
    # Keep the lab's fields alongside our fields. Never assign a donor by barcode guesswork.
    obs = obs.add_prefix("original_")
    var.columns = var.columns.astype(str)
    obs.columns = obs.columns.astype(str)
    obs.index = pd.Index([f"{code}:{b}" for b in obs.index], name="cell_id")
    for field, value in meta.items():
        obs[field] = value
    obs["cell_type"] = "unassigned"
    var.index = pd.Index(var.index.astype(str).str.strip().str.upper(), name=None)
    var.index.name = None
    a = ad.AnnData(X=check_counts(x), obs=obs, var=var)
    a.var_names_make_unique()
    a.uns["accession"] = code
    return a
