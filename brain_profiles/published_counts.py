"""Read Tian et al. Supplementary Table 5 as aggregate counts only."""
from collections import Counter
import csv
import io
from pathlib import Path
import re
import zipfile

import pandas as pd
import requests

from .data import get, digest

SOURCES = (
    ("pmc.xlsx", "https://pmc.ncbi.nlm.nih.gov/articles/instance/8254803/bin/"
     "NIHMS1710973-supplement-Supplemental_Table_5.xlsx"),
    ("journal.csv", "https://static-content.springer.com/esm/art%3A10.1038%2Fs41593-021-00862-0/"
     "MediaObjects/41593_2021_862_MOESM7_ESM.csv"),
)


def _rows(path):
    path = Path(path)
    if zipfile.is_zipfile(path):
        import openpyxl
        with path.open("rb") as stream:
            book = openpyxl.load_workbook(stream, read_only=True, data_only=True)
            try:
                sheet = book.worksheets[0]  # First tab is CRISPRi per the paper.
                if "crispr a" in sheet.title.lower() or "crispra" in sheet.title.lower():
                    raise ValueError("wrong arm")
                return list(sheet.values)
            finally:
                book.close()
    text = path.read_text(encoding="utf-8-sig")
    if "<html" in text[:2048].lower() or "<!doctype" in text[:2048].lower():
        raise ValueError("not a count file")
    return list(csv.reader(io.StringIO(text), delimiter="\t" if text.count("\t") > text.count(",") else ","))


def _count(value):
    v = str(value).strip()
    if re.fullmatch(r"\d+(?:\.0+)?", v):
        return int(v.split(".")[0])
    return None


def parse(rows, known):
    """Identify a single count column by its header and exact label overlap.

    Unlabelled numeric columns are accepted only if unique. Never select a column
    by how well its count values agree with the expected measurements.
    """
    data = pd.DataFrame(rows).fillna("").astype(str).apply(lambda c: c.str.strip())
    if data.empty:
        raise ValueError("empty supplement")
    minimum = max(3, len(known)//2)
    candidates = []
    for i in data:
        match = data[i].str.upper().isin(known)
        if data.loc[match, i].str.upper().nunique() < minimum:
            continue
        start = int(match.idxmax())
        for j in data:
            if i == j:
                continue
            first = start
            # Include source-only IDs above the first overlap as well.
            while first and data.at[first-1, i] and _count(data.at[first-1, j]) is not None:
                first -= 1
            header = " ".join(data[j].iloc[:first]).lower()
            if re.search(r"\b(index|rank)\b", header):
                continue
            if "crispra" in header.replace(" ", "") or re.search(r"\b(percent|fraction|ratio)\b", header):
                continue
            if not data.loc[match, j].map(_count).notna().all():
                continue
            weight = int(bool(re.search(r"cell|count|frequency", header)))
            weight += 2*int("crispri" in header.replace(" ", ""))
            candidates.append((weight, i, j, first))
    best = max((c[0] for c in candidates), default=-1)
    selected = [c for c in candidates if c[0] == best]
    if len(selected) != 1:
        raise ValueError("ambiguous or unmatched Table 5 layout")
    _, i, j, start = selected[0]
    counts, total = {}, None
    for key, v in data[[i, j]].iloc[start:].itertuples(index=False, name=None):
        key = key.upper()
        if not key and not v:
            continue
        if key in {"TOTAL", "GRAND TOTAL", "SUM"}:
            total = _count(v)
            continue
        count = _count(v)
        if not key or count is None or key in counts:
            raise ValueError("duplicate or incomplete Table 5 rows")
        counts[key] = count
    if total is not None and total != sum(counts.values()):
        raise ValueError("inconsistent Table 5 total")
    if not best and list(counts.values()) in (list(range(len(counts))), list(range(1, len(counts)+1))):
        raise ValueError("unlabelled index column")
    return counts


def summarize(counts, known):
    shared = set(counts) & set(known)
    return dict(status="aggregate comparison only", published_ids=len(counts),
                published_only=len(set(counts)-shared), observed_only=len(set(known)-shared),
                observed_ids=len(known), shared_ids=len(shared),
                published_cells=sum(counts.values()), observed_cells=sum(known.values()),
                shared_exact=sum(counts[k] == known[k] for k in shared),
                shared_lower=sum(known[k] < counts[k] for k in shared),
                shared_higher=sum(known[k] > counts[k] for k in shared),
                shared_abs_difference=sum(abs(known[k]-counts[k]) for k in shared))


def compare(cache, guide_ids, local=None):
    known = Counter(v.strip().upper() for v in guide_ids if v.strip() and ";" not in v)
    log = []
    options = [(Path(local).name, None)] if local else SOURCES
    for name, url in options:
        info = dict(source=url or "local Table 5")
        try:
            path = Path(local) if not url else get(url, Path(cache) / "table5" / name)
            info["sha256"] = digest(path)
            counts = parse(_rows(path), known)
            log.append(dict(**info, status="parsed"))
            return summarize(counts, known), log
        except (OSError, ValueError, KeyError, IndexError, csv.Error, zipfile.BadZipFile,
                requests.RequestException, ImportError) as exc:
            info.update(status="unverified", reason=type(exc).__name__)
            log.append(info)
            print("Table 5", name, "unverified", str(exc)[:130], flush=True)
    return dict(status="Table 5 unverified", observed_ids=len(known), observed_cells=sum(known.values())), log
