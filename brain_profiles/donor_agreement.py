"""Day-7 agreement across distinct people and distinct capture batches."""
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import donor_audit as da, measurement_audit as m, reliability as rel, screen_files as files

MIN_CONDITIONS = 4
EXPECTED = (137317, 44)
SEED = 1414
DRAWS = 10000


def design(frame, minimum=10):
    """Select common, complete two-batch blocks from annotations only."""
    donors = sorted(frame.donor.unique())
    if len(donors) != 4:
        raise ValueError("Four individuals required")
    inventory, plans = [], {}
    for kind, group in frame.loc[frame.day == "D7"].groupby("cell_type"):
        counts = group.groupby(["donor", "batch", "condition"]).size().unstack(fill_value=0)
        counts = counts.reindex(columns=sorted(set(frame.condition) | {da.CONTROL}), fill_value=0)
        valid = counts.drop(columns=da.CONTROL).ge(minimum).mul(counts[da.CONTROL].ge(minimum), axis=0)
        eligible = {key: set(valid.columns[ok]) for key, ok in valid.iterrows()}
        options = [list(combinations(sorted(b for d, b in eligible if d == donor), 2))
                   for donor in donors]
        best, chosen = set(), None
        for candidate in product(*options):
            blocks = [(d, b) for d, pair in zip(donors, candidate) for b in pair]
            common = set.intersection(*(eligible[key] for key in blocks))
            if len(common) > len(best):
                best, chosen = common, blocks
        inventory.append(dict(cell_type=kind, donors=group.donor.nunique(), cells=len(group),
                              common_conditions=len(best), included=len(best) >= MIN_CONDITIONS))
        if len(best) >= MIN_CONDITIONS:
            plans[kind] = (chosen, sorted(best))
    return pd.DataFrame(inventory), plans


def load_metadata(root):
    raw = pd.read_csv(da.source(root), sep="\t", dtype=str, keep_default_na=False,
                      usecols=da.FIELDS + ["Expressed Genes", "n_genes_by_counts"])
    frame = da.prepare(raw)[0]
    inventory, plans = design(frame)
    if {k: len(v[1]) for k, v in plans.items()} != {"IN": 22, "IPC_IN": 5, "RG_DIV": 8}:
        raise ValueError("Unexpected overlap in reviewed day-7 metadata")
    return raw, frame, inventory, plans


def select(raw, frame, plans):
    use = pd.Series(False, index=raw.index)
    for name, (blocks, conditions) in plans.items():
        matches = frame.cell_type.eq(name) & frame.day.eq("D7") & frame.condition.isin(conditions)
        matches &= pd.MultiIndex.from_frame(frame[["donor", "batch"]]).isin(blocks)
        use.loc[frame.index[matches]] = True
    # Controls establish eligibility. A common control vector cancels when
    # subtracting the within-block mean across conditions.
    selected = frame.loc[use[use].index].copy()
    selected.index = raw.loc[selected.index, "cellId"]
    if selected.index.has_duplicates:
        raise ValueError("Repeated selected barcodes")
    return selected


def measure(profiles, blocks, draws=DRAWS):
    """Average eligible batch comparisons first, giving each donor pair equal weight."""
    donors = sorted({d for d, _ in blocks})
    if len(donors) != 4 or len(set(blocks)) != 8 or len(profiles) != 8:
        raise ValueError("Expected two distinct batches for each of four donors")
    z = [rel.unit(rel.centered(v)) for v in profiles]
    indexes = [[i for i, (person, _) in enumerate(blocks) if person == d] for d in donors]
    if any(len(ix) != 2 for ix in indexes):
        raise ValueError("Unbalanced donor blocks")
    pairs = list(combinations(range(4), 2))
    grids, detail = [], []
    for i, j in pairs:
        across = [z[a] @ z[b].T for a in indexes[i] for b in indexes[j]
                  if blocks[a][1] != blocks[b][1]]
        grid = np.mean(across, axis=0)
        grids.append(grid)
        detail.append(dict(pair=f"{i+1}-{j+1}", batch_pairs=len(across), **rel.summarize_grid(grid)))
    stats = pd.DataFrame(detail)[["same_r","other_r","gap","top1","chance"]].mean().to_dict()
    # The same shuffled labels apply in both batches and every pair involving a donor.
    stats.update(rel.permutation_test(grids, pairs, draws, SEED))
    omissions = [np.mean([m.gap(g) for g, pair in zip(grids, pairs) if d not in pair])
                 for d in range(4)]
    stats.update(omit_min=min(omissions), omit_max=max(omissions))
    return stats, detail


def score(x, selected, plans, mask):
    if x.shape != (len(selected), len(mask)) or not np.any(mask):
        raise ValueError("Misaligned observations or empty panel")
    rows = selected.reset_index(drop=True).groupby(["cell_type", "donor", "batch", "condition"]).indices
    results, details = [], []
    for kind, (blocks, labels) in plans.items():
        def profile(person, lane, label):
            idx = rows[kind, person, lane, label]
            if len(idx) < 10:
                raise ValueError("Insufficient cell coverage after alignment")
            return np.asarray(x[idx].mean(axis=0)).ravel()[mask]
        values = np.array([[profile(d, b, t) for t in labels] for d, b in blocks])
        result, pairs = measure(values, blocks)
        results.append(dict(cell_type=kind, conditions=len(labels), cells=int(selected.cell_type.eq(kind).sum()),
                            genes=int(mask.sum()), **result))
        details.extend(dict(cell_type=kind, **p) for p in pairs)
    table = pd.DataFrame(results)
    table["p_holm"] = m.holm(table.p_mc)
    return table, pd.DataFrame(details)


def run(root, dest, *, offline=False):
    root, dest = Path(root), Path(dest)
    folder = root / "cache" / "ucsc_tf_screen"
    if offline and not (folder / "meta.tsv").is_file():
        raise FileNotFoundError("Missing cached meta.tsv")
    raw, frame, inventory, plans = load_metadata(root)
    selected = select(raw, frame, plans)
    dest.mkdir(parents=True, exist_ok=False)
    inventory.to_csv(dest / "design.csv", index=False)
    record = dict(url=da.URL, sha256={"meta.tsv": da.SHA}, seed=SEED, draws=DRAWS,
                  min_cells=10, day="D7", primary="IN", planned_rows=len(selected))

    def save(status):
        record["status"] = status
        (dest / "manifest.json").write_text(json.dumps(record, indent=2), encoding="utf8")

    def obtain(name):
        path = folder / name
        if not path.exists():
            if offline:
                raise FileNotFoundError(f"Missing cached {name}")
            files.fetch(folder, name)
        record["sha256"][name] = files.verify(path, files.FILES[name])
        return path

    save("checking axes")
    for name in ("barcodes.tsv.gz", "features.tsv.gz"):
        obtain(name)
    ids, mask, masked = files.axes(folder, raw, set(frame.condition) - {da.CONTROL})
    if (len(ids), masked) != EXPECTED:
        raise ValueError("Verify axes and all 44 direct symbols before scoring")
    record.update(masked_symbols=masked, features=len(mask), rows=len(ids))
    save("waiting for matrix")
    matrix = obtain("matrix.mtx.gz")
    save("checking expression units")
    keep = ids.isin(selected.index)
    order = ids[keep]
    x = files.read_matrix(matrix, len(mask), keep)
    matrix_meta = raw.set_index("cellId").loc[order]
    x, units = files.normalized(x, matrix_meta)
    record.update(units)
    save("aligned")
    agreement, pairs = score(x, selected.loc[order], plans, mask)
    agreement.to_csv(dest / "agreement.csv", index=False)
    pairs.to_csv(dest / "pairs.csv", index=False)
    lines = ["14 | Day 7, different people and different batches", units["units"],
             "Four biological donors. Six donor pairs share individuals.",
             "IN is primary. Holm adjustment covers all three annotation tests.",
             "These are associations in the released cell annotations only.",
             agreement.round(7).to_string(index=False), "", pairs.round(7).to_string(index=False)]
    (dest / "review.txt").write_text("\n".join(lines)+"\n", encoding="utf8")
    save("complete")
    return agreement, pairs
