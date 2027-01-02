"""No network or biological study files are required."""
from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse

from brain_profiles import provenance as p, published_counts as pc, supervised as s
if __package__:
    from . import test_supervised as fixture
else:
    import test_supervised as fixture


def barcode(i):
    return "".join("ACGT"[(i >> j) & 3] for j in range(0, 32, 2))


def matrix(x, names, genes):
    def strings(seq):
        return SimpleNamespace(asstr=lambda: np.array(seq))
    mat = sparse.csr_matrix(x)
    return {"features/name": strings(genes), "barcodes": strings(names), "data": mat.data,
            "indices": mat.indices, "indptr": mat.indptr}


class SourceTests(unittest.TestCase):
    def test_table5(self):
        known = {"A_1": 5, "B_1": 8, "C_1": 7}
        rows = [["Guide ID", "Cells", "Index"], ["A_1", 5, 1], ["B_1", 6, 2], ["C_1", 8, 3]]
        stats = pc.summarize(pc.parse(rows, known), known)
        self.assertEqual((stats["shared_exact"], stats["shared_lower"], stats["shared_higher"]), (1, 1, 1))
        self.assertEqual(stats["published_cells"], 19)
        more = rows[:1] + [["Z_1", 10, 0]] + rows[1:] + [["TOTAL", 29, ""]]
        self.assertEqual(pc.parse(more, known)["Z_1"], 10)
        with self.assertRaisesRegex(ValueError, "total"):
            pc.parse(rows + [["Total", 100, ""]], known)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            pc.parse(rows + [rows[1]], known)
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            pc.parse([["Guide ID", "Cells", "Cells"]] + rows[1:], known)
        with self.assertRaisesRegex(ValueError, "unmatched"):
            pc.parse([["Guide ID", "CRISPRa cells"]] + [r[:2] for r in rows[1:]], known)

    def test_ambiguous_names(self):
        obs = pd.DataFrame(dict(batch=["1", "1", "2", "3", "4"],
                                perturbation=["A", "B", "A", "control", "C"],
                                guide_id=["A_1", "A_1", "A_2", "non-target_1", "C_1;D_1"]),
                           index=[barcode(i) for i in [1, 1, 1, 2, 3]])
        _, summary = p.metadata(obs)
        self.assertEqual(summary.invalid_keys.sum(), 2)
        self.assertEqual(summary.disagreement.sum(), 1)
        self.assertEqual(summary.conflicting_rows.sum(), 2)
        self.assertEqual(summary.cross_lane_reuse.sum(), 3)
        self.assertEqual(summary.replayed.sum(), 4)
        _, missing = p.metadata(obs.drop(columns="guide_id"))
        self.assertEqual(missing.replayed.sum(), 0)

    def test_matrix_reordering_and_swap(self):
        genes = ["A", "B", "C"]
        dat = np.array([[3, 4, 6], [0, 5, 1]])
        frame = pd.DataFrame(dict(barcode=[barcode(1), barcode(2)], ambiguous=[False, False]))
        original = matrix(dat[::-1, ::-1], [barcode(2), barcode(1)], genes[::-1])
        def check(values):
            return p.source_lane(original, frame, frame, sparse.csr_matrix(values), genes)
        info, detected = check(dat)
        self.assertEqual(info["exact"], 2)
        self.assertEqual(list(detected), [2, 3])
        self.assertEqual(check(dat[::-1])[0]["status"], "count mismatch")

    def test_mito_thresholds(self):
        dev = next(t for t in ["CELL1","CELL2","CELL3","CELL4"] if s.zs.partition(t)=="development")
        train = pd.DataFrame([dict(role="train", target=dev, batch="1", treated=3, controls=1)])
        frame = pd.DataFrame(dict(lane=["1"]*4, label=[dev]*3+["CONTROL"]))
        mat = np.ones((4, 2001))
        mat[1, 0] = 50
        mat[2, -1] = 0
        _, _, qc = p.qc(sparse.csr_matrix(mat), ["MT-A"]+["B"]*2000, frame, train)
        row = qc[qc.arm == "train"].iloc[0]
        self.assertEqual((row.gt_2000, row.printed_lt_0_15pct, row.alternate_lt_15pct), (2, 1, 2))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        f = self.f = fixture.BaselineTests()
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.root = f.root
        self.enter = f.stack.enter_context
        x, obs, genes, checksum = f.study()
        obs["guide_id"] = [str(t)+"_1" for t in obs.perturbation]
        obs.index = [barcode(i) + "-1" for i in range(len(obs))]
        genes = list(genes)
        genes[-1] = "MT-FAKE"
        self.obs = obs
        self.enter(patch.object(s.n, "public_study", return_value=(x, obs, genes, checksum)))
        # Excluded rows contain invalid counts in the fixture. They must never enter linked QC.
        self.files = {}
        for n, acc in enumerate(p.LANES, 1):
            ids = np.flatnonzero(obs.batch.eq(str(n)))[::-1]
            values = x[ids].toarray()
            values[values < 0] = 1
            self.files[acc] = matrix(values[:, ::-1], obs.index[ids], genes[::-1])
        def fake_get(url, path):
            source = self.root / Path(path).name
            if source.name.endswith(".xlsx"):
                raise OSError("offline")
            if source.name.endswith(".csv"):
                obs.guide_id.value_counts().rename_axis("guide").to_csv(source, header=["cells"])
            else:
                source.write_text("source")
            return source
        def fake_h5(path, mode):
            return nullcontext({"matrix": self.files[path.name.split("_")[0]]})
        self.enter(patch.dict("sys.modules", h5py=SimpleNamespace(File=fake_h5)))
        self.enter(patch.object(p, "get", side_effect=fake_get))
        self.enter(patch.object(pc, "get", side_effect=fake_get))

    def test_independent_comparison(self):
        meta, _ = p.metadata(self.obs)
        self.assertEqual(p.source_labels(meta, None)["compared"], 0)
        path = self.root / "annotations.tsv"
        sample = meta.iloc[:5][["lane", "barcode", "guide"]].rename(columns={"guide":"guide_id"})
        sample.iloc[0, 2] = "OTHER_1"
        sample.to_csv(path, sep="\t", index=False)
        self.assertEqual(p.source_labels(meta, path)["different"], 1)
        pd.concat([sample, sample]).to_csv(path, sep="\t", index=False)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            p.source_labels(meta, path)

    def test_incomplete_geo(self):
        with patch.object(p, "get", side_effect=OSError("offline")), redirect_stdout(StringIO()):
            tables = p.run(self.root, self.root/"partial")
        self.assertTrue(tables["counts"].status.str.startswith("unverified").all())
        self.assertTrue(pd.isna(tables["checkpoints"].iloc[0].observed))

    def test_notebook(self):
        nb = json.loads(Path("notebooks/11_annotation_provenance.ipynb").read_text(encoding="utf8"))
        code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        for cell in code:
            compile(cell, "11", "exec")
        code[0] = code[0].replace("from IPython.display import display", "display = lambda *args: None")
        code[0] = code[0].replace("DRIVE = True", "DRIVE = False")
        code[0] = code[0].replace('root11 = base11 / "brain_reference"', "root11 = test_root")
        self.enter(patch("subprocess.check_call"))
        self.enter(patch("importlib.metadata.version", return_value="test"))
        ns = {"test_root": self.root}
        with redirect_stdout(StringIO()):
            for cell in code:
                exec(cell, ns)
        dest = ns["dest11"]
        tables = ns["tables11"]
        self.assertEqual(tables["counts"].exact.sum(), 4*(8*10+24))
        self.assertEqual(tables["counts"].mapped_keys.sum(), len(self.obs))
        self.assertEqual(tables["table5"].iloc[0].shared_exact, self.obs.guide_id.nunique())
        self.assertEqual(tables["independent_map"].iloc[0].compared, 0)
        self.assertEqual(tables["identifiers"].disagreement.sum(), 0)
        record = json.loads((dest/"manifest.json").read_text())
        self.assertEqual(record["review_sha256"], s.digest(dest/"review.txt"))
        self.assertEqual(record["status"], "complete")
        review = (dest/"review.txt").read_text()
        self.assertNotIn(barcode(1), review)
        self.assertNotIn(self.f.split["holdout"][0], review)
        with self.assertRaises(FileExistsError):
            p.run(self.root, dest)
