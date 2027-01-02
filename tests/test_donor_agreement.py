"""Offline transfer, alignment, and cross-donor measurement tests."""
import gzip
import hashlib
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse

from brain_profiles import donor_agreement as a, screen_files as files


def frame():
    rows = []
    for person, lane, label in product("abcd", ("l1", "l2"), ["NT","A","B","C","D"]):
        rows.extend([(person, lane, label, "IN", "D7")] * 10)
    return pd.DataFrame(rows, columns=["donor","batch","condition","cell_type","day"])


class AgreementTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def test_resume_and_reject_wrong_offset(self):
        body = b"abcdefgh"
        spec = len(body), hashlib.md5(body).hexdigest()[:10]
        name = "matrix.mtx.gz"
        part = self.folder / (name+".part")
        part.write_bytes(body[:3])
        with patch.dict(files.FILES, {name:spec}), patch.object(files.requests, "get") as get:
            r = get.return_value.__enter__.return_value
            r.status_code, r.headers = 206, {"Content-Range":"bytes 4-7/8"}
            with self.assertRaisesRegex(ValueError, "partial"):
                files.fetch(self.folder, name)
            self.assertEqual(part.read_bytes(), body[:3])
            r.headers["Content-Range"] = "bytes 3-7/8"
            r.raw.stream.return_value = [body[3:]]
            self.assertEqual(files.fetch(self.folder, name).read_bytes(), body)
            self.assertEqual(get.call_args.kwargs["headers"]["Range"], "bytes=3-")
            self.assertFalse(part.exists())

    def test_server_ignores_range(self):
        body = b"complete"
        name = "matrix.mtx.gz"
        spec = len(body), hashlib.md5(body).hexdigest()[:10]
        (self.folder / (name+".part")).write_bytes(b"old")
        with patch.dict(files.FILES, {name:spec}), patch.object(files.requests, "get") as get:
            r = get.return_value.__enter__.return_value
            r.status_code, r.headers = 200, {}
            r.raw.stream.return_value = [body]
            self.assertEqual(files.fetch(self.folder, name).read_bytes(), body)

    def test_design_requires_two_common_batches(self):
        f = frame()
        _, plans = a.design(f)
        self.assertEqual(len(plans["IN"][1]), 4)
        f.loc[0, "day"] = "D0"
        self.assertFalse(a.design(f)[1])

    def test_zero_same_batch_contribution(self):
        blocks = list(product("abcd", ("l1","l2")))
        rng = np.random.default_rng(7)
        profile = rng.normal(size=(4,40))
        r, detail = a.measure(np.stack([profile]*8), blocks, draws=250)
        self.assertTrue(all(p["batch_pairs"] == 2 for p in detail))
        self.assertEqual(len(detail), 6)
        self.assertAlmostEqual(r["top1"], 1.)
        self.assertLess(r["p_mc"], .05)
        opposite = np.stack([profile,-profile]*4)
        r, _ = a.measure(opposite, blocks, draws=50)
        self.assertAlmostEqual(r["same_r"], -1.)
        self.assertLess(r["omit_max"], 0.)

    def test_alignment_and_duplicate_features(self):
        for name, text in [("barcodes.tsv.gz","b\na\n"),
                           ("features.tsv.gz","1\tX\n2\tY\n3\tY\n4\tZ\n")]:
            with gzip.open(self.folder / name, "wt") as f:
                f.write(text)
        raw = pd.DataFrame({"cellId":["a","b"]})
        ids, keep, n = files.axes(self.folder, raw, {"Z"})
        self.assertEqual(ids.tolist(), ["b","a"])
        self.assertEqual(keep.tolist(), [True,False,False,False])
        self.assertEqual(n, 1)
        raw.loc[0,"cellId"] = "other"
        with self.assertRaisesRegex(ValueError, "Barcode mismatch"):
            files.axes(self.folder, raw, {"Z"})

    def test_streaming(self):
        p = self.folder / "matrix.mtx.gz"
        def read(lines):
            with gzip.open(p, "wt") as f:
                f.write("%%MatrixMarket matrix coordinate real general\n% comment\n3 3 4\n"+lines)
            return files.read_matrix(p, 3, [True,False,True], chunksize=2)
        x = read("2 1 3\n1 2 4\n3 3 1\n1 1 0.5\n")
        np.testing.assert_array_equal(x.toarray(), [[.5,3,0],[0,0,1]])
        with self.assertRaisesRegex(ValueError, "Truncated"):
            read("2 1 3\n")
        with self.assertRaisesRegex(ValueError, "Repeated"):
            read("2 1 3\n1 2 4\n3 3 1\n2 1 2\n")

    def test_scale_checks(self):
        x = np.array([[1.,3.],[2.,1.]])
        meta = pd.DataFrame({"Expressed Genes":[2,2],"n_genes_by_counts":[3,3]})
        scaled = x / x.sum(axis=1,keepdims=True)*10000.
        for matrix in (x, scaled, np.log1p(scaled)):
            out, info = files.normalized(sparse.csr_matrix(matrix), meta)
            np.testing.assert_allclose(out.toarray(), np.log1p(scaled))
            self.assertEqual(info["matched_fields"], ["Expressed Genes"])
        with self.assertRaisesRegex(ValueError, "transformation"):
            files.normalized(sparse.csr_matrix(x+.1), meta)
        with self.assertRaisesRegex(ValueError, "feature counts"):
            files.normalized(sparse.csr_matrix(x), meta+1)

    def test_offline_pipeline_and_notebook(self):
        meta = frame()
        raw = pd.DataFrame({"cellId":["c"+str(i) for i in meta.index],
                            "n_genes_by_counts":12,"Expressed Genes":12})
        inv, plans = a.design(meta)
        fake_axes = raw.cellId[::-1], np.ones(12, dtype=bool), 44
        def reader(path, genes, keep):
            return sparse.csr_matrix(np.random.default_rng(17).integers(1,10,(sum(keep),genes)))
        folder = self.folder/"cache"/"ucsc_tf_screen"
        folder.mkdir(parents=True)
        for name in ["meta.tsv", *files.FILES]:
            (folder/name).touch()
        dest = self.folder/"scores"
        with patch.object(a, "load_metadata", return_value=(raw,meta,inv,plans)), \
                patch.object(files,"verify",return_value="test"), \
                patch.object(files,"axes",return_value=(pd.Index(fake_axes[0]), *fake_axes[1:])), \
                patch.object(files,"read_matrix",side_effect=reader), \
                patch.object(files,"fetch",side_effect=AssertionError("network")), \
                patch.object(a, "EXPECTED", (400,44)):
            result, detail = a.run(self.folder,dest,offline=True)
        self.assertEqual(len(detail),6)
        self.assertEqual(result.cells.item(),320)
        self.assertEqual(json.loads((dest/"manifest.json").read_text())["status"],"complete")
        path = Path(__file__).resolve().parents[1]/"notebooks"/"14_donor_agreement.ipynb"
        for cell in json.loads(path.read_text(encoding="utf8"))["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), str(path), "exec")
