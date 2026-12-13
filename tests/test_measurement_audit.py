"""Offline tests for notebook 10 and its GEO spot check."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse

from brain_profiles import measurement_audit as m, lane_sources as ls, supervised as s

if __package__:
    from . import test_independent as fixture
else:
    import test_independent as fixture


class MathTests(unittest.TestCase):
    def test_jackknife_recomputes_means(self):
        v = np.random.default_rng(9).normal(size=(4, 9, 40))
        manual = []
        for k in range(9):
            z = [m.rel.unit(m.rel.centered(np.delete(a, k, axis=0))) for a in v]
            manual.append(np.mean([m.rel.summarize_grid(z[i] @ z[j].T)["gap"]
                                   for i, j in m.combinations(range(4), 2)]))
        np.testing.assert_allclose(m.jackknife(v), manual, atol=1e-13)

    def test_holm(self):
        np.testing.assert_allclose(m.holm([.03, .01, .95, .04]), [.09, .04, .95, .09])

    def test_cell_weight(self):
        x = sparse.csr_matrix([[1, 2], [30, 0]])
        rows = {("1", "x"): np.arange(2)}
        avg = m.profiles(x, rows, "cell_mean")[0, 0]
        np.testing.assert_allclose(avg, np.log1p([[10000/3, 20000/3], [10000, 0]]).mean(axis=0))
        self.assertFalse(np.allclose(avg, m.profiles(x, rows, "pooled")[0, 0]))

    def test_source_alignment(self):
        a, b = "A"*16, "C"*16
        def strings(values):
            return SimpleNamespace(asstr=lambda: np.asarray(values))
        # GEO has both cells and genes in reverse order.
        matrix = {"barcodes": strings([b+"-1", a+"-1"]), "features/name": strings(["B", "A"]),
                  "data": np.array([1, 3, 9]), "indices": np.array([1, 0, 1]),
                  "indptr": np.array([0, 1, 3])}
        def compare(names):
            return ls.compare(matrix, names, sparse.csr_matrix([[9, 3], [1, 0]]), ["A", "B"], 1)
        self.assertEqual(compare(["prefix_"+a+"-1", b])["status"], "sample matched")
        self.assertEqual(compare([b, a])["status"], "count mismatch")
        self.assertEqual(compare([b, b+"-1"])["status"], "insufficient alignment")
        self.assertEqual(compare(["unknown", b])["status"], "partial alignment")

    def test_unavailable_is_flagged(self):
        rows = {(b, "t"): np.array([i]) for i, b in enumerate(s.BATCHES)}
        with patch.dict("sys.modules", h5py=SimpleNamespace()), patch.object(ls, "get", side_effect=OSError):
            report = ls.check(".", sparse.eye(4, format="csr"), rows, ["x"]*4, ["A"]*4, True)
        self.assertTrue(report.status.eq("unverified OSError").all())


class PipelineTests(unittest.TestCase):
    def setUp(self):
        f = self.f = fixture.IndependentTests()
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.root = f.root
        self.enter = f.f.stack.enter_context
        self.enter(patch.object(m, "K", 100))
        self.replay = {}
        self.enter(patch.object(m, "REPLAY", self.replay))
        self.reader = f.reader
        self.reader.side_effect = self.study
        audit, plans, genes = m.ind.cohorts(self.root)
        mask = ~pd.Index(genes).isin(set().union(*(set(p.target) for p in plans.values())))
        for study, plan in plans.items():
            x, rows = m.ind._load(study, plan, genes, f.f.ref, set(f.f.genes), self.root, audit)
            scores = m.ind._metrics(study, x, rows, mask)
            self.replay[study] = (len(rows)*int(plan.treated.iloc[0]), scores["agreement"][0]["gap"])

    def study(self, study, cache):
        x, obs, genes, checksum = self.f.study(study, cache)
        if study == m.ind.EXTERNAL:
            # Prevent constant profiles on smaller panels. Keep excluded rows invalid.
            a = x.toarray()
            a += np.random.default_rng(35).integers(0, 2, size=a.shape)
            x = sparse.csr_matrix(a)
        return x, obs, genes, checksum

    def test_failed_replay(self):
        self.replay[s.STUDY] = (160, 2.)
        dest = self.root / "mismatch"
        with self.assertRaisesRegex(ValueError, "replay mismatch"):
            m.run(self.root, dest, verify_geo=False)
        self.assertFalse((dest / "review.txt").exists())

    def test_train_only_and_notebook(self):
        nb = json.loads(Path("notebooks/10_measurement_audit.ipynb").read_text(encoding="utf8"))
        code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        for cell in code:
            compile(cell, "10", "exec")
        code[0] = code[0].replace("from IPython.display import display", "display = lambda *args: None")
        code[0] = code[0].replace("DRIVE = True", "DRIVE = False").replace("VERIFY_GEO = True", "VERIFY_GEO = False")
        code[0] = code[0].replace('root10 = base10 / "brain_reference"', "root10 = test_root")
        self.enter(patch.dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(self.root / "plot")))
        self.enter(patch("matplotlib.pyplot.show"))
        self.enter(patch("subprocess.check_call"))
        self.enter(patch("importlib.metadata.version", return_value="test"))
        ns = {"test_root": self.root}
        real = m.ind._load
        visited = []

        def load(study, plan, *args, **kwargs):
            roles = set(plan.role)
            if not visited:
                self.assertEqual(roles, {"train"})
                self.assertEqual(set(plan.target), set(self.f.f.split["train"]))
            else:
                dest = ns["dest10"]
                meta = json.loads((dest / "manifest.json").read_text())
                self.assertEqual(meta["panels_sha256"], s.digest(dest / "panels.csv"))
            visited.append(roles)
            return real(study, plan, *args, **kwargs)
        with patch.object(m.ind, "_load", side_effect=load), redirect_stdout(StringIO()):
            for cell in code:
                exec(cell, ns)
        self.assertEqual(visited, [{"train"}, {"validation"}, {"external_new"}])
        dest = ns["dest10"]
        tables = ns["tables10"]
        self.assertEqual(len(tables["agreement"]), 12)
        self.assertTrue(tables["replay"].abs_error.lt(1e-8).all())
        self.assertEqual(len(tables["omit_lane"]), 24)
        meta = json.loads((dest / "manifest.json").read_text())
        self.assertEqual(meta["status"], "complete")
        self.assertEqual(meta["review_sha256"], s.digest(dest / "review.txt"))
        self.assertIn("incomplete", meta["source_check"])
        self.assertTrue((dest / "sensitivity.png").exists())
        self.assertFalse(any(t in (dest / "review.txt").read_text() for t in self.f.names))
