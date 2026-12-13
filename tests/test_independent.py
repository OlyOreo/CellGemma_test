"""Exercise notebook 09 offline, including excluded rows that fail QC if touched."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse

from brain_profiles import independent as ind, supervised as s
if __package__:
    from . import test_supervised as fixture
else:
    import test_supervised as fixture


class IndependentTests(unittest.TestCase):
    def setUp(self):
        f = self.f = fixture.BaselineTests()
        self.addCleanup(f.doCleanups)
        f.setUp()
        self.root = f.root
        self.names = f.genes[100:106]
        extras = pd.DataFrame([dict(study=ind.EXTERNAL, batch=b, target=t, role="external_new",
                                    partition=s.zs.partition(t), treated=13, controls=24)
                               for t in self.names for b in ("1", "2")])
        self.plan = pd.concat([f.plan, extras], ignore_index=True)
        common = f.folder / "common_features.csv"
        pd.DataFrame({"gene": f.genes[:-1]}).to_csv(common, index=False)
        f.state["common_features_sha256"] = s.digest(common)
        f.state["studies"][ind.EXTERNAL] = {"checksum": "external"}
        self.lock()
        enter = f.stack.enter_context
        enter(patch.multiple(ind, EXTERNAL_PANEL=1100, EXTERNAL_SIZE=6, COMMON=1099, CELLS=8, REPEATS=2))
        enter(patch.object(s.n, "coding_genes", return_value=(set(f.genes), "abc")))
        enter(patch.object(s.diagnostics, "reference", return_value=(f.ref, None)))
        self.reader = enter(patch.object(s.n, "public_study", side_effect=self.study))

    def lock(self):
        path = self.f.folder / "plan.csv"
        self.plan.to_csv(path, index=False)
        s.PLAN_SHA = self.f.state["plan_sha256"] = s.digest(path)
        (self.f.folder / "manifest.json").write_text(json.dumps(self.f.state))

    def study(self, study, cache):
        if study == s.STUDY:
            return self.f.study()
        self.assertEqual(study, ind.EXTERNAL)
        labels = self.names + ["HACD2", self.f.split["holdout"][0], "control"]
        obs = pd.DataFrame([(b, t) for b in ["1", "2"] for t in labels for _ in range(13)],
                           columns=["batch", "perturbation"])
        mat = np.ones((len(obs), 1100))
        for i, t in enumerate(self.names):
            mat[obs.perturbation == t, 200+i] = 15
        mat[~obs.perturbation.isin(self.names)] = -1
        return sparse.csr_matrix(mat[:, ::-1]), obs, self.f.genes[::-1], "external"

    def test_earlier_exposure_and_overlap(self):
        old = self.root / "approach_a" / "benchmark_new"
        old.mkdir(parents=True)
        cfg = dict(mode="benchmark", inputs=dict(selected=self.names[:1], revision=s.REVISION))
        (old / "run.json").write_text(json.dumps(cfg))
        with self.assertRaisesRegex(ValueError, "overlap"):
            ind.cohorts(self.root)
        self.plan.loc[self.plan.target == self.names[0], "target"] = self.f.split["holdout"][0]
        self.lock()
        with self.assertRaisesRegex(ValueError, "overlap"):
            ind.cohorts(self.root)
        self.reader.assert_not_called()

    def test_changed_panel(self):
        (self.f.folder / "common_features.csv").write_text("bad")
        with self.assertRaisesRegex(ValueError, "panel"):
            ind.cohorts(self.root)

    def test_missing_pair(self):
        self.plan = self.plan.iloc[:-1]
        self.lock()
        with self.assertRaisesRegex(ValueError, "grid"):
            ind.cohorts(self.root)

    def test_panel_order_and_counts(self):
        state, plans, common = ind.cohorts(self.root)
        plan = plans[ind.EXTERNAL]
        args = (ind.EXTERNAL, plan, common, self.f.ref, set(self.f.genes), self.root, state)
        x, groups = ind._load(*args)
        self.assertEqual(x[groups["1", self.names[0]][0], 200], 15)
        plan.iloc[0, plan.columns.get_loc("treated")] += 1
        with self.assertRaisesRegex(ValueError, "counts"):
            ind._load(*args)

    def test_notebook(self):
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        nb = json.loads(Path("notebooks/09_independent_assessment.ipynb").read_text(encoding="utf8"))
        cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        for cell in cells:
            compile(cell, "09", "exec")
        cells[0] = cells[0].replace("from IPython.display import display", "display = lambda *args: None")
        cells[0] = cells[0].replace("DRIVE = True", "DRIVE = False")
        cells[0] = cells[0].replace('root09 = base09 / "brain_reference"', "root09 = test_root")
        enter = self.f.stack.enter_context
        enter(patch.dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(self.root / "plot")))
        enter(patch("matplotlib.pyplot.show"))
        enter(patch("subprocess.check_call"))
        enter(patch("importlib.metadata.version", return_value="test"))
        ns = {"test_root": self.root}
        with redirect_stdout(StringIO()):
            for cell in cells:
                exec(cell, ns)
        dest = ns["dest09"]
        meta = json.loads((dest / "manifest.json").read_text())
        self.assertEqual(meta["status"], "complete")
        self.assertTrue(meta["external_inspected"])
        self.assertEqual(meta["review_sha256"], s.digest(dest / "review.txt"))
        for name, sha in meta["tables"].items():
            self.assertEqual(sha, s.digest(dest / (name + ".csv")))
        tables = ns["tables09"]
        agreement = tables["agreement"]
        self.assertEqual(agreement.primary.sum(), 1)
        primary = agreement[agreement.primary].iloc[0]
        self.assertEqual((primary.study, primary.analysis), (ind.EXTERNAL, "cross_centered"))
        self.assertEqual(primary.top1, 1.)
        self.assertAlmostEqual(primary.same_r, 1.)
        self.assertLess(primary.p_mc, .05)
        self.assertEqual(len(tables["reference_error"]), 7)
        self.assertAlmostEqual(tables["reference_error"].iloc[-1].same_target, 0.)
        self.assertFalse(any(t in (dest / "review.txt").read_text() for t in self.names))
        self.assertTrue(all(p.read_bytes() == old for p, old in before.items()))
        with self.assertRaises(FileExistsError):
            ind.run(self.root, dest)
