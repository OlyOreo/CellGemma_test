"""No network, model checkpoint or study files needed."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse

from brain_profiles import supervised as s


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.folder = self.root/"supervised"/"audits"/s.AUDIT_ID
        self.folder.mkdir(parents=True)
        self.genes = ["TEST%04d" % i for i in range(1100)]
        dev = [t for t in self.genes if s.zs.partition(t) == "development"]
        hold = [t for t in self.genes if s.zs.partition(t) == "holdout"]
        self.split = {"train":dev[:8],"validation":dev[8:12],"holdout":hold[:2]}
        self.stack.enter_context(patch.multiple(s, SIZES={k:len(v) for k,v in self.split.items()},
                                               PANEL_SIZE=len(self.genes), DRAWS=99))
        self.plan = pd.DataFrame([dict(study=s.STUDY, batch=b, target=t, role=k,
                                       partition=s.zs.partition(t), controls=24, treated=10)
                                  for k, names in self.split.items() for t in names for b in s.BATCHES])
        path = self.folder/"plan.csv"
        self.plan.to_csv(path,index=False)
        self.stack.enter_context(patch.object(s,"PLAN_SHA",s.digest(path)))
        self.state = dict(plan_sha256=s.PLAN_SHA, primary=s.STUDY, status="complete", revision=s.REVISION,
                          warnings=[], min_features=200, min_cells=10, seen=[], hgnc_sha256="abc",
                          studies={s.STUDY:{"checksum":"test"}})
        (self.folder/"manifest.json").write_text(json.dumps(self.state))
        self.ref = SimpleNamespace(global_shift=dict.fromkeys(self.genes,0), descriptions={
            t:"term%d pattern%d" % (i%3, i%2) for i,t in enumerate(dev[:12])})

    def study(self):
        labels = ["control"]*24 + [t for names in self.split.values() for t in names for _ in range(10)]
        obs = pd.DataFrame([(b,t) for b in s.BATCHES for t in labels],
                           columns=["batch","perturbation"]).astype("category")
        x = np.random.default_rng(4).poisson(1.2, size=(len(obs), len(self.genes))).astype(float)
        # Negative counts would cause QC to fail if these rows entered aggregation.
        x[obs.perturbation.isin(self.split["holdout"])] = -1
        return sparse.csr_matrix(x), obs, self.genes, "test"

    def test_lock_and_exposure(self):
        _, plan = s.locked_plan(self.root)
        self.assertEqual(set(plan.role), {"train","validation"})
        old = self.root/"approach_a"/"benchmark_new"
        old.mkdir(parents=True)
        cfg = dict(mode="benchmark",inputs=dict(selected=self.split["validation"][:1],revision=s.REVISION))
        (old/"run.json").write_text(json.dumps(cfg))
        with self.assertRaisesRegex(ValueError, "exposed"):
            s.locked_plan(self.root)
        (self.folder/"plan.csv").write_text("tampered")
        with self.assertRaisesRegex(ValueError, "verified"):
            s.locked_plan(self.root)

    def test_reject_role_swap_even_with_new_digest(self):
        swapped = self.plan.copy()
        swapped["role"] = swapped.role.replace({"holdout":"validation", "validation":"holdout"})
        swapped.to_csv(self.folder/"plan.csv",index=False)
        sha = s.digest(self.folder/"plan.csv")
        self.state["plan_sha256"] = sha
        (self.folder/"manifest.json").write_text(json.dumps(self.state))
        with patch.object(s, "PLAN_SHA", sha), self.assertRaisesRegex(ValueError, "grid"):
            s.locked_plan(self.root)

    def test_disjoint_controls_and_holdout_filter(self):
        _, plan = s.locked_plan(self.root)
        def make(plan):
            return s.aggregate(plan,*self.study()[:3],self.ref,set(self.genes))
        data = make(plan)
        self.assertTrue((data.control_sizes.reused_in_split == 0).all())
        self.assertTrue((data.control_sizes.train_controls == 12).all())
        self.assertFalse(np.array_equal(*data.controls["split"]))
        self.assertTrue(np.array_equal(*data.controls["shared"]))
        self.assertEqual(data.treated["train"].shape, (8,4,1100))
        self.assertFalse(set(data.descriptions) & set(self.split["holdout"]))
        plan.iloc[0, plan.columns.get_loc("treated")] += 1
        with self.assertRaisesRegex(ValueError, "Treated"):
            make(plan)
        with self.assertRaisesRegex(ValueError, "development"):
            make(self.plan)

    def test_ridge_equals_primal_and_ignores_validation_vocabulary(self):
        train, valid = self.split["train"], self.split["validation"]
        x, v = s.text_features(train, valid, self.ref.descriptions)
        altered = self.ref.descriptions | dict.fromkeys(valid, "never_seen_vocabulary")
        x2, v2 = s.text_features(train,valid,altered)
        np.testing.assert_array_equal(x.toarray(),x2.toarray())
        self.assertEqual(v2.nnz, 0)
        y = np.random.default_rng(55).normal(size=(8,4,17))
        preds = s.predict(y, s.ridge_weights(x,v))
        a = x.toarray()
        c = a - a.mean(0)
        beta = np.linalg.solve(c.T@c + np.eye(c.shape[1]), c.T@y.reshape(8,-1))
        expected = ((v.toarray()-a.mean(0))@beta).reshape(4,4,17) + y.mean(0)
        np.testing.assert_allclose(expected,preds["text_ridge"],atol=1e-12)
        np.testing.assert_allclose(preds["train_mean"][0],y.mean(0))
        self.assertTrue((preds["no_change"] == 0).all())

    def test_assignment_and_intervals(self):
        a = np.random.default_rng(123).normal(size=(4,4,1100))
        g, hits = s.hit_grid(a, a, 50)
        self.assertTrue((hits == 100).all())
        self.assertIsNone(s.hit_grid(np.zeros_like(a), a, 50))
        permutations = np.array([[1,0,3,2],[0,1,2,3],[3,2,1,0]])
        correct = s.assignment(g,permutations)
        self.assertEqual((correct["matched"], correct["p_mc"]), (1600,.5))
        self.assertLess(s.assignment(g[::-1],permutations)["matched"], 1600)
        self.assertEqual(s.assignment(np.repeat(g[:1],4,axis=0),permutations)["p_mc"],1)
        self.assertEqual(s.interval(np.ones(4),permutations), (1.,1.,1.))
        self.assertTrue(np.isnan(s.corr(np.zeros_like(a),a)).all())

    def test_mask_and_validation_isolation(self):
        _, plan = s.locked_plan(self.root)
        data = s.aggregate(plan,*self.study()[:3],self.ref,set(self.genes))
        first = s.score(data, draws=20)
        data.treated["validation"][:,:,self.genes.index(data.validation[0])] += 8
        second = s.score(data, draws=20)
        pd.testing.assert_frame_equal(first["summary"].query("panel=='masked'"),
                                      second["summary"].query("panel=='masked'"))
        self.assertFalse(first["summary"].equals(second["summary"]))
        self.assertTrue(first["assignment"].query("model=='train_mean'").p_mc.eq(1).all())
        self.assertEqual(first["features"].iloc[0].excluded,12)

    def test_notebook(self):
        before = {p:p.read_bytes() for p in self.folder.glob("*")}
        nb = json.loads(Path("notebooks/06_supervised_baselines.ipynb").read_text(encoding="utf8"))
        cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code"]
        for cell in cells:
            compile(cell,"06","exec")
        cells[0] = cells[0].replace("from IPython.display import display","display = lambda *args:None")
        cells[0] = cells[0].replace("DRIVE = True","DRIVE = False")
        cells[0] = cells[0].replace('root06 = base06 / "brain_reference"', "root06 = test_root")
        self.stack.enter_context(patch.dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(self.root/"plot")))
        self.stack.enter_context(patch("matplotlib.pyplot.show"))
        self.stack.enter_context(patch("subprocess.check_call"))
        self.stack.enter_context(patch("importlib.metadata.version",return_value="test"))
        self.stack.enter_context(patch.object(s.n,"coding_genes",return_value=(set(self.genes),"abc")))
        fetch = self.stack.enter_context(patch.object(s.diagnostics,"reference",return_value=(self.ref,None)))
        study = self.stack.enter_context(patch.object(s.n,"public_study",return_value=self.study()))
        ns = {"test_root":self.root}
        with redirect_stdout(StringIO()):
            for cell in cells:
                exec(cell,ns)
        fetch.assert_called_once_with(s.REVISION,controls=False)
        study.assert_called_once_with(s.STUDY,self.root/"supervised"/"cache")
        dest = ns["dest06"]
        info = json.loads((dest/"manifest.json").read_text())
        self.assertEqual(info["status"],"complete")
        self.assertEqual(len(ns["primary06"]),3)
        self.assertEqual(set(pd.read_csv(dest/"validation_cases.csv").target),set(self.split["validation"]))
        self.assertTrue(all(s.digest(dest/(name+".csv"))==sha for name,sha in info["tables"].items()))
        self.assertTrue(all(path.read_bytes()==raw for path,raw in before.items()))

    def test_reliability_permutations(self):
        from brain_profiles import reliability as r
        rng = np.random.default_rng(19)
        a = rng.normal(size=(28,1100))
        z = r.unit(r.centered(a))
        z2 = r.unit(r.centered(a + rng.normal(size=(1,1100))))
        np.testing.assert_allclose(z,z2,atol=1e-12)
        m = z @ z2.T
        self.assertEqual(r.summarize_grid(m)["top1"],1)
        self.assertEqual(r.summarize_grid(np.ones((4,4)))["top1"],.25)
        self.assertEqual(r.summarize_grid(np.roll(m,1,axis=1))["top1"],0)
        edges = [(0,1),(0,2),(1,2)]
        stats = r.permutation_test([m]*3,edges,999,99)
        self.assertEqual(stats["p_mc"],.001)
        self.assertEqual(r.permutation_test([np.ones_like(m)]*3,edges,999,99)["p_mc"],1)
        with self.assertRaisesRegex(ValueError,"constant"):
            r.unit(np.zeros((3,100)))

    def test_reliability_controls(self):
        from brain_profiles import reliability as r
        samples = r.Samples(2)
        for b in s.BATCHES:
            samples(b,"CONTROL",sparse.eye(25,format="csr"))
        a,b = samples.controls_for(42)
        self.assertTrue(((a>0).sum(axis=1)==12).all())
        self.assertTrue(((b>0).sum(axis=1)==12).all())
        self.assertFalse(np.any((a>0)&(b>0)))
        np.testing.assert_array_equal(samples.controls_for(42)[0],a)
        samples("1","EXAMPLE",sparse.eye(13,format="csr"))
        halves = samples.parts["1","EXAMPLE"]
        self.assertTrue(((halves>0).sum(axis=-1)==6).all())
        self.assertFalse((halves[:,0]*halves[:,1]).any())

    def test_reliability_isolation(self):
        from brain_profiles import reliability as r
        _,plan = s.locked_plan(self.root)
        samples = r.Samples(2)
        data = s.aggregate(plan,*self.study()[:3],self.ref,set(self.genes),observe=samples)
        self.assertEqual({t for _,t in samples.parts},set(self.split["validation"]))
        keep = np.array([g not in data.train + data.validation for g in self.genes])
        result = r.controls(data,samples,keep,4)["control_runs"]
        disjoint = result[result["mode"]=="disjoint"]
        reused = result[result["mode"]=="reused"]
        np.testing.assert_allclose(disjoint.no_change,reused.no_change)
        np.testing.assert_allclose(disjoint.observed_r,reused.observed_r)
        self.assertLess(reused.train_mean.std(),1e-10)
        self.assertLess(reused.text_ridge.std(),1e-10)
        first = r.agreement(data,samples,keep,99)
        data.treated["validation"][:,:,~keep] += 1234
        second = r.agreement(data,samples,keep,99)
        for name in first:
            pd.testing.assert_frame_equal(first[name],second[name])

    def test_reliability_notebook(self):
        from brain_profiles import reliability as r
        nb = json.loads(Path("notebooks/06b_measurement_reliability.ipynb").read_text(encoding="utf8"))
        cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code"]
        for cell in cells:
            compile(cell,"06b","exec")
        cells[0] = cells[0].replace("from IPython.display import display","display = lambda *args:None")
        cells[0] = cells[0].replace("DRIVE = True","DRIVE = False")
        cells[0] = cells[0].replace('root06b = base06b / "brain_reference"', "root06b = test_root")
        self.stack.enter_context(patch.dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(self.root/"plot")))
        self.stack.enter_context(patch("matplotlib.pyplot.show"))
        self.stack.enter_context(patch("subprocess.check_call"))
        self.stack.enter_context(patch("importlib.metadata.version",return_value="test"))
        self.stack.enter_context(patch.object(s.n,"coding_genes",return_value=(set(self.genes),"abc")))
        self.stack.enter_context(patch.object(s.diagnostics,"reference",return_value=(self.ref,None)))
        study = self.stack.enter_context(patch.object(s.n,"public_study",return_value=self.study()))
        ns = {"test_root":self.root}
        old = self.root/"supervised"/"baselines"/r.REFERENCE
        with redirect_stdout(StringIO()):
            s.run(self.root,old)
            before = {p:p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
            study.reset_mock()
            for cell in cells:
                exec(cell,ns)
        study.assert_called_once_with(s.STUDY,self.root/"supervised"/"cache")
        dest = ns["dest06b"]
        info = json.loads((dest/"manifest.json").read_text())
        self.assertEqual(info["status"],"complete")
        self.assertIn("Verified all six",info["reference_check"])
        self.assertEqual(info["review_sha256"],s.digest(dest/"review.txt"))
        self.assertTrue(all(path.read_bytes()==raw for path,raw in before.items()))
        self.assertEqual(len(ns["tables06b"]["control_runs"]),64)
        self.assertEqual(len(ns["pairs06b"]),22)
        self.assertEqual(len(ns["ref06b"]),4)
        (old/"summary.csv").write_text("altered")
        with self.assertRaisesRegex(ValueError,"verification"):
            r.verify_reference(self.root,ns["tables06b"]["replay"])
