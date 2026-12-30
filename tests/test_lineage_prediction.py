"""Offline synthetic tests. No Hub, notebook execution, model or GPU required."""
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import numpy as np

from brain_profiles import lineage_prediction as p
from brain_profiles import lineage_replication as lr
from brain_profiles import qlora_pilot as q


class Transfer(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(301)
        self.names = [f"train{i}" for i in range(19)]
        self.labels = [lr.TARGETS[2], *self.names, *lr.TARGETS[:2]]
        self.x = self.rng.normal(size=(8,22,50))
        self.x += self.rng.normal(size=(1,22,50))
        self.w = self.rng.normal(size=(3,19))*.02
        self.w -= self.w.mean(axis=1,keepdims=True)

    def test_no_query_outcome_can_enter_fit(self):
        x, t, v = p.design(self.x, self.labels)
        self.assertEqual([self.labels[k] for k in t], self.names)
        self.assertEqual([self.labels[k] for k in v], list(lr.TARGETS))
        self.x[:,v] = np.nan
        alternate, _, _ = p.design(self.x, self.labels)
        np.testing.assert_array_equal(x, alternate)
        a, s = p.pair_inputs(x)
        self.assertEqual(len(s), 6)
        self.assertTrue(all(0 < num <= 1 for num in s))
        np.testing.assert_allclose(a[0], self.x[:4,t].mean(axis=0)*s[0])
        self.x[2,t[0]] = np.nan
        with self.assertRaises(ValueError):
            p.design(self.x, self.labels)

    def test_pairs_and_centering(self):
        z = self.rng.normal(size=(6,19,50))
        w = np.stack([self.w*i for i in range(6)])
        pred = p.predict(w,z)
        expected = sum(w[i]@z[i] for i in range(6))/6
        np.testing.assert_allclose(pred,expected-expected.mean(axis=0))
        np.testing.assert_allclose(pred.sum(axis=0),0,atol=1e-12)
        np.testing.assert_allclose(p.predict(self.w,z),p.predict(np.tile(self.w,(6,1,1)),z))
        self.assertRaises(ValueError,p.pair_inputs,np.zeros((4,19,50)))

    def test_known_assignment_and_shared_offset(self):
        y = self.rng.normal(size=(3,50))
        y -= y.mean(axis=0)
        preds = {"graph": .9*y, "zero": np.zeros_like(y), "wrong": np.roll(.9*y,1,axis=0)}
        a = self.rng.normal(size=(6,2,1,50))+y
        arrays = {k:a if k=="cells6" else a[:5] for k in lr.METHODS}
        r = p.evaluate(preds,arrays)
        s = r["summary"].query("method=='clone5'").set_index("model")
        self.assertAlmostEqual(s.loc["graph","gain_zero_pct"],90.)
        self.assertAlmostEqual(s.loc["graph","matched"],1.)
        self.assertEqual(s.loc["graph","first"],15)
        self.assertEqual(s.loc["wrong","first"],0)
        self.assertEqual(s.loc["graph","ties_or_better"],1)
        self.assertTrue(np.isnan(s.loc["zero","gap"]))
        self.assertEqual(len(r["assignments"]),4*2*6)
        self.assertEqual(len(r["contrasts"]),4*2*3)

    def synthetic_report(self):
        shards = ["d32c67754e1bf17fe98d5905fe069f31e4d713dd22851bb8e45ee54ff8bbe5b9",
                  "1169c1e380b2058920ef491f7d2ce07349d29ff0d7e8b7d628b65a287eeed088",
                  "8ca25d2f8050af10a6837ff7b281f2e7a890b800f39284ec2c50687eeb5bae37"]
        s = dict(experiment=p.EXPERIMENT, snapshot=lr.ORIGINAL, revision=q.REVISION,
                 targets=list(lr.TARGETS), train=list(self.names), seeds=list(q.SEEDS), steps=64,
                 rank=2, alpha=4, dropout=.1, lr=.0001, decay=.01, clip=.5,
                 precision="nf4", outer_scored=False, lineage_loaded=False,
                 frozen=self.w.tolist(), device="NVIDIA L4", versions={"transformers":"5.27.1",
                 "bitsandbytes":"0.49.2"}, files={**q.PINNED, **dict(zip(q.SHARDS,shards))})
        rows = [dict(pair=i, seed=seed, shifted=flag, scale=.1, replay_error=0.,
                     initial=1., final=.99, weights=(self.w*(-1 if flag else 1)*(1+seed-2301)).tolist())
                for i,seed,flag in product(range(6), q.SEEDS, (False,True))]
        return dict(settings=s,records=rows)

    def test_report_seed_means_and_bad_inputs(self):
        record = self.synthetic_report()
        weights = p.readouts(record,self.names,[.1]*6)
        self.assertEqual(weights["qlora"].shape,(6,3,19))
        np.testing.assert_allclose(weights["qlora"][1],self.w*1.5)
        np.testing.assert_allclose(weights["qlora"],-weights["shifted_qlora"])
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/p.REPORT
            with ZipFile(path,"w") as archive:
                archive.writestr("weights.json",json.dumps(record))
            p.load_report(path,self.names,[.1]*6)
            meta = dict(train=self.names,pair_scales=[.1]*6,gpu_sha256=q.checksum(path))
            stats = p.training_audit(path,meta)
            self.assertEqual(len(stats),24)
            self.assertAlmostEqual(stats.training_loss_decrease.mean(),.01)
            self.assertRaises(ValueError,p.training_audit,path,{**meta,"gpu_sha256":"wrong"})
            with ZipFile(path,"a") as archive:
                archive.writestr("unrelated",b"")
            self.assertRaises(ValueError,p.load_report,path,self.names,[.1]*6)
        for change in (lambda a: a["records"].pop(),
                       lambda a: a["records"][1].update(shifted=False),
                       lambda a: a["settings"].update(train=self.names[::-1]),
                       lambda a: a["settings"].update(outer_scored=True),
                       lambda a: a["records"][1].update(scale=.2),
                       lambda a: a["records"][2].update(weights=[[1]]),
                       lambda a: a["records"][3].update(final=float("nan")),
                       lambda a: a["settings"].update(steps=63)):
            bad = self.synthetic_report()
            change(bad)
            self.assertRaises(ValueError,p.readouts,bad,self.names,[.1]*6)

    def test_calibration_and_scale(self):
        x = self.rng.normal(size=(1,19,23))
        profiles, scales = p.pair_inputs(np.repeat(x,4,axis=0))
        np.testing.assert_allclose(scales,1.)
        np.testing.assert_allclose(profiles[0],x[0])
        self.assertRaises(ValueError,p.matrix,self.w+1.)

    def test_hosted_notebook_source(self):
        path = Path(__file__).resolve().parents[1]/"notebooks"/"30b_qlora_transfer.ipynb"
        cells = json.loads(path.read_text(encoding="utf8"))["cells"]
        code = ["".join(c["source"]) for c in cells if c["cell_type"]=="code"]
        for block in code:
            compile(block,str(path),"exec")
        self.assertLess(code[0].index("require_hosted()\nimport torch"),code[0].index("import torch"))
        self.assertIn('a["y"][:,list(train)]',code[-3])
        self.assertIn("trust_remote_code=False",code[-3])
        self.assertIn("use_safetensors=True","".join(code))


if __name__ == "__main__":
    unittest.main()
