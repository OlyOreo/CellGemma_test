"""Offline checks for audit counts, holdouts, and the Colab entry point."""
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse

from brain_profiles import diagnostics, neuronal as n, supervised_audit as sa, zero_shot as zs

PRIMARY, EXTERNAL = n.STUDIES
REV = "a" * 40


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.genes = ["GENE%04d" % i for i in range(1100)]
        self.dev = [t for t in self.genes if zs.partition(t) == "development"]
        self.test = [t for t in self.genes if zs.partition(t) == "holdout"]
        self.ref = SimpleNamespace(global_shift=dict.fromkeys(self.genes, 0.0),
                                   descriptions=dict.fromkeys(self.genes, "test"))
        self.coding = set(self.genes)

    def raw(self, study, cache=None):
        ts = self.dev[:10] + self.test[:3] if study == PRIMARY else self.dev[:12] + self.test[:1]
        rows = [(b, t) for b in [1, 2] for t in ["control"] + ts for _ in range(12)]
        obs = pd.DataFrame(rows, columns=["batch", "perturbation"]).astype("category")
        x = sparse.csr_matrix(np.ones((len(obs), len(self.genes)), dtype=np.int8))
        return x, obs, self.genes, "test"

    def audit(self, study, **kwargs):
        return sa.coverage(study, *self.raw(study)[:3], self.ref, self.coding, **kwargs)

    def history(self):
        old = self.root / "approach_a" / "benchmark_01"
        old.mkdir(parents=True)
        inputs = dict(selected=[self.dev[1], self.test[0]], revision=REV, hgnc_sha256="test")
        (old / "run.json").write_text(json.dumps(dict(mode="benchmark", inputs=inputs)))
        return old

    def test_coverage_and_units(self):
        table = self.audit(PRIMARY)
        info = table["summary"].iloc[0]
        self.assertEqual((info.targets, info.pairs, info.control_pools, info.controls_once), (13,26,2,24))
        self.assertEqual(info.multi_batch_targets, 13)
        self.assertEqual(table["thresholds"].described_targets.tolist(), [13,0,0])
        self.assertTrue(table["units"].distinct.isna().all())
        self.assertTrue((table["units"].status == "absent").all())

    def test_exclusions(self):
        a, b, c = self.genes[:3]
        labels = ["control","CONTROL", a, a, b, b, a+"_"+b, "BAD", c, None, a]
        obs = pd.DataFrame(dict(perturbation=labels, batch=[1]*10+[2], donor_id=["D1"]*9+[None,"unknown"]))
        x = np.ones((len(obs),len(self.genes)))
        x[3] = 0
        del self.ref.descriptions[b]
        report = sa.coverage(PRIMARY, x, obs, self.genes, self.ref, self.coding, min_cells=2)
        reasons = report["candidates"].set_index(["batch","target"]).reason
        self.assertEqual(reasons["1",a], "few_treated")
        self.assertEqual(reasons["1",b], "no_description")
        self.assertEqual(reasons["1","BAD"], "unverified_symbol")
        self.assertEqual(reasons["2",a], "few_controls")
        self.assertEqual(len(reasons), 5)
        self.assertEqual(report["reasons"].pairs.sum(), 5)
        self.assertEqual(report["label_qc"].groupby("class").cells.sum()["combination_or_nonstandard"], 1)
        donor = report["units"].set_index("kind").loc["donor"]
        self.assertEqual((donor.distinct, donor.missing, donor.status), (1,2,"verify provenance"))

    def test_invalid_inputs(self):
        x, obs, symbols, _ = self.raw(PRIMARY)
        with self.assertRaisesRegex(ValueError, "integer"):
            sa.coverage(PRIMARY, x*0.5, obs, symbols, self.ref, self.coding)
        obs.index = [0]*len(obs)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            sa.coverage(PRIMARY, x, obs, symbols, self.ref, self.coding)
        with self.assertRaises(ValueError):
            sa.run(self.root, self.root/"bad", min_cells=0)
        self.assertFalse((self.root/"bad").exists())

    def test_split(self):
        self.history()
        seen, history, warnings = sa.prior_runs(self.root/"approach_a")
        self.assertTrue(seen >= sa.PILOT)
        self.assertEqual((len(history), warnings), (1, []))
        audits = {s:self.audit(s) for s in n.STUDIES}
        result = sa.split_plan(audits, seen=seen)
        check = result["checks"].iloc[0]
        self.assertEqual((check.train_targets,check.validation_targets,check.holdout_targets), (8,2,2))
        self.assertEqual((check.shared_control_pools,check.exposed_holdouts,check.external_new), (2,1,2))
        plan = result["plan"]
        primary = plan[plan.study == PRIMARY]
        self.assertTrue((primary.groupby("target").role.nunique() == 1).all())
        self.assertFalse(set(primary[primary.role.isin(["validation","holdout"])].target) & seen)
        self.assertTrue((plan[plan.target == self.test[0]].role == "quarantine").all())
        self.assertTrue((primary[primary.target == self.dev[1]].role == "train").all())
        self.assertTrue((plan[plan.study == EXTERNAL].role.str.startswith("external_") |
                         (plan[plan.study == EXTERNAL].role == "quarantine")).all())
        for report in audits.values():
            report["candidates"] = report["candidates"].iloc[::-1]
        pd.testing.assert_frame_equal(plan, sa.split_plan(audits, seen=seen)["plan"])

    def test_missing_history_and_empty_plan(self):
        self.history()
        (self.root/"approach_a"/"benchmark_02").mkdir()
        self.assertTrue(sa.prior_runs(self.root/"approach_a")[2])
        tables = sa.split_plan({s:self.audit(s, min_cells=500) for s in n.STUDIES})
        self.assertTrue(tables["plan"].empty)
        self.assertEqual(tables["checks"].iloc[0].split_status, "missing split")

    def test_cache_integrity(self):
        cache = self.root/"new"
        old = self.root/n.STUDIES[PRIMARY]
        stamp = old.with_name(old.name + ".json")
        old.write_bytes(b"test")
        stamp.write_text(json.dumps({"sha256":"bad"}))
        sa.stage_cache(self.root, cache)
        self.assertFalse((cache/old.name).exists())
        stamp.write_text(json.dumps({"sha256":sa.digest(old)}))
        sa.stage_cache(self.root, cache)
        self.assertEqual((cache/old.name).read_bytes(), b"test")

    def test_notebook(self):
        self.history()
        before = {p:p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        notebook = Path("notebooks/05_supervised_data_audit.ipynb")
        cells = ["".join(c["source"]) for c in json.loads(notebook.read_text(encoding="utf8"))["cells"]
                 if c["cell_type"] == "code"]
        for cell in cells:
            compile(cell, "05", "exec")
        cells[1] = cells[1].replace("from IPython.display import display", "display = lambda *args: None")
        cells[1] = cells[1].replace('root05 = base05 / "brain_reference"', "root05 = test_root")
        ns = {"test_root": self.root}
        exec(cells[0], ns)
        ns.update(DRIVE=False, EXTRA_SEEN=self.dev[2].lower())
        with patch.dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(self.root/"plot")), \
                patch("matplotlib.pyplot.show"), patch("subprocess.check_call"), \
                patch("importlib.metadata.version", return_value="test"), \
                patch.object(diagnostics,"reference",return_value=(self.ref,None)) as fetch, \
                patch.object(n,"coding_genes",return_value=(self.coding,"test")), \
                patch.object(n,"public_study",side_effect=self.raw), redirect_stdout(StringIO()):
            for cell in cells[1:]:
                exec(cell, ns)
        fetch.assert_called_once_with(REV, controls=False)
        dest = ns["dest05"]
        manifest = json.loads((dest/"manifest.json").read_text())
        self.assertEqual(manifest["status"], "complete")
        self.assertEqual(manifest["plan_sha256"], sa.digest(dest/"plan.csv"))
        self.assertIn(self.dev[2], manifest["seen"])
        self.assertTrue((dest/EXTERNAL/"candidates.csv").is_file())
        self.assertTrue(all(p.read_bytes() == data for p,data in before.items()))
