import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from scipy import sparse

from brain_profiles import diagnostics as d, neuronal as n, zero_shot as z


class TestSavedDiagnostics(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cases, self.bundle = n.demo()
        self.cfg = dict(mode="benchmark", partition="development", token_limit=8192, seed_list=[42],
                        generator=self.bundle.generator.identity, decoder=self.bundle.decoder.identity,
                        inputs={"revision": "simulated"})
        text = " ".join(("+" if i % 2 else "-") + g for i, g in enumerate(self.cases[0].genes[:200]))
        self.bundle.generator.generate = Mock(return_value=z.Generation(text+" +TEST0001 +OTHER - +TEST0200", False))
        self.run_saved("01")
        self.run_saved("02")
        self.run_saved("03", 1)
        self.bundle.generator.generate = Mock(side_effect=AssertionError("unexpected generation"))
        self.bundle.decoder.reconstruct = Mock(side_effect=AssertionError("unexpected decoding"))

    def run_saved(self, stamp, size=2):
        path = self.root / ("benchmark_" + stamp)
        z.run(self.cases[:size], self.bundle, path)
        (path / "run.json").write_text(json.dumps(self.cfg))

    def test_retries_and_partial_fields(self):
        before = {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        runs, rows, issues = d.inventory(self.root, "SIM")
        self.assertEqual(len(rows), 5)
        self.assertEqual(rows.key.nunique(), 2)
        self.assertTrue(issues.empty)
        cfg, selected = d.select(self.root, runs, rows)
        self.assertEqual(selected.run.unique().tolist(), ["benchmark_02"])
        ranks, baselines, pairs = d.evaluate(self.root, cfg, selected, self.cases, self.bundle)
        self.assertEqual(len(baselines), 2)
        self.assertEqual(len(pairs), 1)
        self.assertTrue((ranks.status == "truncated").all())
        self.assertTrue((ranks[["used_down", "used_up"]] == 100).all().all())
        self.assertTrue((ranks[["outside_panel", "repeated", "malformed"]] == 1).all().all())
        self.assertEqual(before, {p: p.read_bytes() for p in self.root.rglob("*") if p.is_file()})
        self.bundle.descriptions["MOCK"] = "changed"
        with self.assertRaisesRegex(ValueError, "Prompt mismatch"):
            d.evaluate(self.root, cfg, selected, self.cases, self.bundle)

    def test_damaged_files_and_holdout(self):
        (self.root/"benchmark_03"/"run.json").write_text(json.dumps(dict(self.cfg, partition="holdout")))
        (self.root/"benchmark_02"/"scores.csv").unlink()
        next((self.root/"generations").glob("*.json")).write_text("{")
        runs, rows, issues = d.inventory(self.root, "SIM")
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(issues), 2)
        self.assertEqual(runs.run.tolist(), ["benchmark_01"])
        with self.assertRaises(ValueError):
            d.select(self.root, runs, rows, "benchmark_03")
        with self.assertRaises(ValueError):
            d.inventory(self.root, "SIM", seed=1)

    def test_mixed_status_does_not_drop_complete_last_symbol(self):
        _, rows, _ = d.inventory(self.root, "SIM")
        r = rows[rows.run == "benchmark_01"].iloc[0]
        path = self.root / "generations" / (r.key + ".json")
        data = json.loads(path.read_text())
        path.write_text(json.dumps(dict(data, complete=True)))
        score = self.root / "benchmark_01" / "scores.csv"
        old = pd.read_csv(score)
        old.loc[old.key == r.key, "status"] = "complete"
        old.to_csv(score, index=False)
        runs, history, issues = d.inventory(self.root, "SIM")
        self.assertFalse(issues.empty)
        cfg, selected = d.select(self.root, runs, history, "benchmark_01")
        ranks, _, _ = d.evaluate(self.root, cfg, selected, self.cases, self.bundle)
        self.assertEqual(dict(zip(ranks.status, ranks.used_up)), {"complete": 101, "truncated": 100})

    def test_exact_signed_hits(self):
        x = np.arange(-100, 101)
        self.assertEqual(d._hits(d._signed(x, 50), d._signed(x, 50)), 100)
        self.assertEqual(d._hits(d._signed(x, 50), d._signed(-x, 50)), 0)
        self.assertTrue(np.isnan(d._hits(d._signed(x, 101), d._signed(x, 50))))

    def test_restore_and_shared_features(self):
        genes = self.cases[0].genes
        obs = pd.DataFrame(dict(batch=["a", "a", "b", "b"],
                                perturbation=["control", "MOCK", "CONTROL", "MOCK"]))
        matrix = sparse.csr_matrix(np.ones((4, len(genes))))
        inputs = dict(hgnc_sha256="test", dataset_checksum="public", passing_rows=4,
                      shared_features=len(genes), selected=["MOCK"])
        cfg = dict(inputs=inputs, min_features=1, min_cells=1, max_targets=1)
        with patch.object(n, "coding_genes", return_value=(set(genes), "test")), \
                patch.object(n, "public_study", return_value=(matrix, obs, genes, "public")):
            cases, singles = d.restore(self.root, "GSE124703", cfg, self.bundle)
            inputs["dataset_checksum"] = "different"
            with self.assertRaisesRegex(ValueError, "checksum"):
                d.restore(self.root, "GSE124703", cfg, self.bundle)
        ctrl = dict(genes=genes[:2], cells=[dict(expression=[1, 0])])
        profiles = d.input_profiles(cases, singles, ctrl)
        self.assertEqual(len(profiles), 5)
        self.assertTrue((profiles.genes == 2).all())
        self.assertEqual(profiles.zero_percent.iloc[0], 50)

    def test_notebook_report(self):
        nb = json.loads(Path("notebooks/03_transfer_diagnostics.ipynb").read_text(encoding="utf8"))
        cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
        for cell in cells:
            ast.parse(cell)
        ns = {"__name__": "__main__"}
        exec(cells[0], ns)
        # Exercise the complete analysis and export against a temporary cache without Colab.
        setup = cells[1].replace("from IPython.display import display", "display = lambda *args: None")
        setup = setup.replace('saved_root = base / "brain_reference" / "approach_a"', "saved_root = test_root")
        ns.update(DRIVE=False, STUDY="SIM", test_root=self.root)
        with patch.object(d, "reference", return_value=(self.bundle, None)), \
                patch.object(d, "restore", return_value=(self.cases, [])), \
                patch("importlib.util.find_spec", side_effect=lambda name: name != "matplotlib" or None), \
                patch("shutil.which", return_value=None):
            exec(setup, ns)
            for cell in cells[2:]:
                exec(cell, ns)
        self.assertTrue((ns["dest"]/"rank_truncated.csv").exists())
        self.assertFalse((ns["dest"]/"rank_complete.csv").exists())
        self.assertEqual(json.loads((ns["dest"]/"manifest.json").read_text())["unique_keys"], 2)
