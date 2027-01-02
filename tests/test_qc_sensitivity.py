"""Offline regression tests for validation-only QC sensitivity."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse

from brain_profiles import qc_sensitivity as q


class SensitivityTests(unittest.TestCase):
    def test_thresholds(self):
        x = np.ones((5, 2001), dtype=int)
        x[:, 0] = [3, 5, 352, 353, 1]
        x[-1, -1] = 0
        masks = q.filters(sparse.csr_matrix(x), ["MT-A"] + ["A"] * 2000)
        self.assertEqual(masks["literal"].tolist(), [True, False, False, False, False])
        self.assertEqual(masks["alternative"].tolist(), [True, True, True, False, False])
        self.assertEqual(masks["genes_only"].sum(), 4)
        self.assertEqual(masks["mito_only"].sum(), 4)

    def test_release_and_panel_guards(self):
        with TemporaryDirectory() as temp:
            p = Path(temp) / "fake"
            p.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "differs"):
                q.run(p, temp)
            with self.assertRaisesRegex(ValueError, "panels.csv"):
                q.panel_inputs(None, [], [], p)
            with self.assertRaisesRegex(ValueError, "release labels"):
                q.recover(pd.DataFrame(index=["CONTROL"]))

    def test_random_removals_match_direct_sampling(self):
        x = sparse.csr_matrix(np.random.default_rng(2).poisson(2, size=(120, 40)))
        meta = pd.DataFrame([(b, t) for b in "1234" for t in "ABC" for _ in range(10)],
                            columns=["batch", "target"])
        keep = np.arange(len(meta)) % 4 != 0
        masks = dict(baseline=np.ones(len(meta), bool), literal=np.zeros(len(meta), bool),
                     alternative=keep, genes_only=keep, mito_only=keep)
        panels = {"subset": np.arange(23)}
        with patch.object(q.s, "DRAWS", 30):
            tables = q.evaluate(x, meta, masks, panels, repeats=2)
            with self.assertRaisesRegex(ValueError, "replay mismatch"):
                q.evaluate(x, meta, masks, panels, replay=True, repeats=1)
        self.assertEqual(len(tables["agreement"]), 4)
        self.assertEqual(len(tables["components"]), 4)
        self.assertEqual(len(tables["omit_lane"]), 16)
        rng = np.random.default_rng(q.SEED)
        orig = q.groups(meta, masks["baseline"])
        for i in range(2):
            draw = {k: np.setdiff1d(idx, rng.choice(idx, (~keep[idx]).sum(), replace=False))
                    for k, idx in sorted(orig.items())}
            for method in q.REPLAY:
                v = q.m.profiles(x, draw, method)[:, :, :23]
                r = tables["random_removals"]
                observed = r[(r.draw == i) & (r.method == method)].gap.item()
                self.assertAlmostEqual(observed, q.quick_gap(v), places=10)
        masks["alternative"][:10] = False
        with self.assertRaisesRegex(ValueError, "emptied"):
            q.evaluate(x, meta, masks, panels)

    def test_notebook_syntax(self):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "12_qc_sensitivity.ipynb"
        for cell in json.loads(path.read_text(encoding="utf8"))["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), str(path), "exec")
