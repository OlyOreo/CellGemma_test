"""Offline tests. No model loading, model training, Hub, GPU or user data."""
import ast
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from brain_profiles import qlora_pilot as q

try:
    import torch
except ImportError:
    torch = None


class Pilot(unittest.TestCase):
    def test_disjoint(self):
        parts = q.splits()
        self.assertEqual(len(parts), 4)
        self.assertEqual(sorted(i for s in parts for i in s.test), list(range(22)))
        self.assertEqual(sorted(s.test_donor for s in parts), list(range(4)))
        for s in parts:
            self.assertEqual(sorted(s.train+s.validation+s.test), list(range(22)))
            donors = [*s.train_donors, s.validation_donor, s.test_donor]
            self.assertEqual(sorted(donors), list(range(4)))
            self.assertEqual(len(s.train_donors), 2)

    def test_local_guard_precedes_all_actions(self):
        with patch("sys.platform", "win32"):
            with self.assertRaisesRegex(RuntimeError, "hosted"):
                q.run(None, None)
            with self.assertRaisesRegex(RuntimeError, "hosted"):
                q.load_gpu(None, None)
            with self.assertRaisesRegex(RuntimeError, "hosted"):
                q.download(None)
            with self.assertRaisesRegex(RuntimeError, "hosted"):
                q.select(*([None]*8))

    def test_no_silent_model_download_or_drift(self):
        self.assertTrue(all(k.endswith(".json") for k in q.PINNED))
        self.assertTrue(all(k.endswith(".safetensors") for k in q.SHARDS))
        self.assertEqual(len(q.REVISION), 40)
        notebook = Path(__file__).resolve().parents[1]/"notebooks"/"23_qlora_pilot.ipynb"
        cells = json.loads(notebook.read_text(encoding="utf8"))["cells"]
        blocks = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
        defs = {}
        for src in blocks:
            for node in ast.parse(src).body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    defs[node.name] = ast.dump(node)
        for node in ast.parse(Path(q.__file__).read_text(encoding="utf8")).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                self.assertEqual(defs[node.name], ast.dump(node))
        joined = "\n".join(blocks)
        self.assertLess(joined.index("\nrequire_hosted()"), joined.index("subprocess.check_call"))
        for token in ["drive.mount", "trust_remote_code=True", "torch.load(", "userdata.get", "git clone"]:
            self.assertNotIn(token, joined)
        self.assertIn("use_safetensors=True", joined)
        self.assertIn('("settings.json", "training.json", "scores.json")', blocks[-1])
        self.assertIn("files.download(str(report))", blocks[-1])
        self.assertEqual(joined.count("trust_remote_code=False"), 2)

    def test_early_stopping_margin(self):
        self.assertTrue(q.improve(1., 1.-2*q.MIN_GAIN))
        self.assertFalse(q.improve(1., 1.-q.MIN_GAIN/2))
        self.assertFalse(q.improve(1., float("nan")))
        with self.assertRaises(ValueError):
            q.ratio(1, 0)

    def test_aggregation(self):
        rows = {name: [dict(sse=len(s.test)*scale, reference_sse=len(s.test),
                            n=len(s.test), fold=s.fold) for s in q.splits()]
                for name, scale in [("frozen", 1.), ("seed", .81)]}
        score = q.aggregate(rows)
        self.assertAlmostEqual(score["seed"]["pct_vs_frozen"], 10.)
        self.assertEqual(score["seed"]["folds_beating_frozen"], 4)
        rows["seed"].pop()
        with self.assertRaises(ValueError):
            q.aggregate(rows)


@unittest.skipIf(torch is None, "Optional numerical checks use PyTorch")
class Arithmetic(unittest.TestCase):
    def test_objective_is_direct_leave_out(self):
        rng = np.random.default_rng(55)
        x = torch.tensor(rng.normal(size=(6, 10)), dtype=torch.float64)
        y = torch.tensor(rng.normal(size=(2, 6, 11)), dtype=torch.float64)
        numerator, denom = 0., 0.
        for i in range(len(x)):
            ix = [j for j in range(len(x)) if j != i]
            w = q.ridge(x[ix], x[[i]])
            self.assertLess(abs(float(w.sum())), 1e-12)
            for d in range(2):
                pred = .3*(w @ y[d, ix])
                measured = y[1-d, i]-y[1-d, ix].mean(dim=0)
                numerator += float(((pred-measured)**2).sum())
                denom += float((measured**2).sum())
        self.assertAlmostEqual(float(q.objective(x, y, .3)), numerator/denom, places=12)

    def test_reserved_outcomes_cannot_affect_training_data(self):
        y = torch.arange(4*22*5, dtype=torch.float64).reshape(4, 22, 5)
        s = q.splits()[0]
        x = q.split_train(y, s, False)
        y[[s.validation_donor, s.test_donor]] += 100
        y[:, list(s.validation+s.test)] -= 1e6
        torch.testing.assert_close(q.split_train(y, s, False), x)
        self.assertTrue((x != q.split_train(y, s, True)).all())
        self.assertEqual(float(q.calibration(x)), 1.)

    def test_query_batch_does_not_set_the_centroid(self):
        z = torch.arange(27, dtype=torch.float64).reshape(9, 3)+1
        w = q.ridge(z[:5], z[5:])
        w2 = q.ridge(z[:5], z[5:6])
        torch.testing.assert_close(w[:1], w2)
