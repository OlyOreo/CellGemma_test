"""No checkpoint loads, model training, network traffic or CUDA in these tests."""
import ast
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from brain_profiles import qlora_diagnostics as d, qlora_pilot as q

try:
    import torch
except ImportError:
    torch = None


def mock_records():
    records = {}
    for mode in d.MODES:
        for seed in d.SEEDS:
            for shifted in d.SHIFTS:
                for s in d.splits():
                    n = len(s.validation)
                    curve = []
                    for step in d.STEPS_24:
                        val = 1.-step/640 if not shifted and s.fold == 0 else 1.
                        curve.append(dict(step=step, train_ratio=1.-step/640, validation_ratio=val,
                                          val_sse=val**2*n, zero_sse=n, delta_weight=step*.01,
                                          embedding_drift=step*.001))
                    key = d.arm_id(mode, s.fold, seed, shifted)
                    records[key] = dict(fold=s.fold, n_val=n, seed=seed, shifted=shifted, curve=curve)
    return records


class Design(unittest.TestCase):
    def test_fixed_horizon(self):
        self.assertEqual(d.STEPS_24[:3], (0, 1, 2))
        self.assertEqual(d.STEPS_24[-1], 64)
        self.assertEqual(tuple(sorted(set(d.STEPS_24))), d.STEPS_24)
        self.assertEqual(d.splits(), q.splits())
        self.assertEqual(d.MODES, ("nf4", "bf16"))
        self.assertEqual(d.MIN_GAIN, q.MIN_GAIN)

    def test_guards_before_loading_or_fitting(self):
        with patch("sys.platform", "win32"):
            for f in (d.load_precision, d.fit_curve, d.capture, d.fit_precision, d.run_diagnostics,
                      d.package_report):
                with self.assertRaisesRegex(RuntimeError, "hosted"):
                    f(*[None]*len(inspect.signature(f).parameters))

    def test_reject_unpinned_shards(self):
        with self.assertRaises(ValueError):
            d.verify_snapshot_hashes({k: "0"*64 for k in q.SHARDS})

    def test_pool_by_condition(self):
        rows = d.summarize(mock_records())
        self.assertEqual(len(rows), 8*len(d.STEPS_24))
        n = len(d.splits()[0].validation)
        expected = ((.81*n+22-n)/22)**.5
        for row in rows:
            if row["step"] == 64:
                self.assertAlmostEqual(row["mean_train_gain_pct"], 10.)
                self.assertAlmostEqual(row["validation_rmse"], 1. if row["shifted"] else expected)
                self.assertEqual(row["folds_over_margin"], 0 if row["shifted"] else 1)
                self.assertEqual(row["folds_improved"], 0 if row["shifted"] else 1)

    def test_reject_incomplete_or_mismatched(self):
        records = mock_records()
        first = next(iter(records))
        rec = records.pop(first)
        with self.assertRaises(ValueError):
            d.summarize(records)
        records[first] = rec
        rec["curve"][0]["validation_ratio"] = 1.001
        with self.assertRaisesRegex(ValueError, "Frozen"):
            d.summarize(records)
        rec["curve"].pop()
        with self.assertRaisesRegex(ValueError, "Incorrect"):
            d.summarize(records)

    def test_embedded_functions_are_in_sync(self):
        path = Path(__file__).resolve().parents[1]/"notebooks"/"24_qlora_diagnostics.ipynb"
        cells = json.loads(path.read_text(encoding="utf8"))["cells"]
        self.assertEqual(len(set(c["id"] for c in cells)), len(cells))
        codes = {c["id"]: "".join(c["source"]) for c in cells if c["cell_type"] == "code"}
        definitions = {}
        for name, block in codes.items():
            compile(block, name, "exec")
            for node in ast.parse(block).body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    self.assertNotIn(node.name, definitions)
                    definitions[node.name] = ast.dump(node)
        originals = {}
        for module in [d, q]:
            tree = ast.parse(Path(module.__file__).read_text(encoding="utf8"))
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    originals[node.name] = ast.dump(node)
                    if module is d:
                        self.assertIn(node.name, definitions)
        for name in definitions:
            self.assertEqual(definitions[name], originals[name], name)
        source = "\n".join(codes.values())
        for token in ("drive.mount", "userdata.get", "torch.load(", "git clone", "trust_remote_code=True",
                      "split.test_donor", "def evaluate(", "def select(", "save_file("):
            self.assertNotIn(token, source)
        self.assertIn("use_safetensors=True", source)
        self.assertEqual(source.count("trust_remote_code=False"), 2)
        self.assertIn("files.download(str(report))", codes["report"])
        self.assertIn('("settings.json", "curves.json", "summary.json")', codes["runfn"])
        self.assertLess(source.index("\nrequire_hosted()"), source.index("subprocess.check_call"))

    def test_report_display_with_synthetic_curves(self):
        # Exercise the exact summary display cell without touching model code.
        import tempfile
        import contextlib
        from io import StringIO
        path = Path(__file__).resolve().parents[1]/"notebooks"/"24_qlora_diagnostics.ipynb"
        cell = next(c for c in json.loads(path.read_text(encoding="utf8"))["cells"] if c["id"]=="display")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"results"
            out.mkdir()
            q.put_json(out/"summary.json", dict(curves=d.summarize(mock_records())))
            scope = dict(json=json, session=Path(tmp), STEPS_24=d.STEPS_24, SEEDS=d.SEEDS)
            text = StringIO()
            with contextlib.redirect_stdout(text):
                exec("".join(cell["source"]), scope)
            self.assertEqual(text.getvalue().count("matched"), 4)
            self.assertEqual(text.getvalue().count("shifted"), 4)


@unittest.skipIf(torch is None, "Tensor arithmetic checks require PyTorch")
class Arithmetic(unittest.TestCase):
    def test_held_out_measurements_are_unread(self):
        for split in d.splits():
            y = torch.arange(4*22*3, dtype=torch.float64).reshape(4, 22, 3)
            a, b = d.fold_data(y, split)
            y[split.test_donor] = float("nan")
            y[:, list(split.test)] = float("nan")
            aa, bb = d.fold_data(y, split)
            torch.testing.assert_close(a, aa)
            torch.testing.assert_close(b, bb)
            y[split.validation_donor] += 999.
            torch.testing.assert_close(b, d.fold_data(y, split)[1])

    def test_norm_is_exact_and_zero_is_zero(self):
        a = torch.arange(22, dtype=torch.float64).reshape(2, 11)
        b = torch.arange(34, dtype=torch.float64).reshape(17, 2)
        out = d.movement(a, b, a)
        self.assertAlmostEqual(out["delta_weight"], (b @ a).norm().item()*d.ALPHA/d.RANK)
        self.assertEqual(out["down_drift"], 0.)
        self.assertEqual(d.movement(a, b*0, a)["delta_weight"], 0.)

    def test_replay_handles_order_bos_and_padding(self):
        # Pure arithmetic stub, no model or parameter updates.
        x = torch.tensor([[[80.], [1.], [3.], [50.]], [[40.], [4.], [5.], [6.]]])
        stub = SimpleNamespace(base_model=SimpleNamespace(layers=[lambda t, offset: t+offset],
                                                         norm=lambda t: 2*t))
        cache = dict(ids=[3, 7], blocks=[([7, 3], [3, 4], (x,), {"offset": 2.})])
        actual = d.replay(stub, cache)
        expected = torch.tensor([[14.], [8.]])
        self.assertEqual(d.verify_replay(expected, actual), 0.)
        with self.assertRaises(AssertionError):
            d.verify_replay(expected, actual+1.)
        with self.assertRaises(ValueError):
            d.verify_replay(expected, actual*float("nan"))
