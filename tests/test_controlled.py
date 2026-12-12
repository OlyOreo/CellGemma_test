"""Offline checks of notebook 04, including the reported five-target matrices."""
from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from brain_profiles import controlled as ct, neuronal, short_decode as sd, zero_shot as zs


class FakeEngine:
    identity = {"model": "synthetic"}

    def __init__(self, *args):
        self.calls = []

    def decode(self, prompt, trial, label):
        self.calls.append(trial)
        ids = [trial.seed if trial.do_sample else 0] * trial.steps
        text = " ".join(("+" if i % 2 else "-") + f"TEST{i:04d}" for i in range(trial.steps//2))
        return dict(text=text, ids=ids, input_tokens=100, generated=len(ids),
                    complete=False, stop_reason="prefix_stop", elapsed_s=1.0,
                    tokens_s=trial.steps, peak_gib=0, gpu_pct=None)


class TestControlled(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        demo, self.ref = neuronal.demo()
        self.cases = []
        for target, offset in [("HACD2", 0), ("KIF1A", 200)]:
            self.ref.descriptions[target] = "Mock " + target
            for ex in demo:
                ex = replace(ex, target=target)
                _, baseline = zs.prepare(ex, self.ref)
                delta = np.zeros_like(baseline)
                # Separate ranks enough to survive float32 rounding on subtraction.
                magnitudes = np.linspace(.01, .001, 100)
                delta[offset:offset+200:2] = -magnitudes
                delta[offset+1:offset+200:2] = magnitudes
                self.cases.append(replace(ex, measured=baseline+delta))
        self.active = {(e.sample, e.target): e for e in self.cases}
        self.engine = FakeEngine()

    def test_observed_matrices(self):
        m100 = [[0,0,0,1,2],[2,1,2,2,1],[0,0,0,1,2],[2,2,1,4,10],[4,0,2,5,7]]
        m200 = [[1,4,1,4,5],[4,2,6,5,7],[7,2,2,3,7],[11,6,5,12,21],[6,5,7,9,15]]
        for matrix, expected in [(m100, (12,10.2,38)), (m200, (32,31.4,54))]:
            out = ct.assignment(matrix)
            self.assertEqual(out["assignments"], 120)
            self.assertEqual((out["matched"],out["shuffle_mean"],out["tying_or_beating"]), expected)
        self.assertEqual(ct.assignment(np.ones((5,5)))["tail"], 1.)
        with self.assertRaises(ValueError):
            ct.assignment(np.ones((12,12)))

    def test_rank_grid_matches_each_batch_once(self):
        rows = []
        for e in self.cases:
            offset = 0 if e.target == "HACD2" else 200
            text = " ".join(("+" if i%2 else "-") + e.genes[i] for i in range(offset,offset+200))
            rows.append(dict(sample=e.sample, target=e.target, condition="a", text=text, complete=True))
        both = rows + [dict(r,condition="b") for r in rows]
        out = ct.ranking_tables(self.active, self.ref, both, (50,100))
        self.assertEqual(out["assignment"].matched.tolist(), [400,400,800,800])
        self.assertTrue((out["case_scores"].other_mean == 0).all())
        self.assertTrue((out["overlap"].overlap == 1).all())
        self.assertTrue(ct.ranking_tables(self.active, self.ref, rows[:-1], (50,))["matrices"].empty)
        rows[0]["complete"] = False
        out = ct.ranking_tables(self.active, self.ref, rows, (100,))
        self.assertTrue(out["matrices"].empty)
        self.assertEqual(out["case_scores"].hits.isna().sum(), 1)
        with self.assertRaisesRegex(ValueError, "repeated"):
            ct.ranking_tables(self.active, self.ref, rows+rows, (50,))

    def test_probe_is_fresh_and_session_bound(self):
        for dest in ("a","b"):
            results = sd.run_trials(self.active, self.ref, self.engine, "probe", self.root/dest)
            self.assertEqual(sum(r["generated"] for r in results), 448)
            self.assertEqual(ct.prefix_checks(results).identical.tolist(), [True, True, False, False, True, True])
            self.assertEqual(len(list((self.root/dest/"calls").glob("*.json"))), 7)
        self.assertEqual(len(self.engine.calls), 14)
        results[1]["session"] = "old"
        with self.assertRaises(ValueError):
            ct.prefix_checks(results)

    def test_resume_and_revision_isolation(self):
        with redirect_stdout(StringIO()):
            sd.run_trials(dict(list(self.active.items())[:1]), self.ref, self.engine, "panel", self.root/"a")
            results = sd.run_trials(self.active, self.ref, self.engine, "panel", self.root/"b")
            self.assertEqual(sum(r["cached"] for r in results), 3)
            self.assertEqual(len(self.engine.calls), 12)
            self.engine.identity = {"model": "new"}
            sd.run_trials(self.active, self.ref, self.engine, "panel", self.root/"c")
            self.assertEqual(len(self.engine.calls), 24)
            sd.run_trials(self.active, self.ref, self.engine, "panel", self.root/"d", reuse=False)
            self.assertEqual(len(self.engine.calls), 36)

    def test_actual_stopping_callback_with_fake_tensor_and_model(self):
        trial = sd.PROBE[-1]
        sd.validate_budget(4864, trial)
        with self.assertRaises(ValueError):
            sd.validate_budget(4865, trial)
        torch = MagicMock()
        torch.inference_mode = nullcontext
        torch.full = lambda shape, value, **kw: value
        torch.cuda.max_memory_allocated.return_value = 2**30
        torch.cuda.utilization.return_value = 45
        progress = MagicMock()
        progress.return_value.__enter__.return_value.n = 0
        tok = Mock(eos_token_id=1, pad_token_id=0)
        tok.return_value.to.return_value = dict(input_ids=np.ones((1, 10)))
        tok.decode.return_value = "+TEST0000"
        tok.convert_tokens_to_ids.return_value = 2

        def generate(input_ids, stopping_criteria, **kw):
            self.assertEqual(kw["max_new_tokens"], 11520)
            for i in range(1, 66):
                if stopping_criteria[0](SimpleNamespace(shape=(1, 10+i), device="cpu"), None):
                    return np.full((1, 10+i), 4)
            self.fail("Prefix stop was ignored")

        engine = sd.CellGemmaEngine.__new__(sd.CellGemmaEngine)
        engine.generator = SimpleNamespace(model=SimpleNamespace(device="cpu", generate=generate),
                                           tokenizer=tok)
        mods = {"torch": torch, "tqdm.auto": SimpleNamespace(tqdm=progress),
                "transformers": SimpleNamespace(StoppingCriteria=object, StoppingCriteriaList=list)}
        with patch.dict("sys.modules", mods):
            row = engine.decode("test", trial, "short probe")
        self.assertEqual((row["generated"],row["stop_reason"],row["gpu_pct"]), (64,"prefix_stop",45))

    def test_notebook_all_modes(self):
        folder = self.root/"benchmark_01"
        text = " ".join(("+" if i%2 else "-") + f"TEST{i:04d}" for i in range(200))
        self.ref.generator.generate = Mock(return_value=zs.Generation(text+" -", False))
        zs.run(self.cases, self.ref, folder)
        cfg = dict(mode="benchmark", partition="development", token_limit=8192, seed_list=[42],
                   generator=self.ref.generator.identity, decoder=self.ref.decoder.identity,
                   inputs={"revision":"synthetic"})
        (folder/"run.json").write_text(json.dumps(cfg))
        before = {p:p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        nb = json.loads(Path("notebooks/04_controlled_transfer.ipynb").read_text(encoding="utf8"))
        cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code"]
        for source in cells:
            compile(source, "04", "exec")
        cells[1] = cells[1].replace("from IPython.display import display","display = lambda *args: None")
        cells[1] = cells[1].replace('root04 = base / "brain_reference" / "approach_a"', "root04 = test_root")
        for mode, filename in [("replay","replay_assignment"),("probe","prefix_checks"),("panel","panel_overlap")]:
            ns = {"test_root": self.root}
            exec(cells[0],ns)
            ns.update(MODE=mode, STUDY="SIM", DRIVE=False)
            with patch("subprocess.check_call"), patch("importlib.metadata.version",return_value="test"), \
                    patch.object(ct.diag,"reference",return_value=(self.ref,None)), \
                    patch.object(ct.diag,"restore",return_value=(self.cases,[])), \
                    patch.object(sd,"CellGemmaEngine", FakeEngine), redirect_stdout(StringIO()):
                for cell in cells[1:]:
                    exec(cell,ns)
            dest = ns["dest04"]
            self.assertTrue((dest/(filename+".csv")).is_file())
            self.assertEqual(json.loads((dest/"manifest.json").read_text())["status"], "finished")
            self.assertEqual((dest/"calls").exists(), mode!="replay")
        self.assertTrue(all(p.read_bytes()==content for p,content in before.items()))
