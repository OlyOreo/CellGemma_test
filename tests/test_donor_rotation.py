"""CPU tests for the rotation plan, error pairing, report and embedded notebook."""
import ast
import contextlib
import csv
from dataclasses import asdict
import inspect
import io
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from brain_profiles import donor_rotation as r, qlora_diagnostics as d, qlora_pilot as q


def labels():
    names = [f"c{i}" for i in range(22)]
    names[0], names[12] = "ARX", "SOX2"
    return names


def records():
    """Vary error by condition and donor, with a gain entirely due to one condition."""
    out = {}
    for mode, s, seed, shifted in r.grid():
        curve = []
        ids = list(s.validation)
        base = [(i+1)*(s.validation_donor+1)/1000 for i in ids]
        zero = [x*1.25 for x in base]
        for step in d.STEPS_24:
            vals = [v*(1-step/128) if i == 12 and not shifted else v
                    for i, v in zip(ids,base)]
            curve.append(dict(step=step, train_ratio=1-step/128, condition_mse=vals, zero_mse=zero,
                              val_sse=sum(vals), zero_sse=sum(zero),
                              validation_ratio=math.sqrt(sum(vals)/sum(zero)), delta_weight=step/100,
                              embedding_drift=step/200))
        out[r.key26(mode,s,seed,shifted)] = dict(
            mode=mode, seed=seed, shifted=shifted, fold=s.fold, n_val=len(ids), calibration=.2,
            validation_donor=s.validation_donor+1, fit_donors=[i+1 for i in s.train_donors],
            condition_ids=ids, curve=curve)
    return out


def notebook():
    path = Path(__file__).resolve().parents[1]/"notebooks"/"26_donor_rotation.ipynb"
    return json.loads(path.read_text(encoding="utf8"))["cells"]


class Design(unittest.TestCase):
    def test_factorial_and_outer_exclusions(self):
        self.assertEqual(len({r.key26(*a) for a in r.grid()}), 96)
        self.assertEqual(len(r.rotations()), 12)
        visits = np.zeros(22, dtype=int)
        for orig in q.splits():
            rows = [s for s in r.rotations() if s.fold == orig.fold]
            self.assertEqual(rows[0], orig)
            self.assertEqual({s.validation_donor for s in rows}, set(range(4))-{orig.test_donor})
            for s in rows:
                self.assertEqual((s.train,s.validation,s.test), (orig.train,orig.validation,orig.test))
                self.assertEqual(set(s.train_donors), set(range(4))-{orig.test_donor,s.validation_donor})
                self.assertEqual(s.test_donor,orig.test_donor)
                self.assertFalse(set(s.train) & set(s.validation))
                self.assertFalse((set(s.train)|set(s.validation)) & set(orig.test))
                visits[list(s.validation)] += 1
        np.testing.assert_array_equal(visits, 3)

    def test_reject_local_runner(self):
        with patch("sys.platform", "win32"):
            for f in (r.run26,r.fit_rotations):
                with self.assertRaisesRegex(RuntimeError, "hosted"):
                    f(*[None]*len(inspect.signature(f).parameters))

    def test_omissions_remove_all_validation_appearances(self):
        tables = r.tables26(records(),labels())
        pairs = tables["paired_errors.csv"]
        self.assertEqual(len(pairs), 2640)
        self.assertEqual(len({(x["mode"],x["seed"],x["step"],x["condition"],x["donor"])
                              for x in pairs}), 2640)
        for row in tables["endpoint.csv"]:
            self.assertGreater(row["vs_frozen_pct"],0)
            self.assertEqual(row["without_pair_pct"],0)
            self.assertEqual(row["worst_omit_pct"],0)
            self.assertEqual(row["condition_omissions_won"],21)
            self.assertEqual(row["rotations_won"],3)
            self.assertEqual(row["fold_omissions_won"],3)
        rows = tables["comparisons.csv"]
        for row in rows:
            n = {"all":66, "original":22, "rotated":44, "omit_condition":63, "omit_pair":60,
                 "fold1_omit":12}.get(row["scope"])
            if n:
                self.assertEqual(row["n"],n)
            if row["step"] == 0:
                self.assertAlmostEqual(row["gain_frozen_pct"],0)
            if row["scope"] == "fold1_omit" and row["item"] == "SOX2":
                self.assertAlmostEqual(row["gain_frozen_pct"],0)
        self.assertEqual(len(tables["endpoint.csv"]),4)

    def test_original_subset_matches_24_at_every_step(self):
        data = records()
        old = {d.arm_id(m,s.fold,k,h): data[r.key26(m,s,k,h)]
               for m,s,k,h in r.grid() if s == q.splits()[s.fold]}
        expected = d.summarize(old)
        actual = {(p["mode"],p["seed"],p["step"]):p
                  for p in r.tables26(data,labels())["comparisons.csv"] if p["scope"]=="original"}
        for row in expected:
            got = actual[row["mode"],row["seed"],row["step"]]
            col = "shift_gain_frozen_pct" if row["shifted"] else "gain_frozen_pct"
            self.assertAlmostEqual(row["validation_vs_frozen_pct"], got[col], places=11)
            col = "shifted_rmse" if row["shifted"] else "matched_rmse"
            self.assertAlmostEqual(row["validation_rmse"], got[col], places=11)

    def test_reject_inconsistent_errors(self):
        data = records()
        first = next(iter(data))
        arm = data.pop(first)
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            r.paired_errors(data,labels())
        data[first] = arm
        arm["condition_ids"].reverse()
        with self.assertRaisesRegex(ValueError,"identity"):
            r.paired_errors(data,labels())
        arm["condition_ids"].reverse()
        point = arm["curve"][-1]
        point["condition_mse"][0] += .5
        with self.assertRaisesRegex(ValueError,"total"):
            r.paired_errors(data,labels())
        point["condition_mse"][0] = float("nan")
        with self.assertRaisesRegex(ValueError,"total"):
            r.paired_errors(data,labels())
        data = records()
        data[first]["curve"][0]["condition_mse"].reverse()
        with self.assertRaisesRegex(ValueError,"Frozen"):
            r.paired_errors(data,labels())
        data[first]["curve"].pop()
        with self.assertRaisesRegex(ValueError,"checkpoint"):
            r.paired_errors(data,labels())

    def test_progress_and_allowlisted_export(self):
        data = records()
        settings = r.settings26(labels(), {}, "simulated", {})
        self.assertEqual(settings["splits"],json.loads(json.dumps([asdict(s) for s in r.rotations()])))
        with tempfile.TemporaryDirectory() as folder:
            session = Path(folder)
            dest = session/"results"
            self.assertEqual(r.progress26(dest,settings),{})
            partial = dict(list(data.items())[:7])
            q.put_json(dest/"curves.json",partial)
            self.assertEqual(r.progress26(dest,settings),partial)
            with self.assertRaisesRegex(ValueError,"Settings"):
                r.progress26(dest,dict(settings,rank=4))
            with self.assertRaisesRegex(ValueError,"Incomplete"):
                r.package26(session)
            q.put_json(dest/"curves.json",data)
            q.put_json(dest/"timings.json",[])
            (dest/"unrelated.txt").write_text("never include")
            file,tables = r.package26(session)
            with ZipFile(file) as z:
                self.assertIsNone(z.testzip())
                self.assertEqual(tuple(z.namelist()),r.REPORT_FILES)
                for name,rows in tables.items():
                    self.assertEqual(len(list(csv.DictReader(io.StringIO(z.read(name).decode())))),len(rows))
                self.assertEqual(json.loads(z.read("curves.json")), data)
                self.assertFalse(json.loads(z.read("settings.json"))["outer_scored"])
            self.assertEqual(file,r.package26(session)[0])

    def test_embedded_functions_and_guards(self):
        cells = notebook()
        self.assertEqual(len(cells),len({c["id"] for c in cells}))
        source = {c["id"]:"".join(c["source"]) for c in cells if c["cell_type"]=="code"}
        orig = {}
        for module in (q,d,r):
            for node in ast.parse(inspect.getsource(module)).body:
                if isinstance(node,(ast.FunctionDef,ast.ClassDef)):
                    orig[node.name] = ast.dump(node)
        embedded = {}
        for name,block in source.items():
            compile(block,name,"exec")
            for node in ast.parse(block).body:
                if isinstance(node,(ast.FunctionDef,ast.ClassDef)):
                    self.assertNotIn(node.name,embedded)
                    embedded[node.name] = ast.dump(node)
                    self.assertEqual(embedded[node.name],orig[node.name],node.name)
        for name,fn in inspect.getmembers(r, inspect.isfunction):
            if fn.__module__ == r.__name__:
                self.assertIn(name,embedded)
        code = "\n".join(source.values())
        for token in ("drive.mount","git clone","userdata.get","torch.load(","save_file(",
                      "trust_remote_code=True",".test_donor", "def evaluate(", "import brain_profiles"):
            self.assertNotIn(token,code)
        self.assertEqual(code.count("trust_remote_code=False"),2)
        self.assertIn("use_safetensors=True",code)
        self.assertLess(code.index("\nrequire_hosted()"),code.index("subprocess.check_call"))
        self.assertIn("verify_snapshot_hashes(hashes)",source["runner"])
        self.assertIn("record_conditions=True",source["runner"])
        self.assertIn("files.download(str(report))",source["report"])
        ns = {}
        for name in ("input","rotations","objective","adapter","download","loader","embed","cache",
                     "measure","curve","records","pool","summary","settings","runner"):
            exec(source[name],ns)
        self.assertEqual(ns["grid"]()[0][1].fold,0)
        for key in ("REVISION","MODEL","SNAPSHOT","RANK","ALPHA","DROPOUT","LR","DECAY","CLIP",
                    "MICRO","PINNED","SEEDS","SHARDS"):
            self.assertEqual(ns[key],getattr(q,key))
        self.assertEqual(ns["tables26"](records(),labels()),r.tables26(records(),labels()))

    def test_actual_measurement_hook_with_scalar_stubs(self):
        # Exercise the exact condition recorder without torch or a model.
        class Tensor(np.ndarray):
            def double(self):
                return self.astype(float)
            def float(self):
                return self
            def mean(self,dim=None):
                return np.asarray(self).mean(axis=dim).view(Tensor)
            def square(self):
                return self**2
            def norm(self):
                return np.asarray(np.linalg.norm(self)).view(Tensor)
            def clamp_min(self,x):
                return self.clip(min=x)
        train = np.arange(6,dtype=float).reshape(3,2).view(Tensor)
        truth = np.array([[2.,4.],[1.,2.]]).view(Tensor)
        y = np.stack([train,train]).view(Tensor)
        weights = np.array([[1.,0.,0.],[0.,1.,0.]]).view(Tensor)
        layer = SimpleNamespace(weight=None)
        args = (SimpleNamespace(eval=lambda: None), SimpleNamespace(up=layer,down=layer),
                {"base":train}, {"base":truth}, y, y, truth, 1., None)
        with patch.dict(sys.modules,{"torch":SimpleNamespace(no_grad=contextlib.nullcontext)}), \
                patch.object(d,"replay",side_effect=lambda _,c:c["base"]), \
                patch.object(d,"objective",return_value=np.array(1.)), \
                patch.object(d,"movement",return_value={}), patch.object(d,"ridge",return_value=weights):
            legacy = d.measure(*args)
            recorded = d.measure(*args,record_conditions=True)
        self.assertEqual(recorded.pop("condition_mse"),[6.5,1.])
        self.assertEqual(recorded.pop("zero_mse"),[10.,2.5])
        self.assertEqual(recorded,legacy)

    def test_validation_donor_exclusion_for_every_role(self):
        class Array(np.ndarray):
            def mean(self,dim):
                return np.asarray(self).mean(axis=dim)
        for s in r.rotations():
            y = np.arange(4*22*2,dtype=float).reshape(4,22,2).view(Array)
            fit, measured = d.fold_data(y,s)
            y[s.test_donor] = np.nan
            y[:,list(s.test)] = np.nan
            fit2, measured2 = d.fold_data(y,s)
            np.testing.assert_array_equal(fit,fit2)
            np.testing.assert_array_equal(measured,measured2)
            y[s.validation_donor] = np.nan
            np.testing.assert_array_equal(fit,d.fold_data(y,s)[0])

    def test_simulated_interruption_and_resume_no_model_access(self):
        # Only the scheduling loop is real. GPU calls, activations and all fits are stubs.
        expected = records()
        gpu = SimpleNamespace(reset_peak_memory_stats=lambda:None, max_memory_allocated=lambda:0)
        fake_torch = SimpleNamespace(cuda=gpu, as_tensor=lambda y,device:y)
        placeholder = SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device=None)]))
        adapter = SimpleNamespace(reset=lambda:None)
        done = []
        mode = r.MODES[0]
        def stub(*args,record_conditions):
            self.assertTrue(record_conditions)
            s, seed, shifted = args[-3:]
            key = r.key26(mode,s,seed,shifted)
            if len(done)==3 and not aborted[0]:
                aborted[0]=True
                raise InterruptedError("simulated interruption")
            self.assertNotIn(key,done)
            done.append(key)
            return dict(expected[key])
        aborted = [False]
        settings = r.settings26(labels(), {}, "simulated", {})
        with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
            dest = Path(folder)/"results"
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            stack.enter_context(patch.dict(sys.modules,{"torch":fake_torch}))
            stack.enter_context(patch.object(r,"require_hosted",return_value=None))
            stack.enter_context(patch.object(r,"load_precision",return_value=(placeholder,adapter)))
            stack.enter_context(patch.object(r,"capture",return_value=None))
            stack.enter_context(patch.object(r,"fold_data",return_value=(None,None)))
            stack.enter_context(patch.object(r,"fit_curve",side_effect=stub))
            with self.assertRaises(InterruptedError):
                r.fit_rotations(mode,None,None,None,None,dest,r.progress26(dest,settings))
            data = r.progress26(dest,settings)
            self.assertEqual(len(data),3)
            for mode in r.MODES:
                r.fit_rotations(mode,None,None,None,None,dest,data)
            self.assertEqual(len(done),96)
            self.assertEqual(r.progress26(dest,settings),expected)
