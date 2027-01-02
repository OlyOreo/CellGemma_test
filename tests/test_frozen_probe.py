"""Offline coverage for the frozen probe. No Hub, GPU, Drive or human data."""
from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from brain_profiles import frozen_probe as fp

if __package__:
    from . import test_supervised as fixture
else:
    import test_supervised as fixture

s = fp.s


class FakeExtractor:
    device = "test"
    architecture = "fake"
    def __init__(self):
        self.closed = False

    def encode(self, texts):
        x = np.array([[1+int(c,16) for c in fp.fingerprint(t)[:9]] for t in texts],dtype=np.float32)
        return x, np.array(list(map(len,texts)))

    def close(self):
        self.closed = True


class ProbeTests(unittest.TestCase):
    def setUp(self):
        self.f = fixture.BaselineTests()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.root = self.f.root
        self.names = self.f.split["train"] + self.f.split["validation"]

    def test_masked_forward_no_generation(self):
        class Tensor(np.ndarray):
            def float(self):
                return self.astype(np.float32)
            def cpu(self):
                return self
            def numpy(self):
                return np.asarray(self)

        class Tokenizer:
            bos_token_id, pad_token_id = 800, 999
            def __call__(self, texts, **kwargs):
                assert kwargs == dict(add_special_tokens=False,truncation=False)
                return {"input_ids":[[1,2,3],[4]]}

        def backbone(input_ids, attention_mask, use_cache, return_dict):
            self.assertFalse(use_cache)
            self.assertTrue(return_dict)
            np.testing.assert_array_equal(attention_mask, [[1,1,1,1],[1,1,0,0]])
            np.testing.assert_array_equal(input_ids[1],[800,4,999,999])
            return SimpleNamespace(last_hidden_state=input_ids[...,None].view(Tensor))

        torch = SimpleNamespace(as_tensor=lambda x,device:x, inference_mode=nullcontext,
                                stack=lambda tensors:np.stack(tensors).view(Tensor))
        model = SimpleNamespace(device="cpu",base_model=backbone)
        x, lengths = fp.forward(torch, model, Tokenizer(), ["long","short"])
        np.testing.assert_array_equal(x,[[2.],[4.]])
        np.testing.assert_array_equal(lengths,[3,1])
        with self.assertRaisesRegex(ValueError,"out-of-context"):
            fp.pack(Mock(return_value={"input_ids":[[1]*16384]}), ["long"])

    def test_cache_resume_and_invalidation(self):
        cache = self.root/"cache"
        desc = self.f.ref.descriptions.copy()
        def call(versions=None):
            return fp.extract(cache,self.names,desc,versions or {},batch_size=4)
        failed = FakeExtractor()
        text1 = [desc[t] for t in self.names[:4]]
        failed.encode = Mock(side_effect=[failed.encode(text1), RuntimeError("stopped")])
        with patch.object(fp,"Extractor",return_value=failed), self.assertRaisesRegex(RuntimeError,"stopped"):
            call()
        self.assertTrue(failed.closed)
        with patch.object(fp,"Extractor",FakeExtractor):
            a, log = call()
            self.assertEqual(log.cached.tolist(),[True,False,False])
        with patch.object(fp,"Extractor",side_effect=AssertionError("Unexpected GPU load")):
            b, second = call()
            self.assertTrue(second.cached.all())
            np.testing.assert_equal(a,b)
        (cache/(log.key.iloc[1]+".npz")).write_bytes(b"partial")
        with patch.object(fp,"Extractor",FakeExtractor):
            _, repaired = call()
            self.assertEqual(repaired.cached.tolist(),[True,False,True])
            desc[self.names[0]] += " changed"
            _, changed = call()
            self.assertEqual(changed.cached.tolist(),[False,True,True])
            self.assertFalse(call({"torch":"changed"})[1].cached.any())
        with self.assertRaisesRegex(ValueError,"development"):
            fp.extract(cache,self.f.split["holdout"],desc,{})

    def test_centering_ignores_other_validation_rows(self):
        v = np.random.default_rng(5).normal(size=(12,12))
        w = fp.probe_weights(v,8)
        v[-1] *= 99
        changed = fp.probe_weights(v,8)
        np.testing.assert_allclose(w[:-1],changed[:-1])
        with self.assertRaisesRegex(ValueError,"collapsed"):
            fp.probe_weights(np.ones_like(v),8)

    def test_scores_masked_and_reproducible(self):
        _, plan = s.locked_plan(self.root)
        f = self.f
        data = s.aggregate(plan,*f.study()[:3],f.ref,set(f.genes))
        vectors = np.random.default_rng(77).normal(size=(12,16))
        reference = s.score(data,draws=s.DRAWS)["summary"].query("panel=='masked' and controls=='split'")
        result = fp.evaluate(data,vectors)
        first = result["summary"]
        self.assertEqual(len(first),4)
        self.assertEqual(set(first.controls),{"split"})
        self.assertEqual(set(first.panel),{"masked"})
        pd.testing.assert_frame_equal(first.loc[:2,reference.columns],reference.reset_index(drop=True))
        self.assertAlmostEqual(first.gain_text.iloc[3],first.rmse.iloc[2]-first.rmse.iloc[3])
        self.assertTrue(result["assignment"].query("model=='train_mean'").p_mc.eq(1).all())
        data.treated["validation"][:,:,f.genes.index(data.validation[0])] += 20
        other = fp.evaluate(data,vectors)
        for key in ["summary","specificity","assignment"]:
            pd.testing.assert_frame_equal(result[key],other[key])

    def test_notebook_and_early_failure(self):
        f = self.f
        nb = json.loads(Path("notebooks/07_frozen_representations.ipynb").read_text(encoding="utf8"))
        cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code"]
        for cell in cells:
            compile(cell,"07","exec")
        cells[0] = cells[0].replace("from IPython.display import display","display = lambda *args:None")
        cells[0] = cells[0].replace("DRIVE = True","DRIVE = False")
        cells[0] = cells[0].replace('root07 = base07 / "brain_reference"', "root07 = test_root")
        enter = f.stack.enter_context
        enter(patch.dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(self.root/"plot")))
        enter(patch("matplotlib.pyplot.show"))
        enter(patch("subprocess.check_call"))
        enter(patch("importlib.metadata.version",return_value="test"))
        enter(patch.object(s.n,"coding_genes",return_value=(set(f.genes),"abc")))
        enter(patch.object(s.diagnostics,"reference",return_value=(f.ref,None)))
        study = enter(patch.object(s.n,"public_study",return_value=f.study()))
        engine = FakeExtractor()
        engine.encode = Mock(wraps=engine.encode)
        init = enter(patch.object(fp,"Extractor",return_value=engine))
        ns = {"test_root":self.root}
        old = self.root/"supervised"/"baselines"/fp.rel.REFERENCE
        with redirect_stdout(StringIO()):
            s.run(self.root,old)
            before = {p:p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
            study.reset_mock()
            for cell in cells:
                exec(cell,ns)
        study.assert_called_once_with(s.STUDY,self.root/"supervised"/"cache")
        self.assertTrue(engine.closed)
        actual = [item for call in engine.encode.call_args_list for item in call.args[0]]
        self.assertEqual(actual,[f.ref.descriptions[t] for t in self.names])
        dest = ns["dest07"]
        info = json.loads((dest/"manifest.json").read_text())
        self.assertEqual(info["status"],"complete")
        self.assertIn("Verified all six",info["reference_check"])
        self.assertEqual(info["review_sha256"],s.digest(dest/"review.txt"))
        self.assertTrue(all(path.read_bytes()==raw for path,raw in before.items()))
        self.assertEqual(set(ns["tables07"]["validation_cases"].target),set(f.split["validation"]))
        self.assertEqual(len(ns["compare07"]),3)
        (old/"summary.csv").write_text("altered")
        init.reset_mock()
        with self.assertRaisesRegex(ValueError,"verification"):
            fp.run(self.root,self.root/"attempt",ns["env07"])
        init.assert_not_called()
