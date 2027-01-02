"""Offline tests of the 07B replay and representation checks."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from brain_profiles import representation_checks as rc

if __package__:
    from . import test_supervised as fixture
    from .test_frozen_probe import FakeExtractor
else:
    import test_supervised as fixture
    from test_frozen_probe import FakeExtractor

s = rc.s


class RepresentationChecks(unittest.TestCase):
    def setUp(self):
        f = self.f = fixture.BaselineTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.root = f.root
        self.source = self.root/"supervised"/"frozen_probe"/"20261213T012345123456Z"
        enter = f.stack.enter_context
        enter(patch.object(s.n,"coding_genes",return_value=(set(f.genes),"abc")))
        enter(patch.object(s.diagnostics,"reference",return_value=(f.ref,None)))
        self.reader = enter(patch.object(s.n,"public_study",return_value=f.study()))
        enter(patch.multiple(rc, GAUSSIAN_DRAWS=5, TRAIN_SHUFFLES=8))
        state,plan = s.locked_plan(self.root)
        self.data = s.load_inputs(self.root,state,plan)
        self.panel = rc.Panel(self.data)

    def create_source(self):
        env = dict(packages={"transformers":"old","torch":"test","tokenizers":"cached"})
        with patch.object(rc.fp,"Extractor",FakeExtractor), redirect_stdout(StringIO()):
            rc.fp.run(self.root,self.source,env,batch_size=3)
        self.reader.reset_mock()
        self.f.stack.enter_context(patch.object(rc.fp,"Extractor",side_effect=AssertionError("GPU call")))
        return rc.source_run(self.root)

    def test_fast_errors_and_grid_equal_explicit(self):
        p = self.panel
        rng = np.random.default_rng(4)
        w = rng.normal(size=(len(self.data.validation),len(self.data.train)))
        pred = p.predict(w)
        direct = np.sqrt(((pred-p.truth)**2).mean(axis=2))
        np.testing.assert_allclose(direct,p.errors(w),atol=1e-12)
        grid = np.sqrt(((pred[:,None]-p.truth[None,:])**2).mean(axis=3)).mean(axis=2)
        np.testing.assert_allclose(p.grid(w),grid,atol=1e-12)
        desc = p.describe(w)
        self.assertAlmostEqual(desc["mse_gain_mean"],p.base.mean()-(direct**2).mean())
        self.assertAlmostEqual(p.describe(rc.matched(w,p,.03))["deviation_rms"],.03)
        np.testing.assert_allclose(p.describe(w)["rmse"],grid.diagonal().mean())

    def test_random_and_shuffle_reproduce_refit(self):
        rng = np.random.default_rng(23)
        x = rng.normal(size=(12,55))
        w = rc.dense_weights(x,8)
        np.testing.assert_allclose(w,rc.fp.probe_weights(x,8),atol=1e-12)
        idx = rng.permutation(8)
        perm = np.vstack((x[idx],x[8:]))
        np.testing.assert_allclose(w[:,idx],rc.fp.probe_weights(perm,8),atol=1e-12)
        with redirect_stdout(StringIO()):
            first = rc.simulations(self.panel,w,55,5,8)
            second = rc.simulations(self.panel,w,55,5,8)
        for a,b in zip(first,second):
            pd.testing.assert_frame_equal(a,b)
        matched = first[1].query("scale=='matched'")
        np.testing.assert_allclose(matched.deviation_rms,self.panel.describe(w)["deviation_rms"])

    def test_shape_and_paired_statistics(self):
        x = np.eye(8)
        desc = rc.geometry(x,"fixture")
        self.assertEqual(desc["rank"],7)
        self.assertAlmostEqual(desc["effective_rank"],7.)
        d = dict(frozen_ridge=np.full((4,4),4.),text_ridge=np.tile([3.,4.,5.,7.],(4,1)).T)
        result,coverage = rc.uncertainty(d,np.array([[0,1,2,3],[3,0,2,1]]),
                                         np.array([False,False,False,True]))
        self.assertEqual(result.wins.iloc[0],2)
        self.assertAlmostEqual(result.omit_one_min.iloc[0],0)
        self.assertAlmostEqual(result.omit_one_max.iloc[0],4/3)
        self.assertEqual(coverage.iloc[0].targets,1)

    def test_source_and_missing_chunk(self):
        folder,meta = self.create_source()
        newer = folder.parent/"20261213T022345123456Z"
        newer.mkdir()
        (newer/"manifest.json").write_text('{"status":"extracting"}')
        self.assertEqual(rc.source_run(self.root)[0],folder)
        self.assertEqual(rc.source_run(self.root,folder.name)[0],folder)
        with self.assertRaisesRegex(ValueError,"timestamp"):
            rc.source_run(self.root,"../wrong")
        changed = meta | {"target_order_sha256":"bad"}
        with self.assertRaisesRegex(ValueError,"ordering"):
            rc.read_cache(self.root,folder,changed,self.data)
        path = next((self.root/"supervised"/"frozen_cache").glob("*.npz"))
        path.unlink()
        with self.assertRaisesRegex(ValueError,"damaged"):
            rc.read_cache(self.root,folder,meta,self.data)
        self.assertFalse(path.exists())
        (folder/"validation_cases.csv").write_text("altered")
        with self.assertRaisesRegex(ValueError,"Checksum"):
            rc.source_run(self.root)

    def test_replay_rejects_changed_outcome(self):
        folder,meta = self.create_source()
        vectors = rc.read_cache(self.root,folder,meta,self.data)
        self.data.treated["validation"][1,0,-1] += 5.
        with self.assertRaisesRegex(ValueError,"reproduce"):
            rc.evaluate(self.data,vectors,folder,2,2)

    def test_notebook(self):
        self.create_source()
        before = {p:p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        nb = json.loads(Path("notebooks/07b_representation_checks.ipynb").read_text(encoding="utf8"))
        cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"]=="code"]
        for cell in cells:
            compile(cell,"07b","exec")
        cells[0] = cells[0].replace("from IPython.display import display","display = lambda *args: None")
        cells[0] = cells[0].replace("DRIVE = True","DRIVE = False")
        cells[0] = cells[0].replace('root07b = base07b / "brain_reference"', "root07b = test_root")
        enter = self.f.stack.enter_context
        enter(patch.dict(os.environ,MPLBACKEND="Agg",MPLCONFIGDIR=str(self.root/"plot")))
        enter(patch("matplotlib.pyplot.show"))
        enter(patch("subprocess.check_call"))
        enter(patch("importlib.metadata.version",return_value="new"))
        ns = {"test_root":self.root}
        with redirect_stdout(StringIO()):
            for cell in cells:
                exec(cell,ns)
        self.reader.assert_called_once_with(s.STUDY,self.root/"supervised"/"cache")
        dest = ns["dest07b"]
        info = json.loads((dest/"manifest.json").read_text())
        self.assertEqual(info["status"],"complete")
        self.assertEqual(info["review_sha256"],s.digest(dest/"review.txt"))
        self.assertTrue(all(p.read_bytes()==old for p,old in before.items()))
        self.assertEqual(info["source_run"],self.source.name)
        self.assertEqual(len(ns["tables07b"]["simulations"]),26)
        self.assertTrue(ns["tables07b"]["signed"].status.eq("ok").all())
        self.assertTrue((ns["tables07b"]["replay"].max_abs_diff<1e-7).all())
