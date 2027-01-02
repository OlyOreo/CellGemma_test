"""Offline checks for calibration and strict separation from final validation."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from brain_profiles import calibration as c

if __package__:
    from . import test_representation_checks as fixture
else:
    import test_representation_checks as fixture

s = c.s


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.f = fixture.RepresentationChecks()
        self.addCleanup(self.f.doCleanups)
        self.f.setUp()
        self.root = self.f.root

    def test_partitions(self):
        names = self.f.data.train
        seen = []
        folds = []
        for train,held in c.partitions(names):
            self.assertFalse(set(train)&set(held))
            self.assertEqual(len(train)+len(held),len(names))
            seen.extend(held)
            folds.append({names[i] for i in held})
        self.assertEqual(sorted(seen),list(range(len(names))))
        rev = names[::-1]
        self.assertEqual(folds,[{rev[i] for i in t} for _,t in c.partitions(rev)])
        with self.assertRaisesRegex(ValueError,"development"):
            list(c.partitions(names+self.f.f.split["holdout"]))

    def test_inner_control_partitions(self):
        controls = {b:sparse.eye(13,format="csr") for b in s.BATCHES}
        ref = np.stack([s.n.expression(x.sum(axis=0)) for x in controls.values()])
        rotations,log = c.inner_controls(controls,ref)
        self.assertEqual(rotations.shape,(16,2,4,13))
        self.assertTrue(log.inner_per_arm.eq(6).all())
        self.assertFalse(np.any(rotations[:,0]*rotations[:,1]))
        np.testing.assert_array_equal(rotations[::2,0],rotations[1::2,1])
        np.testing.assert_array_equal(rotations[::2,1],rotations[1::2,0])
        with self.assertRaisesRegex(ValueError,"original training"):
            c.inner_controls(controls,ref+1)

    def test_objective_and_coefficients(self):
        # Orthogonal directions allow exact independent optima for the mean and adjustment.
        m = np.array([1.,0.,0.,0.])
        d = np.array([0.,1.,0.,0.])
        y = np.array([.25,.6,0.,1.])
        q = c.products
        terms = np.array([q(y,y),q(m,m),q(y,m),q(d,d),q(y,-d),q(m,-d),
                          q(d,d),q(y,d),q(m,d)])[None,None,None,:]
        fit = c.fit(terms)
        self.assertAlmostEqual(fit["mean"],.25,places=6)
        self.assertAlmostEqual(fit["frozen"],.6,places=6)
        self.assertEqual(fit["text"],0)
        direct = np.sqrt(np.mean((y-.3*m-.8*d)**2))
        self.assertAlmostEqual(c.loss(terms,.3,.8,"frozen"),direct)
        self.assertEqual(c.minimum(lambda t:1.),0.)
        self.assertEqual(c.minimum(lambda t:2-t),1.)

    def test_assignment_and_exact_ties(self):
        rng = np.random.default_rng(42)
        data = rng.normal(size=(4,4,128))
        permutations = np.array([[0,1,2,3],[1,2,3,0],[2,1,0,3]])
        result = c.reassignment(data,np.zeros((4,128)),data,permutations)
        self.assertEqual(result["p_mc"],.5)
        self.assertGreater(result["advantage"],0.)
        folder,meta = self.f.create_source()
        vectors = c.rc.read_cache(self.root,folder,meta,self.f.data)
        scores = c.validation(self.f.data,vectors,dict(mean=.61,text=0.,frozen=0.),folder)
        self.assertEqual(scores["contrasts"].iloc[0].gain,0.)
        self.assertEqual(scores["contrasts"].iloc[0].ties,4)
        self.assertTrue(scores["assignment"].p_mc.eq(1).all())

    def test_no_validation_feedback(self):
        source,_ = self.f.create_source()
        original = s.load_inputs
        runs = []
        for disturb in (False,True):
            dest = self.root/str(disturb)
            def load(*args,**kwargs):
                data = original(*args,**kwargs)
                if disturb:
                    data.treated["validation"][:] = 1e5
                    data.controls["split"][1][:] = -400.
                return data

            def stop(data,vectors,params,folder):
                meta = json.loads((dest/"manifest.json").read_text())
                self.assertEqual(meta["status"],"weights locked")
                self.assertEqual(meta["weights"],params)
                self.assertTrue((dest/"coefficients.csv").exists())
                runs.append(params)
                raise RuntimeError("Stop before scoring")

            with patch.object(s,"load_inputs",side_effect=load), patch.object(c,"validation",side_effect=stop), \
                    self.assertRaisesRegex(RuntimeError,"Stop before"), redirect_stdout(StringIO()):
                c.run(self.root,dest,run_id=source.name)
        self.assertEqual(runs[0],runs[1])

    def test_notebook(self):
        folder,_ = self.f.create_source()
        before = {p:p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        nb = json.loads(Path("notebooks/08_statistical_calibration.ipynb").read_text(encoding="utf8"))
        cells = ["".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"]=="code"]
        for cell in cells:
            compile(cell,"08","exec")
        cells[0] = cells[0].replace("from IPython.display import display","display = lambda *args: None")
        cells[0] = cells[0].replace("DRIVE = True","DRIVE = False").replace(c.SOURCE,folder.name)
        cells[0] = cells[0].replace('root08 = base08 / "brain_reference"', "root08 = test_root")
        enter = self.f.f.stack.enter_context
        enter(patch.dict(os.environ,MPLBACKEND="Agg",MPLCONFIGDIR=str(self.root/"plot")))
        enter(patch("matplotlib.pyplot.show"))
        enter(patch("subprocess.check_call"))
        enter(patch("importlib.metadata.version",return_value="test"))
        ns = {"test_root":self.root}
        with redirect_stdout(StringIO()):
            for cell in cells:
                exec(cell,ns)
        self.f.reader.assert_called_once_with(s.STUDY,self.root/"supervised"/"cache")
        dest = ns["dest08"]
        manifest = json.loads((dest/"manifest.json").read_text())
        self.assertEqual(manifest["status"],"complete")
        self.assertEqual(manifest["review_sha256"],s.digest(dest/"review.txt"))
        self.assertEqual(manifest["source_run"],folder.name)
        self.assertEqual(len(ns["tables08"]["scores"]),7)
        self.assertEqual(ns["tables08"]["folds"].overlap.sum(),0)
        self.assertTrue(ns["tables08"]["replay"].max_abs_diff.lt(1e-7).all())
        self.assertTrue(all(p.read_bytes()==old for p,old in before.items()))
