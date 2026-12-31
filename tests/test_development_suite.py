"""CPU-only synthetic checks. No secrets, subprocess calls to Codex, Hub or GPUs."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import numpy as np

from brain_profiles import dev19 as d, research_loop as loop


class DevelopmentTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(311)
        self.x = rng.normal(size=(4,19,97))+.8*rng.normal(size=(1,19,97))
        self.data = {}
        for k in d.KEYS:
            z = rng.normal(size=(19,38))
            z /= np.linalg.norm(z,axis=1,keepdims=True)
            self.data[k] = z@z.T
        self.update()

    def update(self):
        a = self.x.reshape(76,-1)
        self.data.update(moments=a@a.T/a.shape[1],means=a.mean(axis=1))

    def test_disjoint(self):
        seen = []
        for f in range(4):
            t,q,a,b = d.split(f)
            self.assertFalse(set(a)&set(b))
            self.assertFalse(set(t)&set(q))
            seen.extend(q)
        self.assertEqual(sorted(seen),list(range(19)))

    def test_outcomes_cannot_affect_training(self):
        for f in range(4):
            t,q,a,b = d.split(f)
            before = [d.weights(self.data,f,k) for k in d.BASES]
            scale = d.design(self.data,f)[-1]
            old = self.x.copy()
            self.x[:,q] *= 101
            self.x[b] -= 200
            self.update()
            for k,w in zip(d.BASES,before):
                np.testing.assert_allclose(w,d.weights(self.data,f,k),atol=1.e-9)
            self.assertAlmostEqual(d.design(self.data,f)[-1],scale)
            self.x = old
            self.update()

    def test_explicit_gene_decoder(self):
        # Compare the compressed Gram result with an explicit trained output basis.
        for f in range(4):
            t,q,a,b = d.split(f)
            source = self.x[a][:,t]
            source -= source.mean(axis=1,keepdims=True)
            z = source.mean(axis=0)
            scale = 2*np.sum(source[0]*source[1])/np.sum(source**2)
            _,_,vh = np.linalg.svd(z,full_matrices=False)
            w = d.weights(self.data,f,"layer42")
            pred = scale*w @ (z@vh[:4].T) @ vh[:4]
            pred -= pred.mean(axis=0)
            stats = d.stats(self.data,f,d.weights(self.data,f,"decoder4"))
            for j,row in zip(b,stats):
                y = self.x[j,q]
                y -= y.mean(axis=0)
                self.assertAlmostEqual(row["error"],np.mean((pred-y)**2)*len(q))
                grid = np.corrcoef(np.vstack([pred,y]))[:len(q),len(q):]
                self.assertAlmostEqual(row["matched"],np.trace(grid))

    def test_excluded_rows_are_removed_before_centering(self):
        t,q,a,b = d.split(0)
        cut = {(b[0],q[0])}
        w = d.weights(self.data,0,"layer42")
        before = d.stats(self.data,0,w,cut)
        self.x[b[0],q[0]] += 80
        self.update()
        after = d.stats(self.data,0,w,cut)
        self.assertEqual(before[0]["n"],len(q)-1)
        self.assertAlmostEqual(before[0]["error"],after[0]["error"])

    def test_bad_input_and_budget(self):
        self.assertRaises(ValueError,loop.check_choice,{"card":"other"},["allowed"])
        self.assertRaises(ValueError,loop.check_choice,{"card":"allowed","cmd":"extra"},["allowed"])
        self.assertRaises(ValueError,loop.run,None,None,13,"codex")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"broken.npz"
            np.savez(path,test=[1])
            self.assertRaises(ValueError,d.load,path)

    def test_resume_and_stop(self):
        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
            root = Path(tmp)
            cache = root/"dev19.npz"
            np.savez(cache,version=d.VERSION,**self.data)
            dest = root/"run"
            self.assertEqual(len(loop.run(cache,dest,3,"local")),3)
            self.assertEqual(len(loop.run(cache,dest,3,"local")),3)
            (dest/"STOP").touch()
            self.assertEqual(len(loop.run(cache,dest,5,"local")),3)
            (dest/"STOP").unlink()
            self.assertEqual(len(loop.run(cache,dest,5,"local")),5)
            self.assertRaises(ValueError,loop.run,cache,dest,6,"codex")

    def test_failed_planner_call_is_charged_to_budget(self):
        with tempfile.TemporaryDirectory() as tmp,redirect_stdout(io.StringIO()):
            root = Path(tmp)
            cache = root/"dev19.npz"
            np.savez(cache,version=d.VERSION,**self.data)
            dest = root/"run"
            with mock.patch.object(loop,"pick_codex",side_effect=TimeoutError) as call:
                self.assertRaises(TimeoutError,loop.run,cache,dest,1,"codex")
                self.assertEqual(loop.run(cache,dest,1,"codex"),[])
                self.assertEqual(call.call_count,1)

    def test_mock_structured_planner(self):
        def reply(args,**kw):
            self.assertIn("read-only",args)
            self.assertNotIn("OPENAI_API_KEY",kw["env"])
            self.assertNotIn("shell",kw)
            schema = json.loads((kw["cwd"]/"schema.json").read_text())
            name = schema["properties"]["card"]["enum"][0]
            (kw["cwd"]/"choice.json").write_text(json.dumps({"card":name}))
            return mock.Mock(returncode=0)
        with mock.patch.object(loop.sys,"platform","linux"),mock.patch.object(
                loop.shutil,"which",return_value="/simulated/codex"),mock.patch.object(
                loop.subprocess,"run",side_effect=reply):
            self.assertEqual(loop.pick_codex([],["ok"]),"ok")


if __name__=="__main__":
    unittest.main()
