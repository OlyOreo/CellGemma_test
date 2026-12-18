"""Synthetic checks of label isolation and the whole-description randomization."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from brain_profiles import unseen_condition as u


def example():
    rng = np.random.default_rng(46)
    docs = {k: k + "\n" + k + " functional " + term
            for k, term in zip("ABCDE", ["ONE", "ONE", "TWO", "TWO", "SINGLE"])}
    sim = u.describe(list(docs), docs)
    proto = rng.normal(size=(3,220))
    y = proto[[0,0,1,1,2]] + rng.normal(size=(8,5,220)) * .3
    coverage = pd.DataFrame([(i+1, lane) for i, lanes in enumerate(["AB","AC","BC","BC"])
                             for lane in lanes], columns=["donor","batch"])
    return y, coverage, sim


class UnseenTests(unittest.TestCase):
    def test_features_and_unrepresented_label(self):
        y, c, sim = example()
        w = u.transfer_weights(sim)
        np.testing.assert_array_equal(w[4], 0)
        self.assertEqual(sim[1,0], 1)
        self.assertEqual(sim[1,2], 0)
        models, _ = u.predictors(next(u.dp.folds(y,c,False))[2],w)
        np.testing.assert_array_equal(models["kg_ridge"][4],models["shrunk_mean"][4])
        with self.assertRaises(ValueError):
            u.describe(list("ABC"),dict(A="changed format"))
        with self.assertRaises(ValueError):
            u.predictors(y[:3],np.eye(5))

    def test_held_rows_cannot_change_own_prediction(self):
        y, c, sim = example()
        w = u.transfer_weights(sim)
        for strict in (True, False):
            for i,(d,lane,x,truth) in enumerate(u.dp.folds(y,c,strict)):
                models, scales = u.predictors(x,w)
                altered = y.copy()
                altered[(c.donor==d) | (c.batch==lane)] += 17
                altered[:,1] -= 1e4
                other = list(u.dp.folds(altered,c,strict))[i]
                fitted, scale = u.predictors(other[2],w)
                for name in models:
                    np.testing.assert_allclose(models[name][1],fitted[name][1],atol=1e-11)
                np.testing.assert_array_equal(scales[1],scale[1])
                self.assertFalse(np.array_equal(other[3],truth))

    def test_direct_kernel_solve_and_inner_scales(self):
        y,c,sim=example()
        x=next(u.dp.folds(y,c,False))[2]
        models, scales=u.predictors(x,u.transfer_weights(sim))
        for t in range(5):
            keep=np.arange(5)!=t
            train=x[:,keep]
            base, factors=u.dp.fit(train)
            np.testing.assert_allclose(scales[t],factors)
            delta=train.mean(axis=0)-train.mean(axis=(0,1))
            coeff=np.linalg.solve(sim[np.ix_(keep,keep)]+np.eye(4),delta)
            check=base["shrunk_mean"][0]+factors[1]*(sim[t,keep]@coeff)
            np.testing.assert_allclose(models["kg_ridge"][t],check,atol=1e-12)

    def test_permutation_against_refitting_all_models(self):
        y,c,sim=example()
        n=37
        result=u.evaluate(y,c,sim,n)["permutation"].iloc[0]
        rng=np.random.default_rng(u.SEED)
        orders=rng.random((n+1,5)).argsort(axis=1)
        orders[0]=np.arange(5)
        direct=[]
        for o in orders:
            w=u.transfer_weights(sim[np.ix_(o,o)])
            gains=[]
            for _,_,x,truth in u.dp.folds(y,c,False):
                models,_=u.predictors(x,w)
                gains.append(np.mean((models["shrunk_mean"]-truth)**2-(models["kg_ridge"]-truth)**2))
            direct.append(np.mean(gains))
        self.assertAlmostEqual(result.mse_gain, direct[0])
        self.assertAlmostEqual(result.null_mean, np.mean(direct[1:]))
        self.assertAlmostEqual(result.null_p95, np.quantile(direct[1:],.95))
        self.assertEqual(result.ties_or_better,sum(v>=direct[0]-1e-12 for v in direct[1:]))
        flat=u.evaluate(y,c,np.eye(5),n)
        self.assertEqual(flat["permutation"].p_mc.iloc[0],1)
        self.assertEqual(flat["breadth"].iloc[1].tied,5)

    def test_missing_cache_and_changed_reference(self):
        with TemporaryDirectory() as temp, patch.object(u.requests,"get") as get:
            with self.assertRaises(FileNotFoundError):
                u.descriptions(temp)
            folder=Path(temp)/"cache"
            folder.mkdir()
            (folder/"kg_sentences.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"checksum"):
                u.descriptions(temp)
            get.assert_not_called()

    def test_notebook_and_report(self):
        from datetime import datetime, timezone
        path=Path(__file__).resolve().parents[1] / "notebooks" / "17_unseen_condition.ipynb"
        nb=json.loads(path.read_text(encoding="utf8"))
        blocks=["".join(cell["source"]) for cell in nb["cells"] if cell["cell_type"]=="code"]
        for block in blocks:
            compile(block,"17","exec")
        y,c,sim=example()
        info=dict(annotation="IN",day="D7",conditions=5,scored_genes=220)
        support=dict(conditions=5,transferable=4,fallback=1)
        with (TemporaryDirectory() as d,
              patch.object(u,"reference",return_value=(sim,support)),
              patch.object(u.dp,"prepare",return_value=(y,c,info))):
            env=dict(datetime=datetime,timezone=timezone,root17=Path(d),benchmark17=u,
                     display=lambda *args:None,print=lambda *args:None,FETCH=False)
            for block in blocks[1:]:
                exec(block,env)
            dest=env["dest17"]
            record=json.loads((dest/"manifest.json").read_text())
            self.assertEqual(record["status"],"complete")
            self.assertEqual(record["support"]["fallback"],1)
            self.assertEqual(len(env["tables17"]["summary"]),8)
            self.assertEqual(len(env["tables17"]["donors"]),32)
            self.assertTrue((dest/"review.txt").is_file())
            with self.assertRaises(FileExistsError):
                u.report(y,c,info,sim,support,dest)
