"""Offline tests for the development-only Notebook 27 audit."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from brain_profiles import generalization_audit as g


class Audit(unittest.TestCase):
    def test_disagreement_and_support(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(2, 6, 8))
        t, v = [0,1,2], [3,4]
        n = np.full((2,6), 20)
        e, d, w = g.capture_stats(x, n, t, v)
        a, b = x[:, v] - x[:, t].mean(1, keepdims=True)
        np.testing.assert_allclose(e-d, (a*b).mean(1))
        np.testing.assert_allclose(w, 30.)
        self.assertAlmostEqual(g.agree(pd.DataFrame(dict(energy=e, disagreement=d))),
                               2*(a*b).sum()/(np.square(a).sum()+np.square(b).sum()))
        for sign in (1, -1):
            p, q, _ = g.capture_stats(np.stack([x[0],sign*x[0]]), n, t, v)
            self.assertAlmostEqual(g.agree(pd.DataFrame(dict(energy=p, disagreement=q))), sign)
        n[0,3] = 0
        with self.assertRaises(ValueError):
            g.capture_stats(x,n,t,v)

    def test_offset_and_excluded_condition_do_not_matter(self):
        x = np.random.default_rng(9).normal(size=(2, 6, 8))
        n = np.full((2,6), 20)
        before = g.capture_stats(x, n, [0,1,2], [3,4])
        x[:,5] += 1e6
        x[0] -= 5.
        x[1] += 3.
        after = g.capture_stats(x, n, [0,1,2], [3,4])
        np.testing.assert_allclose(before, after)

    def test_stacking_matches_direct_leave_out_predictions(self):
        rng = np.random.default_rng(27)
        x = rng.normal(size=(2, 7, 23))
        feat = rng.normal(size=(10,5))
        gram = feat @ feat.T
        k = gram[:7,:7]
        out, beta = g.graph_stack(x, k, gram[7:,:7])
        # Brute-force fit in expression space, holding out a label and donor jointly.
        preds, truths = [], []
        for d in (0,1):
            for j in range(7):
                fit = [i for i in range(7) if i != j]
                y = x[1-d,fit]
                choices = []
                for penalty in g.nr.RIDGE:
                    w = np.linalg.solve(k[np.ix_(fit,fit)] + penalty*np.eye(6), k[fit,j])
                    choices.append(w @ (y-y.mean(axis=0)))
                preds.append(choices)
                truths.append(x[d,j]-x[d,fit].mean(axis=0))
        a = np.array(preds).transpose(1,0,2).reshape(3,-1)
        b = np.ravel(truths)
        ref = g.nr.solve((a @ a.T)[None],(a @ b)[None])[0]
        np.testing.assert_allclose(beta, ref, atol=1e-10)
        self.assertTrue(np.all(beta >= 0) and beta.sum() <= 1+1e-10)
        self.assertEqual(out.shape, (3,23))

    def test_validation_donor_not_used_to_fit_graph(self):
        rng = np.random.default_rng(20)
        y = rng.normal(size=(4,22,5))
        a = rng.normal(size=(22,3))
        graph = a @ a.T
        with patch.object(g, "graph_stack", wraps=g.graph_stack) as stack:
            for s in g.dr.rotations():
                g.graph_error(y,graph,s,.3)
                expected = y[list(s.train_donors)][:,list(s.train)]
                np.testing.assert_array_equal(stack.call_args.args[0], expected)
                self.assertEqual(stack.call_args.args[1].shape,(len(s.train),len(s.train)))

    def test_pooled_sensitivity_reverses_with_one_donor(self):
        x = pd.DataFrame([dict(donor=s.validation_donor+1, fold=s.fold, condition_id=k,
                           matched=.8 if s.validation_donor==2 else 1.05,
                           zero=1., graph=1., graph_centered=1., graph_stack=1., frozen=1.,
                           shifted=1., support=.05 if s.validation_donor==2 else 1.,
                           original=s.validation_donor==g.dr.splits()[s.fold].validation_donor)
                          for s in g.dr.rotations() for k in s.validation])
        r = g.endpoint(x)
        self.assertGreater(r["gain_pct"],0)
        self.assertLess(r["without_d3_pct"],0)
        self.assertLess(r["support_pct"],0)
        self.assertEqual(r["pair_wins"],17)
        self.assertEqual(r["rotations_won"],3)
        expected = 100*(1-np.sqrt((17*.8+49*1.05)/66))
        self.assertAlmostEqual(r["gain_pct"],expected)

    def test_duplicate_or_missing_join_rejected(self):
        design = pd.DataFrame([dict(fold=0,donor=2,condition_id=0,condition="a",energy=1.)])
        data = pd.DataFrame([dict(fold=0,donor=2,condition_id=0,condition="a",mode=m,seed=s,zero=1.)
                             for m in ("nf4","bf16") for s in [2301,2302]])
        self.assertEqual(len(g.attach(data,design)),4)
        for bad in (data.iloc[1:],data.assign(condition="b"),data.assign(mode="nf4"),
                    data.assign(condition_id=1)):
            with self.assertRaises(ValueError):
                g.attach(bad, design)

    def test_saved_totals_must_match(self):
        ref = [dict(mode="nf4", seed=2301, gain=0.002)]
        txt = b"mode,seed,gain\nnf4,2301,0.002\n"
        g.verify_csv(txt,ref)
        for edited in (txt.replace(b"2301",b"2302"),txt.replace(b"0.002",b"0.02"),
                       txt+b"nf4,2301,0.002\n",txt.replace(b"0.002",b"nan")):
            with self.assertRaises(ValueError):
                g.verify_csv(edited,ref)

    def test_notebook_is_local(self):
        nb = Path(__file__).resolve().parents[1]/"notebooks"/"27_generalization_audit.ipynb"
        for cell in json.loads(nb.read_text(encoding="utf8"))["cells"]:
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                compile(src, "notebook", "exec")
                for word in ("import torch","from_pretrained","drive.mount","requests.get","!pip"):
                    self.assertNotIn(word,src)


if __name__ == "__main__":
    unittest.main()
