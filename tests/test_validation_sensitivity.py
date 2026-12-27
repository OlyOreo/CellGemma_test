"""Small numerical tests for the CPU sensitivity report. No model or network."""
from itertools import combinations, product
import unittest
import numpy as np

from brain_profiles import validation_sensitivity as vs


class Sensitivity(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(233)
        self.y = rng.normal(size=(1,22,31))+rng.normal(size=(4,22,31))
        self.g = vs.products(self.y)
        self.x = rng.normal(size=(22,18))
        self.x /= np.linalg.norm(self.x,axis=1,keepdims=True)
        self.k = self.x @ self.x.T

    def test_direct_reconstruction(self):
        for s in vs.q.splits():
            t, v, fit = list(s.train), list(s.validation), list(s.train_donors)
            a, b, scale = vs.predict(self.g, self.k, fit, s.validation_donor, t, v)
            y = self.y[fit][:,t]
            z = y-y.mean(axis=1,keepdims=True)
            alpha = 2*np.sum(z[0]*z[1])/np.sum(z*z)
            self.assertAlmostEqual(scale, alpha)
            features = self.x-self.x[t].mean(axis=0)
            features /= np.linalg.norm(features,axis=1,keepdims=True)
            coef = np.linalg.solve(features[t].T @ features[t]+np.eye(features.shape[1]),
                                   features[t].T @ z.mean(axis=0))
            pred = alpha*features[v] @ coef
            truth = self.y[s.validation_donor,v]-self.y[s.validation_donor,t].mean(axis=0)
            np.testing.assert_allclose(a, ((pred-truth)**2).mean(axis=1), atol=1e-12)
            np.testing.assert_allclose(b, (truth**2).mean(axis=1), atol=1e-12)

    def test_no_outer_score(self):
        s = vs.q.splits()[1]
        def result(y):
            return vs.predict(vs.products(y), self.k, s.train_donors,
                              s.validation_donor, s.train, s.validation)
        ref = result(self.y)
        y = self.y.copy()
        y[s.test_donor] = 1e4
        y[:,list(s.test)] = 1e4
        for a, b in zip(result(y),ref):
            np.testing.assert_allclose(a,b)
        with self.assertRaises(ValueError):
            vs.predict(self.g, self.k, (0,1), 1, s.train, s.validation)
        with self.assertRaises(ValueError):
            vs.predict(self.g, self.k, (0,1), 3, s.train, s.train)

    def test_donor_and_condition_recentring(self):
        for donors in ((0,1,3), (1,2), (0,1,2,3)):
            v, c = vs.components(self.g, donors)
            ids = [0,1,3,9,19]
            y = self.y[list(donors)][:,ids]
            y -= y.mean(axis=1,keepdims=True)
            expected = np.mean([(a*b).mean() for a,b in combinations(y,2)])/np.mean(y*y)
            self.assertAlmostEqual(vs.fraction(v,c,ids),expected)
            matrix = vs.fraction(v,c,[ids,ids[::-1]])
            np.testing.assert_allclose(matrix,expected)
        with self.assertRaises(ValueError):
            vs.components(self.g, (0,0))

    def test_common_offsets_cancel(self):
        y = self.y.copy()+np.arange(4)[:,None,None]*3
        ids = np.arange(22)
        self.assertAlmostEqual(vs.fraction(*vs.components(self.g, range(4)), ids),
                               vs.fraction(*vs.components(vs.products(y),range(4)),ids))
        np.testing.assert_allclose(vs.alignment_null(self.g,44),vs.alignment_null(vs.products(y),44),atol=1e-12)
        with self.assertRaises(ValueError):
            vs.fraction(np.zeros((5,5)),np.eye(5),[1,2])

    def test_perfect_repeats(self):
        x = np.repeat(self.y[:1],4,axis=0)
        self.assertAlmostEqual(vs.fraction(*vs.components(vs.products(x),range(4)),np.arange(22)),1.)
        self.assertLess(vs.alignment_null(vs.products(x),100).max(),1.)

    def test_capture_weighting(self):
        x = np.repeat(self.y[:1],8,axis=0)
        pairs, summary = vs.pairwise(vs.products(x), ["a","b","a","c","b","c","b","c"])
        self.assertEqual(len(pairs),28)
        self.assertEqual(summary.set_index("kind").loc["across_different_batch","size"],6)
        np.testing.assert_allclose(summary["mean"], 1.)

    def test_omission_uses_sums(self):
        records = {}
        for m, seed, s, shift in product(vs.diag.MODES,vs.q.SEEDS,vs.q.splits(),[False,True]):
            a = dict(val_sse=s.fold+1,zero_sse=10)
            b = dict(val_sse=1.,zero_sse=10)
            records[vs.diag.arm_id(m,s.fold,seed,shift)] = dict(curve=[a,b])
        table = vs.adapter_tables(records)["adapter_omissions"]
        np.testing.assert_allclose(table[table.omitted_fold==1].gain_pct,vs.gain(3.,8.))
        np.testing.assert_allclose(table[table.omitted_fold==-1].gain_pct,vs.gain(4.,10.))
