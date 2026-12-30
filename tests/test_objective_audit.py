"""Offline numerical, split isolation and metadata tests for Notebook 28."""
from dataclasses import replace
import unittest

import numpy as np
import pandas as pd

from brain_profiles import objective_audit as a, lineage_coverage as lc


def synthetic(n):
    rng = np.random.default_rng(28)
    features = rng.normal(size=(42,n,9))
    return (rng.normal(size=(4,n,16)), rng.integers(10,80,(4,2,n)),
            features @ features.transpose(0,2,1))


class Objectives(unittest.TestCase):
    def test_moments_match_direct_prediction(self):
        y, _, layers = synthetic(7)
        y = y[:2]
        w = a.inner_weights(layers)
        q,b,z = a.moments(y,w)
        beta = np.array([.12,.23,0,.05,.47])
        for d in range(2):
            for j in range(7):
                t = [i for i in range(7) if i!=j]
                truth = y[d,j]-y[d,t].mean(axis=0)
                predictions = a.readouts(layers,t,[j])[:,0] @ y[1-d,t]
                loss = np.mean((truth-beta @ predictions)**2)
                self.assertAlmostEqual(loss, beta @ q[d,j] @ beta - 2*b[d,j] @ beta + z[d,j])
        w[0,0,0] = 1.
        with self.assertRaises(ValueError):
            a.moments(y,w)

    def test_solvers(self):
        eye = np.eye(2)
        np.testing.assert_allclose(a.quadratic(eye,np.array([-1.,-1.])),[0,0])
        np.testing.assert_allclose(a.quadratic(eye,np.array([2.,2.])),[.5,.5])
        np.testing.assert_allclose(a.quadratic(eye,np.array([2.,-1.])),[1.,0.])
        # Worst of two symmetric losses, one rewarding each coordinate.
        q = np.stack([eye,eye])
        np.testing.assert_allclose(a.minimax(q,eye*.5), np.full(2,.25/(1+a.REG)))
        np.testing.assert_allclose(a.minimax(q,np.array([[1.,0.],[-1.,0.]])),[0.,0.])

    def test_isolation_and_constraints(self):
        y,counts,layers = synthetic(22)
        split = a.dr.rotations()[0]
        rows,coeff = a.evaluate_split(y,counts,layers,split)
        self.assertEqual(len(coeff),16)
        for f in coeff:
            self.assertGreaterEqual(min(f[h] for h in a.HEADS),0.)
            self.assertGreaterEqual(f["unused"],-1e-10)
        y[split.test_donor] = np.nan
        y[:,list(split.test)] = np.nan
        counts[[split.validation_donor,split.test_donor]] = 0
        counts[:, :, list(split.validation)] = 0
        layers[:,list(split.test),:] = np.nan
        layers[:,:,list(split.test)] = np.nan
        self.assertEqual((rows,coeff),a.evaluate_split(y,counts,layers,split))
        y[split.validation_donor] *= 50
        y[:,list(split.validation)] *= 40
        changed, other = a.evaluate_split(y,counts,layers,split)
        self.assertEqual(coeff,other)
        self.assertNotEqual(rows,changed)
        with self.assertRaises(ValueError):
            a.evaluate_split(y,counts,layers,replace(split,test_donor=split.validation_donor))

    def test_support_and_common_reference(self):
        counts = np.full((2,2,6),20.)
        np.testing.assert_allclose(a.support(counts),40/(1+1/5))
        counts[1,0,3] = 0
        with self.assertRaises(ValueError):
            a.support(counts)
        y,_,layers = synthetic(7)
        weights = a.inner_weights(layers)
        terms = a.moments(y[:2],weights)
        for m,k in zip(terms,a.moments(y[:2]+np.arange(2)[:,None,None]*9,weights),strict=True):
            np.testing.assert_allclose(m,k,atol=1e-12)
        for objective in a.OBJECTIVES:
            v = a.fit_objective(terms,np.ones_like(terms[2]),objective)
            self.assertLessEqual(v.sum(),1+1e-10)

    def test_method_grid(self):
        data = pd.DataFrame([dict(fold=s.fold, donor=s.validation_donor+1, condition_id=k,
                                  objective=name, fixed=1., shifted=1., matched=.81, zero=1.)
                             for s in a.dr.rotations() for k in s.validation for name in a.OBJECTIVES])
        summary = a.summarize(data)["summary"]
        np.testing.assert_allclose(summary.vs_fixed_pct,10.)
        self.assertTrue(summary.rotations_won.eq(12).all())
        for col in ("condition_id","fixed"):
            changed = data.copy()
            changed.loc[0,col]=31
            with self.assertRaises(ValueError):
                a.summarize(changed)


class Lineage(unittest.TestCase):
    def setUp(self):
        rows = []
        for batch in ("a","b"):
            for target in ("X",lc.NT):
                for i in range(10):
                    rows.append([str(len(rows)), "new", "HMD7", batch, "IN", "1",
                                 "NT" if target==lc.NT else "Perturbed",target,
                                 f"{batch}-{target}-{i}"])
        self.raw = pd.DataFrame(rows,columns=lc.FIELDS)

    def test_clones_and_missing_arms(self):
        df = self.raw
        df.loc[0,"unique_clone"] = df.loc[20,"unique_clone"]
        df.loc[1,"num_sgRNA"] = "2"
        grid,summary,info = lc.support(df,["old"],["X","Y"])
        self.assertEqual(info["overlap"],["X"])
        self.assertEqual(info["cross_capture_clones"],1)
        counts = summary[summary.minimum==10].set_index("unit").two_or_more
        self.assertEqual(counts["cells"],1)
        self.assertEqual(counts["one_guide_cells"],0)
        self.assertEqual(counts["unshared_consistent_clones"],0)
        self.assertFalse(grid.donor.eq("new").any())
        _,s,_ = lc.support(df.iloc[:30],["old"],["X"])
        self.assertTrue(s.two_or_more.eq(0).all())

    def test_mixed_clones_and_overlap(self):
        df = self.raw
        df.loc[0,"unique_clone"] = df.loc[10,"unique_clone"]
        grid,_,_ = lc.support(df,["old"],["X"])
        self.assertEqual(grid.loc[grid.unit.eq("unshared_consistent_clones"),"minimum"].min(),9)
        with self.assertRaises(ValueError):
            lc.support(df,["new"],["X"])
        df.loc[10,"perturbation"]="Perturbed"
        with self.assertRaises(ValueError):
            lc.support(df,["old"],["X"])


if __name__ == "__main__":
    unittest.main()
