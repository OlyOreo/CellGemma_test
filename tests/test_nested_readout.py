"""Small deterministic checks. No study files, model, network or GPU."""
import unittest

import numpy as np
from scipy.optimize import minimize

from brain_profiles import nested_readout as nr, readout_geometry as rg


def fixture():
    rng = np.random.default_rng(68)
    n = 7
    x = rng.normal(size=(42, n, 11))
    layers = rg.ls.la.geometry(x)
    panel = rg.Panel("day7", rng.normal(size=(4, n, 16)),
                     dict(description=layers, label_last=layers[::-1]),
                     dict(graph=layers[3], second=layers[4:9].mean(axis=0)))
    return panel


class Geometry(unittest.TestCase):
    def test_centering_and_degenerate(self):
        x = np.random.default_rng(11).normal(size=(7, 5))
        ix = np.arange(1, 7)
        c = x-x[ix].mean(axis=0)
        v = c/np.linalg.norm(c, axis=1, keepdims=True)
        for mode, expected in [("unit", v @ v.T), ("trace", c @ c.T/(c[ix]**2).sum(axis=1).mean())]:
            out = rg.normalize(x @ x.T, ix, mode)
            np.testing.assert_allclose(out, expected, atol=1e-12)
            np.testing.assert_array_equal(rg.normalize(np.ones((7, 7)), ix, mode), 0.)

    def test_raw_and_fixed_null(self):
        p = fixture()
        names, w = rg.fixed_weights(p)
        np.testing.assert_allclose(w[41], rg.ls.u.transfer_weights(p.layers["description"][-1]))
        g = rg.ls.u.transfer_weights(p.extras["graph"])
        terms = [rg.ls.terms(np.delete(p.y, i, axis=0), y, g)[:3] for i, y in enumerate(p.y)]
        actual = rg.fixed_null(names, w, terms, 77)
        for j in [0, 41, 80, len(w)-1]:
            ref = rg.ls.rb.permutation([(*t, w[j]) for t in terms], 77)
            self.assertAlmostEqual(actual.mse_gain_vs_mean.iloc[j], ref["mse_gain"])
            self.assertAlmostEqual(actual.p_mc.iloc[j], ref["p_mc"])

    def test_replicates(self):
        p = fixture()
        p.y[:] = p.y[0]
        p.y += np.arange(4)[:, None, None]
        r, pairs = rg.reliability(p, 31)
        self.assertAlmostEqual(r["fraction"], 1.)
        self.assertEqual(len(pairs), 6)
        p.y[:] = 0
        with self.assertRaises(ValueError):
            rg.reliability(p, 10)

    def test_checks(self):
        with self.assertRaises(ValueError):
            rg.check(np.ones((1, 4, 4))*2, 1, 4)
        with self.assertRaises(ValueError):
            rg.check(2*np.eye(4)[None]-1, 1, 4)


class Nested(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = fixture()
        cls.design = nr.design(cls.panel)

    def test_held_label_and_replica_invariance(self):
        inner = self.design.inner
        np.testing.assert_allclose(inner.sum(axis=-1), 0., atol=1e-12)
        np.testing.assert_array_equal(np.diagonal(inner, axis1=2, axis2=3), 0.)
        t = 2
        np.testing.assert_array_equal(inner[t, :, t, :], 0.)
        np.testing.assert_array_equal(inner[t, :, :, t], 0.)
        def prediction(y):
            train = y[1:]
            g, b = nr.products(train)
            a = nr.fit(nr.operators(inner), g[None], b[None])[0, t]
            return a @ self.design.outer[:, t] @ train.mean(axis=0)
        y = self.panel.y.copy()
        expected = prediction(y)
        self.assertGreater(np.linalg.norm(expected), 1e-7)
        y[:, t] += 1000
        y[0] *= 200
        np.testing.assert_allclose(expected, prediction(y), atol=1e-11)

    def test_direct_fit(self):
        # Compare the fast contractions to explicit inner predictions in gene space.
        y = self.panel.y[1:]
        sub = self.design.inner[:, [1, 4, 10, 12]]
        a, b = nr.products(y)
        coefs = nr.fit(nr.operators(sub), a[None], b[None])[0]
        for t in range(y.shape[1]):
            ix = np.flatnonzero(np.arange(y.shape[1]) != t)
            actual, predictions = [], []
            for j in range(len(y)):
                mu = np.delete(y, j, axis=0).mean(axis=0)
                predictions.append((sub[t] @ mu)[:, ix])
                actual.append(nr.contrasts(y[j, ix]))
            pred = np.stack(predictions, axis=1).reshape(4, -1)
            truth = np.stack(actual).ravel()
            def objective(w):
                return np.sum((w @ pred-truth)**2)+nr.REG*np.sum(pred**2)*np.sum(w**2)
            fit = minimize(objective, np.zeros(4), method="SLSQP", bounds=[(0., 1.)]*4,
                           constraints=[dict(type="ineq", fun=lambda w: 1-w.sum())],
                           options=dict(ftol=1e-11))
            self.assertTrue(fit.success)
            self.assertAlmostEqual(fit.fun, objective(coefs[t]), places=6)
            self.assertLessEqual(coefs[t].sum(), 1+1e-12)
            self.assertTrue((coefs[t] >= 0).all())

    def test_permutation_reindexes_both_axes(self):
        p = self.panel
        sl = slice(0, 4)
        d = self.design
        train = p.y[1:]
        g, b = nr.products(train)
        obs = nr.moment(train, p.y[0])
        result = nr.null_test(d.inner[:, sl], d.outer[sl], (g[None], b[None]), [obs], 7)
        orders = np.random.default_rng(nr.SEED).random((8, len(g))).argsort(axis=1)
        orders[0] = np.arange(len(g))
        direct = []
        for order in orders:
            y = p.y[:, order]
            a, b = nr.products(y[1:])
            alpha = nr.fit(nr.operators(d.inner[:, sl]), a[None], b[None])[0]
            prediction = np.einsum("tp,ptj->tj", alpha, d.outer[sl]) @ y[1:].mean(axis=0)
            z = nr.contrasts(y[0])
            direct.append(np.mean(z**2-(z-prediction)**2))
        self.assertAlmostEqual(result["mse_gain"], direct[0])
        self.assertAlmostEqual(result["null_mean"], np.mean(direct[1:]))

    def test_repeat_check_separates_scaling_from_test(self):
        train = np.repeat(self.panel.y[:1], 3, axis=0)
        r = nr.repeat_check(train, train[0]+1)
        self.assertAlmostEqual(r["mse"], 0.)
        self.assertAlmostEqual(r["scale"], 1.)
        self.assertAlmostEqual(nr.repeat_check(train, -train[0])["scale"], 1.)

    def test_zero_and_simplex(self):
        np.testing.assert_array_equal(nr.solve(np.zeros((2, 4, 4)), np.zeros((2, 4))), 0.)
        np.testing.assert_allclose(nr.project(np.array([[2., 3., -1.], [.6, .3, -.5]])),
                                   [[0, 1, 0], [.6, .3, 0]])
