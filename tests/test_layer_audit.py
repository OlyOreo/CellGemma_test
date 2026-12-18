"""Synthetic checks for the frozen depth, ordering and similarity audit."""
import unittest
from types import SimpleNamespace

import numpy as np

from brain_profiles import layer_audit as la, layer_scores as ls
from brain_profiles import grouped_order as go, order_check as oc, replicate_geometry as g


class LayerTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(20)
        self.doc = "A\nA functional B\nA functional C\nA functional D\nB functional C\nC functional D"

    def test_cosine(self):
        x = self.rng.normal(size=(5, 6, 10))
        np.testing.assert_allclose(la.geometry(x), np.stack([ls.rb.cosine(v) for v in x]))
        with self.assertRaises(ValueError):
            la.geometry(np.zeros_like(x))

    def test_order_preserves_facts(self):
        d = SimpleNamespace(labels=["A"], docs={"A": self.doc})
        samples = list(oc.jobs(d))
        self.assertEqual(samples, list(oc.jobs(d)))
        self.assertEqual(len(samples), 65)
        self.assertGreater(len({s[0] for s in samples}), 1)
        for (text,) in samples:
            self.assertEqual(text.splitlines()[0], "A")
            self.assertCountEqual(self.doc.splitlines(), text.splitlines())

    def test_paired_controls(self):
        rows = {(kind, i): texts[0].splitlines() for kind, i, texts in go.variants([self.doc])}
        self.assertEqual(len(rows), 2+3*go.N)
        original = self.doc.splitlines()
        for row in rows.values():
            self.assertCountEqual(original, row)
        for i in range(go.N):
            self.assertEqual(rows["first", i][4:], original[4:])
            self.assertEqual(rows["second", i][:4], original[:4])
            self.assertEqual(rows["within", i], rows["first", i][:4]+rows["second", i][4:])
        with self.assertRaises(ValueError):
            go.parts("A\nB functional C\nA functional B")

    def test_gram_score_equivalence(self):
        x = self.rng.normal(size=(3, 7, 90))
        truth = self.rng.normal(size=(7, 90))
        kernels = la.geometry(self.rng.normal(size=(5, 7, 10)))
        weights = np.stack([ls.u.transfer_weights(k) for k in kernels])
        stats = ls.terms(x, truth, weights[0])
        scores = ls.losses(weights, stats)
        for w, actual in zip(weights, scores):
            pred = ls.u.predictors(x, w)[0]["kg_ridge"]
            np.testing.assert_allclose(actual, ((pred-truth)**2).mean(axis=1), atol=1e-12)

    def test_center_invariance_and_diagonal(self):
        x = self.rng.normal(size=(3, 9, 100))
        common = self.rng.normal(size=(3, 1, 100))
        a = g.center(g.cross(x))
        np.testing.assert_allclose(a.sum(axis=0), 0., atol=1e-12)
        np.testing.assert_allclose(a, g.center(g.cross(x+common)), atol=1e-12)
        np.testing.assert_allclose(a, g.center(g.cross(x)+np.eye(9)*20), atol=1e-12)
        self.assertTrue((a.diagonal() == 0).all())

    def test_cross_replicate_weights(self):
        x = self.rng.normal(size=(4, 7, 8))
        s = sum(a @ b.T for i, a in enumerate(x) for j, b in enumerate(x) if i != j)
        np.testing.assert_allclose(g.cross(x), s/(12*8))
        sig = g.alignment(x, {"exact": g.cross(x)}, "simulation", draws=100)
        self.assertAlmostEqual(sig.alignment.iloc[0], 1.)
        self.assertLess(sig.p_mc.iloc[0], .05)
