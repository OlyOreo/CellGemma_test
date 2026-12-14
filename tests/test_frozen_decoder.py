"""No model downloads, raw cells or GPU required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from brain_profiles import decoder_benchmark as db, full_features as full

rb, f, u = db.rb, db.f, db.u


def fixture():
    rng = np.random.default_rng(18)
    labels = list("ABCDE")
    docs = {k: k+"\n"+k+" functional "+v for k, v in zip(labels, "XXYYZ")}
    rows = [(i+1, b) for i, lanes in enumerate(["AB", "AC", "BC", "BC"]) for b in lanes]
    data = SimpleNamespace(coverage=pd.DataFrame(rows, columns=["donor", "batch"]),
                           y=rng.normal(size=(8, 5, 220))*.02, controls=rng.random((8, 220)),
                           labels=labels, docs=docs, panel=np.arange(210), shift=rng.normal(size=210)*.01,
                           genes=np.array([str(i) for i in range(220)]))
    vectors = {key: {name: rng.normal(size=(5, 12)) for name in rb.CANDIDATES[:-1]}
               for key, _ in f.sources(data)}
    return data, vectors


class TestDecoder:
    def reconstruct(self, up, down, base):
        x = base.copy()
        x[up] += .2
        x[down] -= .2
        return x.clip(0)


class BenchmarkTests(unittest.TestCase):
    def test_control_exclusion(self):
        d, _ = fixture()
        initial = dict(f.sources(d))
        self.assertEqual(len(initial), 12)
        d.controls[d.coverage.donor.eq(1)] += 99
        for k, x in f.sources(d):
            if k[0] == 1:
                np.testing.assert_array_equal(initial[k], x)
        before = dict(f.sources(d))
        d.controls[d.coverage.batch.eq("B")] += 1000
        for k, x in f.sources(d):
            if k[1] == "B":
                np.testing.assert_array_equal(before[k], x)

    def test_reassignment_matches_fixed_kernel(self):
        data, vectors = fixture()
        sim = rb.kernels(vectors[1, "both"])["combined"]
        w = u.transfer_weights(sim)
        terms = []
        for _, _, train, truth in f.dp.folds(data.y, data.coverage, False):
            models, scales = u.predictors(train, w)
            mean = train.mean(axis=0)
            terms.append((mean@mean.T, (truth-models["shrunk_mean"])@mean.T, scales[:, 1]))
        np.testing.assert_allclose(list(rb.permutation([(*t, w) for t in terms], 501).values()),
                                   list(u.permute_gain(terms, w, 501).values()))

    def test_crossed_predictions_and_holm(self):
        d, v = fixture()
        t = rb.evaluate(d, v, draws=51)
        self.assertEqual(set(t["summary"].profiles), {20, 40})
        self.assertTrue((t["permutation"].holm >= t["permutation"].p_mc).all())
        old = u.evaluate(d.y, d.coverage, u.describe(d.labels, d.docs), draws=51)
        np.testing.assert_allclose(t["summary"].query("model == 'kg_ridge'").mse,
                                   old["summary"].query("model == 'kg_ridge'").mse)

    def test_nested_exclusions(self):
        d, v = fixture()
        sim = rb.kernels(v[1, "both"])["combined"]
        train = next(f.dp.folds(d.y, d.coverage, False))[2]
        keep, x = db.inner(train, sim, 2, d.panel)
        self.assertNotIn(2, keep)
        train[:, 2] += 100
        np.testing.assert_array_equal(x, db.inner(train, sim, 2, d.panel)[1])
        train[:, keep[0]] -= 100
        np.testing.assert_array_equal(x[0], db.inner(train, sim, 2, d.panel)[1][0])

    def test_oracle_is_separate(self):
        d, v = fixture()
        args = TestDecoder(), d.controls[0], np.zeros(220), d.y[1], d.y[2], d.y[3, 0]
        x = list(db.compare(*args, d.y[4, 0]))
        y = list(db.compare(*args, -d.y[4, 0]))
        for a, b in zip(x, y):
            if a[0] == "predicted":
                for name in a[2]:
                    np.testing.assert_array_equal(a[2][name], b[2][name])
            else:
                self.assertFalse(np.array_equal(a[2]["k562"], b[2]["k562"]))
        prefixes = {k: [([], []) for _ in range(5)] for k in v if k[1] == "both"}
        tables = db.evaluate(d, v, TestDecoder(), prefixes)
        self.assertEqual(set(tables["summary"].source), {"predicted", "greedy_prefix"})
        self.assertEqual(set(tables["diagnostic_summary"].source), {"oracle"})
        self.assertEqual(set(tables["summary"].query("source=='greedy_prefix'").analysis), {"donor"})

    def test_bins_calibration_and_empty(self):
        pair = (list(range(50)), list(range(50, 100)))
        ctrl = np.ones(110)
        x = np.zeros(110)
        x[:50], x[50:100] = .1, -.1
        net = TestDecoder()
        params = db.fit(net, [pair, pair], ctrl, [x, x])
        self.assertAlmostEqual(params[0], .5)
        out = db.decode(net, pair, ctrl, ctrl, params)
        np.testing.assert_allclose(out["neuronal_bins"], x)
        np.testing.assert_allclose(out["calibrated"], x)
        np.testing.assert_array_equal(db.decode(net, ([], []), ctrl, ctrl, params)["k562"], 0.)
        self.assertEqual(db.ranked(np.array([1., 0., -2., 1.])), ([0, 3], [2]))
        for bad in [([1], [1]), ([-1], []), ([110], []), (list(range(51)), [])]:
            with self.assertRaises(ValueError):
                db.check_lists(bad, len(ctrl))

    def test_length_probe_checks_the_same_prefix(self):
        d, v = fixture()
        table = db.length_check(d, v, TestDecoder())
        self.assertEqual(len(table), 8)
        self.assertEqual(set(table.per_sign), {50, 200, 500, 1000})
        np.testing.assert_array_equal(table.up_agreement, 1.)
        np.testing.assert_array_equal(table.down_agreement, 1.)

    def test_full_cache_and_snapshot_checks(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)
            args = (p, "model", "token", "a")
            full.cached(*args, lambda: np.ones(2560))
            np.testing.assert_array_equal(full.cached(*args, lambda: self.fail()), 1.)
            with self.assertRaises(ValueError):
                full.cached(p, "model", "token", "b", lambda: np.ones(5))
            with self.assertRaises(ValueError):
                f.load_snapshot(p, next(p.glob("*.npz")), "bad")
