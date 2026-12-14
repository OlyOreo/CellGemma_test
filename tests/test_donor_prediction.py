"""Offline tests of the known-condition donor benchmark."""
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse

from brain_profiles import donor_prediction as b


def fixture():
    rng = np.random.default_rng(16)
    blocks = [(d, lane) for d, lanes in enumerate(["XY", "XZ", "YZ", "YZ"], start=1) for lane in lanes]
    coverage = pd.DataFrame(blocks, columns=["donor", "batch"])
    y = rng.normal(size=(8, 5, 210)) + rng.normal(size=(5, 210))
    return y, coverage


class DonorPredictionTests(unittest.TestCase):
    def test_matched_controls_mask_and_counts(self):
        blocks = [(1,"X"), (2,"Y")]
        cells, values = [], []
        for (d, lane), label in product(blocks, ["A","B","NT"]):
            cells.extend([(d, lane, label)]*10)
            values.extend([[d + {"A":3, "B":-1, "NT":0}[label], d*100]]*10)
        cells = pd.DataFrame(cells, columns=["donor", "batch", "condition"])
        x = sparse.csr_matrix(values, dtype=float)
        mask = np.array([True, False])
        y, counts = b.contrasts(x, cells, blocks, ["A","B"], mask)
        np.testing.assert_allclose(y[:,:,0], [[3,-1],[3,-1]])
        self.assertEqual(counts.controls.sum(), 20)
        with self.assertRaisesRegex(ValueError, "coverage"):
            b.contrasts(x[:-1], cells.iloc[:-1], blocks, ["A","B"], mask)

    def test_fold_leakage_and_exclusion(self):
        y, coverage = fixture()
        for strict in [False, True]:
            folds = list(b.folds(y, coverage, strict))
            self.assertEqual(len(folds), 8 if strict else 4)
            for i,(held, lane, train, truth) in enumerate(folds):
                changed = y.copy()
                changed[(coverage.donor == held) | (coverage.batch == lane)] += 300
                other = list(b.folds(changed, coverage, strict))[i]
                np.testing.assert_array_equal(train, other[2])
                np.testing.assert_allclose(truth+300, other[3])
                self.assertEqual(train.shape, (3,5,210))
                self.assertEqual(b.fit(train)[1], b.fit(other[2])[1])

    def test_nested_scales_direct(self):
        y, coverage = fixture()
        train = next(b.folds(y, coverage, False))[2]
        common = train.mean(axis=1,keepdims=True)
        for values, estimate in zip([common, train-common], b.fit(train)[1]):
            inner = np.stack([np.delete(values, i, 0).mean(0) for i in range(3)])
            self.assertAlmostEqual(estimate, np.clip((values*inner).sum()/(inner**2).sum(),0,1))
        self.assertEqual(b.fit(train*0)[1], (0.,0.))

    def test_permutations_refit_all_folds(self):
        y, _ = fixture()
        d = y.reshape(4,2,5,210).mean(1)
        result = b.label_test(d, draws=33, seed=32)
        rng = np.random.default_rng(32)
        perms = [rng.random((33,5)).argsort(1) for _ in range(4)]
        def direct(values):
            gains = []
            for held, obs in enumerate(values):
                pred, _ = b.fit(np.delete(values, held, axis=0))
                gains.append(((pred["shrunk_mean"]-obs)**2-(pred["ridge"]-obs)**2).mean())
            return np.mean(gains)
        null = [direct(np.stack([row[p[i]] for row,p in zip(d,perms)])) for i in range(33)]
        self.assertAlmostEqual(result["mse_gain"], direct(d))
        self.assertAlmostEqual(result["null_mean"], np.mean(null))
        self.assertAlmostEqual(result["null_p95"], np.quantile(null,.95))
        self.assertEqual(b.label_test(d*0, draws=100)["p_mc"],1.)

    def test_zero_and_signed_scores(self):
        y=np.arange(1,212,dtype=float)[None,:]
        self.assertTrue(b.score(y*0,y)[["pearson","spearman","hits_100"]].isna().all().all())
        self.assertEqual(b.score(y,-y).hits_100.iloc[0],0)
        self.assertEqual(b.score(y,y).hits_200.iloc[0],200)
        self.assertAlmostEqual(b.score(y,-y).spearman.iloc[0],-1.)

    def test_saved_report_and_same_condition_signal(self):
        y, coverage = fixture()
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td)/"test"
            tables = b.report(y,coverage,dict(conditions=5,scored_genes=210),dest)
            self.assertEqual(json.loads((dest/"manifest.json").read_text())["status"],"complete")
            self.assertTrue((dest/"review.txt").exists())
            self.assertEqual(len(tables["donors"]),40)
            self.assertEqual(len(tables["weights"]),12)
            self.assertEqual(len(tables["breadth"]),4)
            for row in tables["breadth"].itertuples():
                mse = tables["summary"].query("analysis == @row.analysis").set_index("model").mse
                self.assertAlmostEqual(row.mean_mse_gain, mse[row.reference] - mse.ridge)
                self.assertLessEqual(row.improved+row.tied, row.conditions)
            self.assertTrue(tables["summary"].profiles.isin([20,40]).all())
            self.assertLess(tables["permutation"].p_mc.iloc[0], .01)
            with self.assertRaises(FileExistsError):
                b.report(y,coverage,{},dest)
            with patch.object(b.da,"get") as get:
                with self.assertRaises(FileNotFoundError):
                    b.run(td, dest)
                get.assert_not_called()

    def test_notebook_runs_with_fixture(self):
        path = Path(__file__).resolve().parents[1] / "notebooks" / "16_donor_prediction.ipynb"
        code = ["".join(cell["source"]) for cell in json.loads(path.read_text())["cells"]
                if cell["cell_type"] == "code"]
        for block in code:
            compile(block, "16", "exec")
        y, coverage = fixture()
        from datetime import datetime, timezone
        with tempfile.TemporaryDirectory() as td, patch.object(b, "prepare",
                return_value=(y, coverage, dict(conditions=5, scored_genes=210))):
            env = dict(benchmark16=b, display=lambda obj: None, root16=Path(td), FETCH=False,
                       datetime=datetime, timezone=timezone, print=lambda *args: None)
            for block in code[1:]:
                exec(block,env)
            self.assertTrue((env["dest16"]/"review.txt").is_file())
