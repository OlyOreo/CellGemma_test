import json
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse

from brain_profiles import donor_sensitivity as s


def fixture():
    blocks = list(product("abcd", ["X", "Y"]))
    labels = list("ABCD")
    data = [(d, b, label, 100+i, 50+i, str(j % 2), "IN")
            for d, b in blocks for i, label in enumerate(labels) for j in range(11+i)]
    part = pd.DataFrame(data, columns=["donor", "batch", "condition", *s.QC,
                                       "predictions", "cell_type"])
    mat = sparse.csr_matrix(np.random.default_rng(5).normal(size=(len(part), 23)))
    return mat, part, {"IN": (blocks, labels)}


class SensitivityTests(unittest.TestCase):
    def test_metadata_known_pattern_and_constant_blocks(self):
        _, part, plans = fixture()
        part["predictions"] = "single"
        counts, tests = s.metadata_audit(part, plans, draws=100)
        by = tests.set_index("feature")
        self.assertEqual(counts.iloc[0].below_ten, 0)
        self.assertAlmostEqual(by.loc["log_cells", "agreement"], 1)
        self.assertEqual(by.loc["composition", "constant_blocks"], 8)
        self.assertEqual(by.loc["composition", "p_mc"], 1)
        self.assertTrue((tests.p_holm >= tests.p_mc).all())

    def test_qc_projection_removes_covariate_component(self):
        x, part, plans = fixture()
        rows = s.strata(part, *plans["IN"])
        extra = np.log(part.total_counts.to_numpy())[:, None] * np.arange(x.shape[1])
        a = s.mean_profiles(x, part, rows, "qc")
        b = s.mean_profiles(x + sparse.csr_matrix(extra), part, rows, "qc")
        np.testing.assert_allclose(a, b, atol=1e-10)
        with self.assertRaisesRegex(ValueError, "eligible"):
            s.mean_profiles(x, part, rows, restrict=part.predictions.eq("0").to_numpy())

    def test_replay_and_balanced_draws(self):
        x, part, plans = fixture()
        ref = s.a.score(x, part, plans, np.ones(x.shape[1], bool))[0]
        table, split, reps = s.expression_audit(x, part, plans, repeats=3, draws=100)
        s.check_replay(ref, table)
        ref.loc[0, "gap"] += 0.01
        with self.assertRaisesRegex(ValueError, "replay"):
            s.check_replay(ref, table)
        self.assertNotIn("modal_only", set(table.variant))
        self.assertTrue(split.batch_a.ne(split.batch_b).all())
        self.assertTrue(split.donor_pairs.eq(6).all())
        balanced = table.set_index("variant").loc["balanced"]
        self.assertEqual(balanced.cells_per_draw, 320)
        series = reps.loc[reps.variant == "balanced", "gap"]
        self.assertEqual(len(series), 3)
        self.assertAlmostEqual(balanced.gap, series.mean())
        self.assertEqual(series.nunique(), 3)
        repeated = s.expression_audit(x, part, plans, repeats=3, draws=100)[2]
        pd.testing.assert_frame_equal(reps, repeated)

    def test_missing_cache_stays_offline(self):
        with TemporaryDirectory() as d, patch.object(s.da, "get") as get:
            with self.assertRaises(FileNotFoundError):
                s.run(d, Path(d)/"out")
            get.assert_not_called()

    def test_report_with_synthetic_cache(self):
        x, part, plans = fixture()
        part["predictions"] = "single"
        labels = plans["IN"][1]
        mask = np.ones(x.shape[1], bool)
        ref = s.a.score(x, part, plans, mask)[0]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = root / "cache" / "ucsc_tf_screen"
            cache.mkdir(parents=True)
            (cache / "meta.tsv").touch()
            hashes = {"meta.tsv": s.da.SHA}
            for name in s.files.FILES:
                (cache / name).touch()
                hashes[name] = "abc"
            prior = root / "prior"
            prior.mkdir()
            (prior / "manifest.json").write_text(json.dumps(dict(status="complete", sha256=hashes)))
            ref.to_csv(prior / "agreement.csv", index=False)
            raw = pd.DataFrame(dict(cellId=part.index))
            with (patch.object(s, "cohort", return_value=(raw, part, part, plans)),
                  patch.object(s.files, "verify", return_value="abc"),
                  patch.object(s.files, "axes", return_value=(part.index, mask, len(labels))),
                  patch.object(s.a, "EXPECTED", (len(part), len(labels))),
                  patch.object(s.files, "read_matrix", return_value=x),
                  patch.object(s.files, "normalized", return_value=(x, {}))):
                dest = root / "out"
                table, _, _ = s.run(root, dest, previous=prior)
                self.assertTrue((dest / "review.txt").is_file())
                self.assertIn("modal_only", set(table.variant))
                record = json.loads((dest / "manifest.json").read_text())
                self.assertTrue(record["replay_verified"])
                self.assertEqual(record["status"], "complete")
                hashes["meta.tsv"] = "different"
                (prior / "manifest.json").write_text(json.dumps(dict(status="complete", sha256=hashes)))
                with self.assertRaisesRegex(ValueError, "different files"):
                    s.run(root, root / "reject", previous=prior)
