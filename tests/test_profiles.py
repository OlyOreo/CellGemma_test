import gzip
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse, io

from brain_profiles.core import age_group, profiles, stability
from brain_profiles.review import combine, demo, review, suggest
from brain_profiles.data import read_mtx, supplement_url, tenx_files, CONTROLS


class Profiles(unittest.TestCase):
    def setUp(self):
        self.x, self.obs, self.genes = demo()

    def test_weights(self):
        x = sparse.csr_matrix([[4, 0], [4, 0], [0, 1], [0, 10]])
        obs = self.obs.iloc[:4].copy()
        obs["source"] = "organoid"
        obs["age_years"] = np.nan
        obs["sample"] = ["a", "a", "b", "c"]
        obs["unit"] = ["line1", "line1", "line1", "line2"]
        obs["day"] = [30, 30, 60, 60]
        result = profiles(x, obs, ["X", "Y"])
        key = "SIM/organoid/astrocyte/all/all"
        np.testing.assert_allclose(result.expression.loc[key], [250000, 750000])
        np.testing.assert_allclose(result.members.groupby("profile").weight.sum(), 1)
        self.assertEqual(result.catalog.loc[key].n_units, 2)
        self.assertEqual(result.catalog.loc[key].n_samples, 3)
        self.assertEqual(result.catalog.loc[key].n_cells, 4)
        self.assertEqual(result.catalog.loc["SIM/organoid/astrocyte/age/D60"].n_units, 2)
        self.assertEqual(result.sample_counts.iloc[0, 0], 8)

    def test_groups(self):
        r = profiles(self.x, self.obs, self.genes)
        self.assertEqual(r.catalog.loc["SIM/adult/neuron/all/all"].n_units, 3)
        self.assertIn("single line", r.catalog.loc["SIM/organoid/neuron/age/D30", "flags"])
        self.assertIn("SIM/organoid/astrocyte/stage/early", r.catalog.index)
        self.assertIn("SIM/adult/astrocyte/age/60+", r.catalog.index)
        np.testing.assert_allclose(r.expression.sum(axis=1), 1e6)
        with tempfile.TemporaryDirectory() as d:
            r.save(d)
            self.assertTrue((Path(d) / "membership.csv").is_file())

    def test_ages(self):
        self.assertEqual([age_group(v) for v in (18, 39.99, 40, 59.99, 60, None)],
                         ["18-39", "18-39", "40-59", "40-59", "60+", ""])
        with self.assertRaises(ValueError):
            age_group(17)
        self.obs["age_years"] = np.nan
        r = profiles(self.x, self.obs, self.genes)
        self.assertFalse(((r.catalog.source == "adult") & (r.catalog.level == "age")).any())

    def test_bad_data(self):
        with self.assertRaises(ValueError):
            profiles(self.x * .15, self.obs, self.genes)
        for column, value in [("unit", ""), ("day", 11), ("sample", ""), ("stage", "new")]:
            with self.assertRaises(ValueError):
                o = self.obs.copy()
                o.loc[0, column] = value
                profiles(self.x, o, self.genes)

    def test_stability(self):
        a = stability(self.x, self.obs, (40, 1000), repeats=2)
        pd.testing.assert_frame_equal(a, stability(self.x, self.obs, (40, 1000), repeats=2))
        self.assertEqual(len(a), 24)
        self.assertTrue((a.cells_per_half == 40).all())
        self.assertTrue(a.top_overlap.dropna().between(0, 1).all())

    def test_annotation_review(self):
        labels, _ = suggest(sparse.csr_matrix([[0, 0], [1, 3]]), ["AQP4", "GLUL"])
        self.assertEqual(labels.tolist(), ["unassigned", "astrocyte"])
        item = self.obs.iloc[:2].copy()
        item["keep"] = True
        item["suggestion"] = "neuron"
        item = review(item, pd.DataFrame({"cell_type": ["OPC"]}, index=[1]), True)
        self.assertEqual(item.cell_type.tolist(), ["neuron", "OPC"])
        with self.assertRaises(ValueError):
            review(item, pd.DataFrame({"unit": ["new"]}, index=[22]))
        x = sparse.csr_matrix([[1, 2], [3, 4]])
        result, _, _ = combine([(x, item, ["A", "B"]), (x[:, ::-1], item, ["B", "A"])])
        np.testing.assert_array_equal(result.toarray(), [[1, 2], [3, 4]] * 2)

    def test_geo(self):
        self.assertEqual(len(CONTROLS), 4)
        self.assertIn("/samples/GSM6215nnn/GSM6215859/", supplement_url("GSM6215859", "file"))
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            prefix = "GSM6215859_Sample1_"
            names = ["features.tsv.gz", "barcodes.tsv.gz", "matrix.mtx.gz"]
            (folder / "record.soft").write_text("\n".join(
                "ftp://example.org/suppl/" + prefix + tail for tail in names))
            with patch("brain_profiles.data.get", side_effect=lambda url, path: path):
                files, _ = tenx_files("GSM6215859", folder)
            with gzip.open(files[names[0]], "wt") as f:
                f.write("id1\tA\nid2\tB\n")
            with gzip.open(files[names[1]], "wt") as f:
                f.write("cell1\ncell2\ncell3\n")
            with gzip.open(files[names[2]], "wb") as f:
                io.mmwrite(f, sparse.coo_matrix([[1, 2, 3], [4, 5, 6]]))
            x, obs, var = read_mtx(files)
            self.assertEqual(x.shape, (3, 2))
            self.assertEqual(x[0, 1], 4)
            self.assertEqual(var.index.tolist(), ["A", "B"])
            self.assertEqual(obs.index.tolist(), ["cell1", "cell2", "cell3"])


if __name__ == "__main__":
    unittest.main()
