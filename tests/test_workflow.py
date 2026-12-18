import ast
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import tempfile
import gzip

import pandas as pd
import numpy as np
from scipy import io, sparse
from brain_profiles import core, review, data


class Workflow(unittest.TestCase):
    def test_demo_and_registry(self):
        x, obs, genes = review.demo()
        atlas = core.profiles(x, obs, genes)
        self.assertTrue(atlas.catalog.index.is_unique)
        self.assertTrue(atlas.members.profile.isin(atlas.catalog.index).all())
        self.assertTrue(atlas.catalog.query("n_units == 1").min_leave_one_unit_out_top1000.isna().all())
        self.assertFalse(atlas.catalog.query("n_units > 1").min_leave_one_unit_out_top1000.isna().any())
        for key, frame in atlas.members.groupby("profile"):
            counts = atlas.sample_counts.loc[frame.count_row].to_numpy()
            recon = np.average(counts / counts.sum(axis=1, keepdims=True), axis=0, weights=frame.weight)
            np.testing.assert_allclose(atlas.expression.loc[key], recon * 1e6)

    def test_study_boundaries(self):
        x, obs, genes = review.demo()
        obs.loc[obs["sample"] == "S0", "study"] = "SECOND"
        obs.loc[obs["sample"] == "S1", "cell_type"] = "unassigned"
        a = core.profiles(x, obs, genes, pooled=True)
        self.assertEqual(a.catalog.loc["pooled/adult/neuron/all/all", "n_units"], 2)
        self.assertEqual(a.catalog.loc["SIM/adult/neuron/all/all", "n_units"], 1)
        self.assertNotIn("unassigned", a.catalog.cell_type.values)

    def test_qc(self):
        a = SimpleNamespace(X=sparse.csr_matrix([[1, 2], [0, 0], [0, 2]]),
                            obs=pd.DataFrame(index=["a", "b", "c"]), var_names=["GLUL","AQP4"])
        review.prepare(a, min_genes=2)
        self.assertEqual(a.obs.keep.tolist(), [True, False, False])
        self.assertEqual(a.obs.suggestion.tolist(), ["astrocyte", "unassigned", "unassigned"])

    def test_parse_matrix(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            prefix = "GSM8029856_"
            pd.DataFrame({"sample": ["A", "B", "C"]}).to_csv(
                base / (prefix+"cell_metadata.csv.gz"), index=False)
            pd.DataFrame({"gene_name": ["X", "Y"]}).to_csv(
                base / (prefix+"all_genes.csv.gz"), index=False)
            with gzip.open(base / (prefix+"DGE.mtx.gz"), "wb") as f:
                io.mmwrite(f, sparse.csr_matrix([[1,2,3], [4,5,6]]))
            with patch("brain_profiles.data.get", side_effect=lambda url, path: path):
                x, obs, var = data.parse_forebrain(base)
            self.assertEqual(x.shape, (3, 2))
            self.assertEqual(var.index.tolist(), ["X","Y"])
            self.assertEqual(obs["sample"].tolist(), ["A", "B", "C"])

    def test_notebook(self):
        nb = json.loads(Path("notebooks/01_brain_profiles.ipynb").read_text(encoding="utf8"))
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))
                self.assertFalse(cell["outputs"])
