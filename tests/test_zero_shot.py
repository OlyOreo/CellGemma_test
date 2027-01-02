import ast
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd
from scipy import sparse

from brain_profiles import neuronal as n, zero_shot as z


class TestFrozen(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name)
        self.examples, self.b = n.demo()
        self.e = self.examples[0]

    def test_template_no_outcome_leak(self):
        prompt, ref = z.prepare(self.e, self.b)
        alt = replace(self.e, measured=self.e.measured[::-1])
        self.assertEqual(z.prepare(alt, self.b)[0], prompt)
        self.assertTrue(prompt.startswith(z.PREAMBLE + "\n\nGene knockdown: Mock condition."))
        self.assertTrue(prompt.endswith("\nTarget: "))
        self.assertEqual(len(prompt.split("Source: ")[1].split("\n")[0].split()), 1000)
        self.assertTrue((ref >= 0).all())
        np.testing.assert_allclose(ref, np.maximum(0, self.e.source +
            np.array(list(self.b.global_shift.values()), dtype=np.float32)))

    def test_rank_and_filter(self):
        self.assertEqual(z.parse("-B +b +XYZ +a -C noise", ("A","B","C")), ([0],[1,2],3))
        truth = np.array([2, -1, 0])
        self.assertEqual(z.rank_agreement([0],[1],truth), 1)
        self.assertEqual(z.rank_agreement([1],[0],truth), 0)
        self.assertEqual(z.rank_sentence(np.array([1, 0, 3]), ["A","B","C"]), "C A")

    def test_outcome_only_used_in_scoring(self):
        r, pred = z.evaluate(self.e, self.b, self.cache)
        changed, new_pred = z.evaluate(replace(self.e, measured=self.e.source), self.b, self.cache)
        self.assertEqual(r["key"], changed["key"])
        self.assertTrue(np.isnan(changed["pearson_delta"]))
        np.testing.assert_array_equal(pred.predicted, new_pred.predicted)
        self.assertAlmostEqual(r["rmse_delta"], np.sqrt(np.mean(
            (pred.predicted_delta-pred.observed_delta)**2)), places=6)
        self.assertAlmostEqual(r["rmse_gain_over_reference"],
                               r["reference_rmse_delta"] - r["rmse_delta"])

    def test_approach_b_reuses_generation_c_does_not(self):
        original = self.b.generator
        original.generate = Mock(wraps=original.generate)
        r, p = z.evaluate(self.e, self.b, self.cache)
        next_decoder = Mock(identity="other-decoder", reconstruct=lambda u,d,b: b)
        new_b = replace(self.b, decoder=next_decoder)
        r2, p2 = z.evaluate(self.e, new_b, self.cache)
        self.assertEqual(original.generate.call_count, 1)
        self.assertEqual(r["key"], r2["key"])
        self.assertFalse(p.predicted.equals(p2.predicted))
        original.identity = "new-generator"
        r3, _ = z.evaluate(self.e, self.b, self.cache)
        self.assertNotEqual(r3["key"], r["key"])
        z.evaluate(self.e, self.b, self.cache, seed=13)
        z.evaluate(self.e, self.b, self.cache, limit=128)
        self.assertEqual(original.generate.call_count, 4)

    def test_invalid_and_incomplete(self):
        for i, (gen, status) in enumerate([(z.Generation("+TEST0001",False),"truncated"),
                                              (z.Generation("unknown",True),"empty")]):
            self.b.generator.generate = Mock(return_value=gen)
            row, frame = z.evaluate(self.e, self.b, self.cache, seed=i)
            self.assertEqual(row["status"], status)
            self.assertIsNone(frame)
            self.assertNotIn("rmse_delta", row)
        with self.assertRaises(ValueError):
            replace(self.e, source=np.array([np.nan]))
        with self.assertRaises(ValueError):
            replace(self.e, genes=("dup", "dup"))

    def test_atlas_no_score(self):
        (self.cache/"run.json").write_text(json.dumps({
            "study":"GSE205642", "samples":["GSM6215859"], "provisional":False,
            "scale":"donor or line balanced CPM"}))
        cat = pd.DataFrame([dict(profile="p1", study="GSE205642", n_units=1, flags="single donor")])
        cat.to_csv(self.cache/"profiles.csv", index=False)
        pd.DataFrame([[2e5,8e5]], columns=self.e.genes[:2],
                     index=pd.Index(["p1"], name="profile")).to_csv(self.cache/"expression_cpm.csv.gz")
        self.b.descriptions["MYC"] = "example"
        ex, info = n.atlas_example(self.cache, "p1", self.b, set(self.e.genes), min_genes=2)
        self.assertEqual(info["units"], 1)
        self.assertIsNone(ex[0].measured)
        scores = z.run(ex, self.b, self.cache/"atlas")
        self.assertEqual(scores.iloc[0].status, "complete")
        self.assertNotIn("pearson_delta", scores)
        self.assertTrue(z.summarize(scores).empty)
        (self.cache/"run.json").write_text(json.dumps({"study":"GSE205642","provisional":True}))
        with self.assertRaises(ValueError):
            n.atlas_example(self.cache, "p1", self.b, set(self.e.genes), min_genes=2)

    def test_public_benchmark_pairing(self):
        gene = "MOCK"
        split = z.partition(gene)
        self.assertEqual(split, z.partition(gene.lower()))
        self.b.descriptions["MOCK_OTHER"] = "combo"
        obs = pd.DataFrame({"batch":["b","b","b","a","a","c"],
                            "perturbation":["control",gene,"MOCK_OTHER",gene,"control",gene]})
        x = sparse.csr_matrix([[1,2],[3,1],[999,2],[2,7],[8,1],[1,1]])
        args = ("GSE124703",x,obs,self.e.genes[:2],self.b,set(self.e.genes))
        params = dict(min_cells=1,min_features=1,max_targets=20,min_genes=2)
        cases, report = n.benchmark(*args, split=split, **params)
        self.assertEqual([e.sample for e in cases], ["a","b"])
        self.assertEqual(report["eligible_targets"], 1)
        np.testing.assert_allclose(cases[0].source, n.expression([8,1]))
        np.testing.assert_allclose(cases[1].measured, n.expression([3,1]))
        with self.assertRaises(ValueError):
            n.benchmark(*args, split=({"development","holdout"}-{split}).pop(), **params)
        with self.assertRaises(ValueError):
            n.benchmark(*args, split=split, min_cells=2,min_genes=2,min_features=1)

    def test_features(self):
        ids, names = n.align(["test0001","test0002","TEST0001","other"],self.b,
                             set(self.e.genes), min_genes=1)
        self.assertEqual(ids.tolist(), [1])
        self.assertEqual(names, ("TEST0002",))
        with self.assertRaises(ValueError):
            n.align(["ENSG0001"],self.b,set(self.e.genes))
        with self.assertRaises(ValueError):
            n.expression([0,0])

    def test_export_and_summary(self):
        r = z.run(self.examples,self.b,self.cache/"run",seeds=(1,2))
        self.assertEqual(len(r),4)
        self.assertEqual(len(list((self.cache/"run").glob("prediction*"))),4)
        table = z.summarize(r)
        self.assertEqual(table.iloc[0].targets,1)
        self.assertAlmostEqual(table.iloc[0].rmse_delta,r.rmse_delta.mean())
        self.assertTrue(z.summarize(r.assign(status="empty")).empty)

    def test_notebook(self):
        nb = json.loads(Path("notebooks/02_zero_shot.ipynb").read_text(encoding="utf8"))
        for c in nb["cells"]:
            if c["cell_type"] == "code":
                ast.parse("".join(c["source"]))
                self.assertFalse(c["outputs"])
