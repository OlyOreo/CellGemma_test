"""Synthetic, offline checks for Notebook 29."""
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import hashlib
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import pearsonr

from brain_profiles import lineage_replication as l


class Replication(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2900)
        self.x = rng.normal(size=(4,2,3,60))
        self.y = rng.normal(size=(5,2,3,60))

    def test_pearson_and_permutations(self):
        result = l.compare(self.x,self.y,l.PRIMARY)
        ref = self.x.mean(axis=(0,1))
        ref -= ref.mean(axis=0)
        observed = self.y.mean(axis=1)
        observed -= observed.mean(axis=1,keepdims=True)
        cor = np.array([[[pearsonr(a,b)[0] for b in group] for a in ref] for group in observed])
        diag = np.eye(3,dtype=bool)
        expected = cor[:,diag].mean()-cor[:,~diag].mean()
        self.assertAlmostEqual(result["summary"].iloc[0].gap,expected)
        np.testing.assert_allclose(result["correlations"].r,cor.ravel(),atol=1e-12)
        for i,donor in enumerate(l.PRIMARY):
            subset = np.delete(cor,i,axis=0)
            gap = subset[:,diag].mean()-subset[:,~diag].mean()
            self.assertAlmostEqual(result["omissions"].set_index("omitted").loc[donor,"gap"],gap)
        for order in permutations(range(3)):
            key = "/".join(l.TARGETS[j] for j in order)
            got = result["assignments"].set_index("order").loc[key,"matched"]
            self.assertAlmostEqual(got,cor[:,range(3),order].mean())
        self.assertEqual(len(result["assignments"]),6)

    def test_matching_and_reversal(self):
        y = np.tile(self.x.mean(axis=0),(5,1,1,1))
        direct = l.compare(self.x,y,l.PRIMARY)
        self.assertAlmostEqual(direct["summary"].iloc[0].matched,1.)
        self.assertEqual(direct["summary"].iloc[0].ties_or_better,1)
        np.testing.assert_allclose(direct["contrasts"].r,1.)
        wrong = l.compare(self.x,y[:,:,[1,2,0]],l.PRIMARY)
        self.assertLess(wrong["summary"].iloc[0].gap,0)
        self.assertEqual(wrong["assignments"].iloc[0].order,"SOX2/ARX/NR2E1")

    def test_ties_and_constant_profiles(self):
        y = np.tile(self.x.mean(axis=0),(5,1,1,1))
        y[:,:,1] = y[:,:,0]
        grids = np.tile(np.eye(3),(5,1,1))
        grids[:,:,1] = grids[:,:,0]
        self.assertGreater(l.assignments(grids).ties_or_beats_correct.sum(),1)
        with self.assertRaises(ValueError):
            l.compare(self.x,y,l.PRIMARY)

    def test_capture_baseline_invariance(self):
        extra = np.random.default_rng(30).normal(size=(5,2,1,60))*10
        ref = l.compare(self.x,self.y,l.PRIMARY)
        got = l.compare(self.x+extra[:4],self.y+extra,l.PRIMARY)
        for name in ("targets","omissions","donors","capture_agreement"):
            np.testing.assert_allclose(got[name].gap,ref[name].gap,atol=1e-12)
        np.testing.assert_allclose(got["contrasts"].r,ref["contrasts"].r,atol=1e-12)

    def test_bad_donors_and_dimensions(self):
        for y,ids in [(self.y,("same",)*5), (self.y[:3],l.PRIMARY),
                      (self.y[:,:,:2],l.PRIMARY), (self.y[:,:,:,:59],l.PRIMARY),
                      (self.y*np.nan,l.PRIMARY)]:
            with self.assertRaises(ValueError):
                l.compare(self.x,y,ids)

    def test_original_omissions_recompute_reference(self):
        rows = l.compare(self.x,self.y,l.PRIMARY)["omissions"].set_index("omitted")
        for i in range(4):
            template = np.delete(self.x,i,axis=0).mean(axis=0)
            new = np.repeat(template[None],4,axis=0)
            ref = l.compare(new,self.y,l.PRIMARY)["summary"].iloc[0].gap
            self.assertAlmostEqual(ref,rows.loc[f"O{i+1}","gap"])

    def test_output_bundle(self):
        with TemporaryDirectory() as td:
            arrays = {key:self.y for key in l.METHODS}
            arrays["cells6"] = np.concatenate([self.y,self.y[:1]],axis=0)
            path = Path(td)/"report"
            tables = l.evaluate(self.x,arrays,pd.DataFrame({"n":[1]}),{"model_fitted":False},path)
            self.assertEqual(len(tables["assignments"]),24)
            self.assertEqual(len(tables["correlations"]),189)
            self.assertTrue((path/"manifest.json").is_file())
            with self.assertRaises(FileExistsError):
                l.evaluate(self.x,arrays,pd.DataFrame(),{},path)


class CaptureMeans(unittest.TestCase):
    def setUp(self):
        self.blocks = [("L01","a"),("L01","b")]
        rows, values = [], []
        for d,b in self.blocks:
            for t,label in enumerate(l.ARMS):
                for j in [0]*5+list(range(1,10)):
                    rows.append(dict(donor=d,batch_name=b,Gene_target=label,
                                     unique_clone=f"{b}.{t}.{j}",clean=True))
                    values.append([float(t==0 and j==0),float(t),1.])
        rows.append(dict(donor="L01",batch_name="a",Gene_target=l.ARMS[0],
                         unique_clone="excluded",clean=False))
        values.append([35.,0.,1.])
        self.cells = pd.DataFrame(rows)
        self.x = sparse.csr_matrix(values)

    def test_distinct_clone_and_cell_weights(self):
        def get(by_clone,clean):
            return l.profiles(self.x,self.cells,self.blocks,by_clone=by_clone,clean=clean)[0]
        z = get(True,True)
        self.assertEqual(z.shape,(1,2,3,3))
        np.testing.assert_allclose(z[0,:,0,0],.1)
        np.testing.assert_allclose(z[0,0,:,1],[-3,-2,-1])
        np.testing.assert_allclose(get(False,True)[0,:,0,0],5/14)
        self.assertAlmostEqual(get(False,False)[0,0,0,0],40/15)

    def test_missing_controls_and_few_clones(self):
        missing = self.cells.copy()
        missing.loc[missing.Gene_target==l.lc.NT,"clean"] = False
        few = self.cells.copy()
        few.loc[:7,"unique_clone"] = "one"
        for f in [missing,few]:
            with self.assertRaises(ValueError):
                l.profiles(self.x,f,self.blocks,by_clone=True,clean=True)

    def test_aggregate_manifest_and_counts(self):
        cells = self.cells.copy()
        cells["Expressed Genes"] = np.diff(self.x.indptr)
        cells["n_genes_by_counts"] = 99
        rows = []
        for d,b in self.blocks:
            for unit in ("cells","unshared_consistent_clones"):
                n = 10 if unit.endswith("clones") else 14
                rows.append(dict(donor=d,batch_name=b,unit=unit,ARX=n+int(n==14 and b=="a"),
                                 NR2E1=n,SOX2=n,NT=n))
        grid = pd.DataFrame(rows)
        args = (np.zeros((4,2,3,3)),np.ones(3,bool),np.ones(len(cells),bool),
                cells,self.blocks,self.blocks,grid,{},self.x)
        _,arrays,counts,info = l.aggregate_counts(*args)
        self.assertEqual(set(arrays),set(l.METHODS))
        self.assertEqual(info["source_matrix"],l.BASE+"matrix.mtx.gz")
        self.assertFalse(info["model_fitted"])
        self.assertEqual(counts.clones.min(),10)
        grid.loc[0,"NT"] = 55
        with self.assertRaisesRegex(ValueError,"drifted"):
            l.aggregate_counts(*args)

    def test_download_is_separate(self):
        name = "matrix.mtx.gz"
        expected = l.sf.FILES[name]
        with TemporaryDirectory() as td, patch.object(l.sf.requests,"get") as get:
            body = b"small lineage fixture"
            specs = {name:(len(body),hashlib.md5(body,usedforsecurity=False).hexdigest()[:10])}
            r = get.return_value.__enter__.return_value
            r.status_code,r.headers = 200,{}
            r.raw.stream.return_value = [body]
            with patch.object(l,"FILES",specs):
                l.fetch(td)
                l.fetch(td)
            self.assertEqual(get.call_count,1)
            self.assertEqual(get.call_args.args[0],l.BASE+name)
            self.assertEqual((Path(td)/name).read_bytes(),body)
            self.assertEqual(l.sf.FILES[name],expected)

    def test_small_matrix_and_counts(self):
        with TemporaryDirectory() as td:
            path = Path(td)/"matrix.mtx.gz"
            with gzip.open(path,"wb") as out:
                out.write(b"%%MatrixMarket matrix coordinate real general\n%\n3 3 4\n"
                          b"1 1 1\n2 1 3\n2 2 2\n3 3 5\n")
            x = l.sf.read_matrix(path,3,[True,False,True],chunksize=2)
            meta = pd.DataFrame({"Expressed Genes":[2,1],"n_genes_by_counts":[3,3]})
            v,units = l.sf.normalized(x,meta)
            self.assertEqual(units["units"],"integer counts")
            np.testing.assert_allclose(v.toarray(),np.log1p([[2500.,7500.,0.],[0.,0.,10000.]]))
            with self.assertRaises(ValueError):
                l.sf.normalized(x,meta.iloc[::-1])
            with self.assertRaises(ValueError):
                l.reference(path)


if __name__ == "__main__":
    unittest.main()
