"""Synthetic coverage and notebook checks for the public donor audit."""
import json
from pathlib import Path
import tempfile
import unittest
import pandas as pd

from brain_profiles import donor_audit as a


def example():
    rows = []
    for day in ("D0", "D7"):
        for donor in "abcd":
            for kind in ("A", "B"):
                for condition in (a.CONTROL, "X", "Y"):
                    n = 25 if kind == "A" else 2
                    if day == "D0" and donor == "d" and kind == "A" and condition == a.CONTROL:
                        n = 0
                    if day == "D7" and donor == "a" and kind == "B":
                        n = 0
                    rows.extend([(day, donor, kind, condition, "one")] * n)
    return pd.DataFrame(rows, columns=["day", "donor", "cell_type", "condition", "batch"])


class DonorTests(unittest.TestCase):
    def test_no_borrowing_across_types_or_days(self):
        t = a.summarize(example())
        self.assertEqual(len(t["by_donor"]), 8)
        days = t["by_day"].set_index("day")
        self.assertEqual(days.at["D0", "all_1"], 2)
        self.assertEqual(days.at["D0", "all_10"], 0)
        self.assertEqual(days.at["D7", "all_25"], 2)
        types = t["by_type"].set_index(["day", "cell_type"])
        self.assertEqual(types.at[("D0", "A"), "all_1"], 0)
        self.assertEqual(types.at[("D0", "A"), "at_least_three_25"], 2)
        self.assertEqual(types.at[("D7", "B"), "donors_present"], 3)
        self.assertEqual(types.at[("D7", "B"), "all_1"], 0)
        self.assertEqual(types.at[("D7", "B"), "at_least_three_1"], 2)
        self.assertEqual(types.at[("D7", "B"), "min_controls"], 0)
        self.assertEqual(t["by_day"].cells.sum(), len(example()))
        self.assertEqual(t["by_type"].cells.sum(), len(example()))

    def test_require_controls_and_four_donors(self):
        frame = example()
        for bad in (frame[frame.donor != "a"], frame[frame.condition != a.CONTROL]):
            with self.assertRaises(ValueError):
                a.summarize(bad)

    def test_no_borrowing_across_batches(self):
        t = example().query("day == 'D7' and cell_type == 'A'").copy()
        t.loc[t.condition == "X", "batch"] = "other"
        r = a.batch_support(t, list("abcd"), ["X", "Y"])
        self.assertEqual(r["one_or_more_25"], 1)
        self.assertEqual(r["two_or_more_1"], 0)
        self.assertEqual(a.coverage(t, list("abcd"), ["X", "Y"])["all_25"], 2)

    def test_technical_and_combination_exclusions(self):
        rows = pd.DataFrame(dict(cellId=list("abcdefg"), individual=list("abcdabc"),
                                 stage=["S"]*7, timepoint=["D0"]*3 + ["D7"]*4,
                                 batch_name=["L1"]*3 + ["L2"]*4, batch=["B"]*7,
                                 supervised_name=["A"]*6 + ["Technical"],
                                 perturbation=["NT", "Perturbed", "NT", "Perturbed", "WT",
                                               "Perturbed", "NT"],
                                 Gene_target=["non-targeting","X","non-targeting","Y","nan",
                                              "X,Y","non-targeting"]))
        accepted, inv, _ = a.prepare(rows)
        self.assertEqual(len(accepted), 4)
        self.assertEqual(inv.excluded_multi.sum(), 1)
        self.assertEqual(inv.excluded_technical.sum(), 1)
        self.assertEqual(inv.excluded_wt.sum(), 1)
        rows.loc[1, "cellId"] = "a"
        with self.assertRaises(ValueError):
            a.prepare(rows)

    def test_file_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"meta.tsv"
            path.write_text("<html>Login</html>")
            with self.assertRaises(ValueError):
                a.source(tmp, path)

    def test_notebook(self):
        path = Path(__file__).resolve().parents[1]/"notebooks"/"13_donor_audit.ipynb"
        for cell in json.loads(path.read_text(encoding="utf8"))["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), str(path), "exec")
