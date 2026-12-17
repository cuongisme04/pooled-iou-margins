"""Positive replay and deliberately corrupted proofs, using only the standard library."""
import copy
import json
import sys
import unittest
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check
import synthetic


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = check.read(HERE / "certificate.json")
        cls.verified = check.verify(cls.data)

    def reject(self, record, reason):
        with self.assertRaisesRegex(ValueError, reason):
            check.verify(record)

    def test_regenerate_confusion_matrices(self):
        self.assertEqual((synthetic.N, synthetic.K, synthetic.PIXELS),
                         (check.N, check.K, check.PIXELS))
        for i, unit in enumerate(self.data["units"]):
            self.assertEqual(unit["confusion"], synthetic.image(i))

    def test_thorough_replay(self):
        for arm in ("P", "I"):
            p = self.verified[arm]
            self.assertEqual(len(p["principal_minors"]), 2*check.K)
            self.assertTrue(all(int(x) > 0 for x in p["principal_minors"]))
            self.assertLessEqual(Fraction(p["lower"]), Fraction(self.verified["feasible"]))

    def test_strict_decisions(self):
        self.assertEqual(check.decision(1, 1, 1, 1), "initial")
        self.assertEqual(check.decision(2, 1, 1, 1), "loss")
        self.assertEqual(check.decision(3, 2, 1, 1), "open")

    def test_duplicate_keys(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            json.loads('{"weight":1,"weight":2}', object_pairs_hook=check.unique)

    def test_changed_truth(self):
        record = copy.deepcopy(self.data)
        a = record["units"][0]["confusion"][1]
        a[0][0] -= 1
        a[1][0] += 1
        self.reject(record, "ground truth differs")

    def test_changed_union(self):
        record = copy.deepcopy(self.data)
        record["units"][0]["U"][0][0] += 1
        self.reject(record, "count mismatch")

    def test_invalid_integer(self):
        record = copy.deepcopy(self.data)
        record["units"][0]["T"][0][0] = True
        self.reject(record, "integer vector")

    def test_unit_order(self):
        record = copy.deepcopy(self.data)
        record["units"].reverse()
        self.reject(record, "unit order")

    def test_weight_mapping(self):
        record = copy.deepcopy(self.data)
        record["units"][0]["weight"] = 3-record["anchor"][0]
        self.reject(record, "weight mapping")

    def test_infeasible_weight(self):
        record = copy.deepcopy(self.data)
        record["units"][0]["weight"] = record["anchor"][0] = 3
        self.reject(record, "twofold anchor")

    def test_invalid_range_bound(self):
        record = copy.deepcopy(self.data)
        record["range_gap"] = str(Fraction(record["range_gap"])+1)
        self.reject(record, "polygon radius residual")

    def test_nonpositive_pivot(self):
        record = copy.deepcopy(self.data)
        record["fits"]["P"]["diagonal"] = [1]*check.N
        self.reject(record, "nonpositive Schur pivot")

    def test_forged_record(self):
        # A one-tick change suffices for rejection even if signs are unchanged.
        record = copy.deepcopy(self.data)
        record["checked"]["P"]["rounded_rows"][0][0] += 1
        self.reject(record, "incorrect stored verification output")

    def test_bad_fraction(self):
        record = copy.deepcopy(self.data)
        record["fits"]["P"]["scale"][0] = "2/2"
        self.reject(record, "noncanonical fraction")


if __name__ == "__main__":
    unittest.main(verbosity=2)
