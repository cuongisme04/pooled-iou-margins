"""Positive and deliberately corrupted cases for the independent reader."""
from fractions import Fraction as Q
from pathlib import Path
import json
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from replay import verify


class TestReplay(unittest.TestCase):
    def setUp(self):
        self.data = json.loads((HERE / "fixture.json").read_bytes())
        self.base = self.data["base"]
        self.edge = self.data["edge"]

    def rejected(self, reason):
        with self.assertRaisesRegex(ValueError, reason):
            verify(self.data)

    def test_printed_bracket(self):
        base, edge = verify(self.data)
        self.assertEqual(base[3], Q(-11, 4))
        self.assertEqual(edge[:2], (Q(1743589, 2**20), Q(1743590, 2**20)))
        self.assertGreater(edge[2], 0)
        self.assertLess(edge[3], 0)

    def test_failed_matrix(self):
        self.base["diagonal"][0] = 1
        self.rejected("nonpositive Schur pivot")

    def test_omit_gradient_allowance(self):
        # Remove 100/K * Kn(A-1)/S from the penalty, moving the reported
        # constant and the reported outer minimum together.
        omitted = Q(50*2*3, 10**18)
        p = self.base
        p["coeff"][0] = str(Q(p["coeff"][0]) + omitted)
        p["lower"] = str(Q(p["lower"]) + omitted)
        self.rejected("centred coefficients")

    def test_perturb_translation_by_one_tick(self):
        self.edge["tangent"][0] += 1
        self.rejected("centred coefficients")

    def test_global_box_does_not_fit_anchor(self):
        self.edge["anchor"][0] -= 1
        self.rejected("infeasible vertex")

    def test_permute_feasible_weights(self):
        self.edge["anchor"].reverse()
        self.rejected("feasible score")

    def test_permute_input_groups(self):
        # Totals and original lead remain the same.
        for key in ("T", "U"):
            self.data[key].reverse()
        self.rejected("feasible score")

    def test_understate_safe_grid_point(self):
        self.edge["safe"] = str(Q(self.edge["safe"])-Q(1, 2**20))
        self.rejected("last strictly safe grid point")

    def test_replace_lower_with_witness(self):
        self.edge["lower"] = self.edge["upper"]
        self.rejected("outer lower bound")

    def test_bad_scale(self):
        self.base["scale"][0] = "0"
        self.rejected("nonpositive scale")

    def test_float_in_integer_array(self):
        self.data["T"][0][0][0] = 7.0
        self.rejected("expected integers")


if __name__ == "__main__":
    unittest.main()
