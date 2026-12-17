"""Run the independent verifier on the original and on single-field changes."""

import json
import subprocess
import sys
import unittest
from fractions import Fraction
from pathlib import Path


HERE = Path(__file__).resolve().parent


def invoke(*args, text=None):
    return subprocess.run([sys.executable, "-IB", str(HERE / "verify.py"), *args],
                          input=text, text=True, capture_output=True)


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.record = json.loads((HERE / "certificate.json").read_text(encoding="utf-8"))

    def reject(self, message):
        result = invoke("-", text=json.dumps(self.record))
        self.assertEqual(result.returncode, 1)
        self.assertIn("REJECTED: " + message, result.stderr)
        self.assertEqual(result.stdout, "")

    def test_original_and_typeset_values(self):
        original = invoke()
        self.assertEqual(original.returncode, 0, original.stderr)
        self.assertIn("VERIFIED", original.stdout)
        macros = invoke("--tex")
        self.assertEqual(macros.returncode, 0, macros.stderr)
        self.assertEqual(macros.stdout, (HERE / "numbers.tex").read_text(encoding="utf-8"))

    def test_changed_profile_coefficient(self):
        c = Fraction(self.record["profile"][1])
        self.record["profile"][1] = str(c + Fraction(1, 10**12))
        self.reject("profile coefficients")

    def test_shifted_safe_factor(self):
        self.record["safe"]["factor"] = "13/8"
        self.reject("safe endpoint")

    def test_shifted_loss_factor(self):
        self.record["loss"]["factor"] = "7/4"
        self.reject("witness factor")

    def test_permuted_witness_with_the_same_ratio(self):
        self.record["loss"]["weights"] = [5, 3, 3]
        self.reject("witness score")

    def test_invalid_diagonal(self):
        self.record["diagonal"][0] = "1/1000"
        self.reject("diagonal certificate failed")

    def test_corrupted_input_preserving_truth_counts(self):
        self.record["groups"][0][0][0][0] = [3, 1]
        self.reject("original lead")

    def test_changed_grouped_proof(self):
        self.record["signed_minima"][0][0] = "1/100"
        self.reject("grouped coefficient minima")


if __name__ == "__main__":
    unittest.main()
