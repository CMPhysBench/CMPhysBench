"""Regression tests for dimensional consistency in SEED numeric scoring."""

import unittest

from SEED.SEED import SEED


class TestNumericUnitCompatibility(unittest.TestCase):
    def test_incompatible_units_score_zero(self):
        cases = [
            (r"100\,\mathrm{Hz}", r"100\,\mathrm{ns}"),
            (r"100\,\mathrm{mV}", r"100\,\mathrm{meV}"),
            (r"0\,\mathrm{MHz}", r"0\,\mathrm{ns}"),
            (r"-2.5\,\mathrm{eV}", r"-2.5\,\mathrm{V}"),
            (r"10\,\mathrm{m}", r"10\,\mathrm{s}"),
            (r"100\,\mathrm{degC}", r"100\,\mathrm{K}"),
        ]
        for ref, pred in cases:
            with self.subTest(ref=ref, pred=pred):
                score, *_ = SEED(ref, pred, "Numeric")
                self.assertEqual(score, 0)

    def test_equivalent_units_keep_full_credit(self):
        cases = [
            (r"1\,\mathrm{MHz}", r"1000\,\mathrm{kHz}"),
            (r"10\,\mathrm{m}", r"1000\,\mathrm{cm}"),
            (r"1\,\mathrm{eV}", r"1.602e-19\,\mathrm{J}"),
            (r"1\,\mathrm{us}", r"1000\,\mathrm{ns}"),
            (r"100\,\mathrm{degC}", r"373.15\,\mathrm{K}"),
        ]
        for ref, pred in cases:
            with self.subTest(ref=ref, pred=pred):
                score, *_ = SEED(ref, pred, "Numeric")
                self.assertEqual(score, 100)

    def test_compatible_wrong_scale_scores_zero(self):
        score, *_ = SEED(r"1\,\mathrm{MHz}", r"1000\,\mathrm{Hz}", "Numeric")
        self.assertEqual(score, 0)

    def test_compatible_same_unit_tolerance_unchanged(self):
        self.assertEqual(SEED(r"1\,\mathrm{MHz}", r"1.005\,\mathrm{MHz}", "Numeric")[0], 100)
        self.assertEqual(SEED(r"1\,\mathrm{MHz}", r"1.05\,\mathrm{MHz}", "Numeric")[0], 0)


if __name__ == "__main__":
    unittest.main()
