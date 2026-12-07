import unittest

import numpy as np
import pandas as pd

from src.fairness import group_rates, wilson_interval, worst_gap
from src.preprocess import build_preprocessor


class AuditTests(unittest.TestCase):
    def test_wilson_boundary_and_no_data(self):
        low, high = wilson_interval(0, 10)
        self.assertAlmostEqual(low, 0.)
        self.assertAlmostEqual(high, .2775328, places=6)
        self.assertTrue(np.isnan(wilson_interval(0, 0)[0]))

    def test_rates_and_sparse_exclusion(self):
        y = pd.Series([0] * 20 + [1] * 20 + [0] * 20 + [1] * 20 + [1])
        sensitive = pd.DataFrame({'sex': [1] * 40 + [2] * 40 + [3],
                                  'education': 1, 'marriage': 1, 'age': 35})
        pred = np.array([0] * 40 + [1] * 41)
        rates = group_rates(y, pred, sensitive)
        self.assertEqual(worst_gap(rates), 1.)
        self.assertFalse(rates.query("attribute == 'sex' and group == '3'").eligible.iloc[0])
        with self.assertRaises(ValueError):
            group_rates(y, pred, sensitive.iloc[::-1])

    def test_demographics_excluded_from_transformer(self):
        preprocessor = build_preprocessor(include_demographics=False)
        columns = [c for _, _, cols in preprocessor.transformers for c in cols]
        self.assertTrue(columns)
        self.assertTrue(set(columns).isdisjoint({'sex', 'education', 'marriage', 'age'}))


if __name__ == '__main__':
    unittest.main()
