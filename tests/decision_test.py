"""Real scoring formulas and shared-sample behavior for decision views."""
import sys
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forecasting.decision import model_choice, performance_table, xyz_catalog


def fixture():
    frame = pd.DataFrame({
        'Store': [1, 1, 2, 3], 'Dept': [1, 1, 1, 1],
        'Date': ['2020-01-03', '2020-01-10', '2020-01-03', '2020-01-03'],
        'XYZ': ['X', 'X', 'Y', 'Z'], 'CV': [.2, .2, .5, .8],
        'Weekly_Sales': [10., 0., 20., 30.], 'IntervalAlpha': [.2] * 4,
    })
    for model, mid in {'HW': [12., 5., 18., 33.],
                       'LGBM': [10., 0., 19., 31.],
                       'LSTM': [11., 1., 21., 29.]}.items():
        frame[f'P10_{model}'] = np.array(mid) - 5
        frame[f'P50_{model}'] = mid
        frame[f'P90_{model}'] = np.array(mid) + 5
    return frame


class DecisionTests(unittest.TestCase):
    def test_actual_point_errors_and_zero_denominator(self):
        scores = performance_table(fixture())
        self.assertEqual(len(scores), 12)
        hw = scores[(scores['分群'] == '整體') & (scores['模型'] == 'HW')].iloc[0]
        self.assertAlmostEqual(hw.MAE, 3.)
        self.assertAlmostEqual(hw.MAPE, (2 / 10 + 2 / 20 + 3 / 30) / 3)
        self.assertEqual(hw['MAPE樣本數'], 3)
        self.assertEqual(hw['共同樣本數'], 4)
        self.assertAlmostEqual(hw['名目覆蓋率'], .8)

    def test_shared_finite_samples_and_missing_actuals(self):
        frame = fixture()
        frame.loc[3, 'P90_LSTM'] = np.nan
        scores = performance_table(frame)
        self.assertTrue(scores[scores['分群'].eq('整體')]['共同樣本數'].eq(3).all())
        self.assertTrue(scores[scores['分群'].eq('整體')]['MAPE樣本數'].eq(2).all())
        frame['Weekly_Sales'] = np.nan
        self.assertTrue(performance_table(frame).empty)
        self.assertTrue(performance_table(frame.drop(columns='P50_LSTM')).empty)

    def test_model_choice_and_classification_use_real_rows(self):
        scores = performance_table(fixture())
        ranking = model_choice(scores, '整體', '降低平均絕對誤差（MAE）')
        self.assertEqual(ranking.iloc[0]['模型'], 'LGBM')
        catalog = xyz_catalog(fixture())
        self.assertEqual(len(catalog), 3)
        self.assertEqual(catalog.XYZ.tolist(), ['X', 'Y', 'Z'])
        self.assertTrue(catalog.CV.notna().all())


if __name__ == '__main__':
    unittest.main()
