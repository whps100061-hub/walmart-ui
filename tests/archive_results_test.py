"""The public comparison must use the supplied Colab outputs at alpha=0.2."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forecasting.archive_results import ARCHIVE, DATA
from forecasting.charts import matrix
from forecasting.decision import performance_table
from forecasting.prepared import load


class ArchiveResultsTests(unittest.TestCase):
    def test_archive_drives_all_three_models_and_local_levels_remain_distinct(self):
        metadata = json.loads((ARCHIVE / 'metadata.json').read_text(encoding='utf-8'))
        frame = pd.read_parquet(ARCHIVE / 'alpha-0.2.parquet')
        self.assertEqual(len(frame), 153803)
        self.assertEqual(frame.IntervalAlpha.unique().tolist(), [0.2])
        self.assertEqual(frame.Date.nunique(), 52)
        self.assertEqual(metadata['missing_cv_rows'], 7633)
        self.assertEqual(metadata['missing_cv_series'], 321)
        self.assertEqual(metadata['crossed_endpoints']['LGBM'], 297)
        self.assertEqual(len(metadata['evaluation']), 12)
        self.assertTrue(all((ARCHIVE / entry['file']).is_file() for entry in metadata['figures']))
        scores = performance_table(frame)
        self.assertEqual(len(scores), 12)
        overall = scores[scores['分群'].eq('整體')].set_index('模型')
        self.assertEqual(set(overall.index), {'HW', 'LGBM', 'LSTM'})
        self.assertTrue(np.isclose(overall.loc['LGBM', '實際覆蓋率'], .744250762338836))
        self.assertTrue(np.isclose(overall.loc['LGBM', 'MIS'], 7806.788328, atol=1e-5))
        self.assertEqual(len([item for item in matrix(frame, weeks=4).layout.annotations
                              if item.text.startswith('MIS')]), 12)

        archive_bundle = load(.2)
        self.assertTrue(archive_bundle['archive_result'])
        self.assertEqual(len(archive_bundle['predictions']), len(frame))
        for alpha in (.1, .3, .4):
            local_bundle = load(alpha)
            self.assertFalse(local_bundle.get('archive_result', False))
            self.assertIn('本機既有', local_bundle['source_label'])
        local = pd.read_parquet(DATA / 'alpha-0.2.parquet')
        matched = frame.merge(local[['Store', 'Dept', 'Date', 'Weekly_Sales', 'P50_LGBM']],
                              on=['Store', 'Dept', 'Date'], validate='one_to_one',
                              suffixes=('', '_local'))
        self.assertEqual(len(matched), len(frame))
        self.assertTrue(np.allclose(matched.Weekly_Sales, matched.Weekly_Sales_local))
        self.assertGreater((matched.P50_LGBM - matched.P50_LGBM_local).abs().mean(), 400)


if __name__ == '__main__':
    unittest.main()
