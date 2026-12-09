"""Both deployment entry points must expose the same decision and training UI."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class PublicAppTests(unittest.TestCase):
    def test_public_url_runs_unified_dashboard(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / 'public_app/streamlit_app.py')
        ).run(timeout=60)
        self.assertEqual(len(app.exception), 0)
        mode = next(item for item in app.radio if item.label == '資料來源')
        self.assertEqual(mode.value, '專題已訓練結果')
        self.assertEqual(len(app.get('file_uploader')), 0)
        self.assertFalse(any(item.label == '開始三模型訓練' for item in app.button))
        self.assertGreaterEqual(len(app.get('plotly_chart')), 4)

        alpha = next(item for item in app.select_slider if item.label == 'alpha（雙尾總機率）')
        self.assertEqual(list(alpha.options), ['0.1', '0.2', '0.3', '0.4'])
        alpha.set_value(.3).run(timeout=60)
        self.assertEqual(len(app.exception), 0)

        next(item for item in app.radio if item.label == '資料來源').set_value('自行匯入／訓練').run(timeout=60)
        self.assertEqual(len(app.exception), 0)
        self.assertGreaterEqual(len(app.get('file_uploader')), 2)
        self.assertTrue(any(item.label == '開始三模型訓練' for item in app.button))


if __name__ == '__main__':
    unittest.main()
