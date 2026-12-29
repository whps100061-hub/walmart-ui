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
        self.assertGreaterEqual(len(app.get('plotly_chart')), 2)
        self.assertTrue(any('LightGBM 決策主頁' in item.value for item in app.subheader))
        self.assertEqual([item.label for item in app.metric], ['LightGBM · MIS'])
        self.assertEqual(app.metric[0].value, '$7,806.79')
        self.assertTrue(any('零售管理決策支援面板' in item.value for item in app.markdown))

        alpha = next(item for item in app.select_slider if item.label == 'alpha')
        self.assertEqual(list(alpha.options), ['0.1', '0.2', '0.3', '0.4'])
        self.assertEqual(list(next(item for item in app.selectbox if item.label == '門市').options), ['全部', '1', '2', '31'])
        self.assertEqual(list(next(item for item in app.selectbox if item.label == '部門').options), ['全部'])
        self.assertFalse(any(item.label in {'顯示起始週', '測試期顯示週數', '訓練歷史週數'} for item in app.selectbox))
        self.assertTrue(any(item.label == '圖表密度' for item in app.selectbox))
        next(item for item in app.selectbox if item.label == '門市').select(31).run(timeout=60)
        self.assertEqual(list(next(item for item in app.selectbox if item.label == '部門').options), ['3'])
        self.assertEqual(app.session_state['scope_dept'], 3)
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any('門市 31・部門 3' in item.value for item in app.subheader))
        next(item for item in app.selectbox if item.label == '門市').select(2).run(timeout=60)
        self.assertEqual(app.session_state['scope_dept'], 46)
        self.assertTrue(any('整體實際覆蓋率' in item.value and '74.4%' in item.value
                            for item in app.markdown))
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any('門市 2・部門 46' in item.value for item in app.subheader))
        next(item for item in app.selectbox if item.label == '門市').select(1).run(timeout=60)
        self.assertEqual(list(next(item for item in app.selectbox if item.label == '部門').options), ['17'])
        self.assertEqual(app.session_state['scope_dept'], 17)
        self.assertEqual(len(app.exception), 0)
        self.assertTrue(any('門市 1・部門 17' in item.value for item in app.subheader))
        next(item for item in app.select_slider if item.label == 'alpha').set_value(.3).run(timeout=60)
        self.assertEqual(len(app.exception), 0)

        next(item for item in app.radio if item.label == '資料來源').set_value('自行匯入／訓練').run(timeout=60)
        self.assertEqual(len(app.exception), 0)
        self.assertGreaterEqual(len(app.get('file_uploader')), 2)
        self.assertTrue(any(item.label == '開始三模型訓練' for item in app.button))
        self.assertTrue(all(any(item.label == label for item in app.selectbox) for label in
                            ['顯示起始週', '測試期顯示週數', '訓練歷史週數', '圖表密度']))


if __name__ == '__main__':
    unittest.main()
