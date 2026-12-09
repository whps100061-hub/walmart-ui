from pathlib import Path
import sys
import unittest


class PublicAppTests(unittest.TestCase):
    def test_real_results_read_only_and_alpha_switch(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'public_app/streamlit_app.py')).run(timeout=60)
        self.assertEqual(len(app.exception),0)
        self.assertEqual(len(app.get('file_uploader')),0)
        self.assertFalse(any('訓練' in item.label for item in app.button))
        self.assertNotIn('torch',sys.modules)
        self.assertNotIn('lightgbm',sys.modules)
        self.assertGreaterEqual(len(app.get('plotly_chart')),4)
        next(x for x in app.selectbox if x.label=='門市').select(1).run(timeout=60)
        next(x for x in app.selectbox if x.label=='部門').select(1).run(timeout=60)
        alpha=next(x for x in app.select_slider if x.label=='alpha（雙尾總機率）')
        self.assertEqual(list(alpha.options),['0.1','0.2','0.3','0.4'])
        alpha.set_value(.3).run(timeout=60)
        self.assertEqual(len(app.exception),0)
        if any('尚未發布' in x.value for x in app.info):
            self.assertEqual(len(app.get('plotly_chart')),0)
        else:
            alpha_tables=[item.value for item in app.dataframe if 'alpha' in item.value]
            self.assertTrue(alpha_tables)
            self.assertTrue(alpha_tables[0]['alpha'].eq(.3).all())


if __name__=='__main__':unittest.main()
