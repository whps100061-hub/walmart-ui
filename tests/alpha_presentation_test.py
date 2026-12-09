from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from forecasting.presentation import remember,available_results,select_result


def result(alpha,source='same'):
    # UI-only fixture with distinct interval widths; never loaded by production.
    row={'Store':1,'Dept':1,'Date':'2012-01-06','XYZ':'X','Weekly_Sales':150.,'IsHoliday':False,'IntervalAlpha':alpha}
    for model in ['HW','LGBM','LSTM']:
        row.update({f'P{alpha*50:g}_{model}':50 if alpha==.1 else 90,
                    f'P50_{model}':100,f'P{100-alpha*50:g}_{model}':160 if alpha==.1 else 110})
    return {'predictions':[row],'audit':{'data_sha256':source,'config':{'alpha':alpha,'cutoff':'2011-11-01'}}}


class PresentationTests(unittest.TestCase):
    def test_preparation_button_stores_each_level(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'streamlit_app.py'))
        app.session_state['tables']=[{'name':'train.csv','columns':['Store','Dept','Weekly_Sales'],'records':[[1,1,100]]}]
        with patch('forecasting.service.run',side_effect=lambda tables,config,folder,progress:result(config.alpha)) as train:
            app.run(timeout=30)
            self.assertEqual(train.call_count,0)
            next(x for x in app.button if x.label=='預先訓練所選水準').click().run(timeout=30)
            self.assertEqual(len(app.exception),0)
            self.assertEqual([call.args[1].alpha for call in train.call_args_list],[.1,.2,.3,.4])
            self.assertEqual(len(app.session_state['interval_runs']),4)
            next(x for x in app.select_slider if x.label=='alpha（雙尾總機率）').set_value(.4).run(timeout=30)
            self.assertEqual(train.call_count,4)

    def test_exact_selection_and_source_isolation(self):
        runs={};a=result(.1);b=result(.2);other=result(.05,'other')
        for bundle in [a,b,other]:remember(runs,bundle)
        options=available_results(runs,b)
        self.assertEqual(set(options),{.1,.2})
        self.assertIs(select_result(options,.1),a)
        self.assertEqual(select_result(options,.15),{})

    def test_main_slider_updates_graph_and_coverage_without_training(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'streamlit_app.py'))
        a=result(.1);b=result(.2);runs={}
        remember(runs,a);remember(runs,b)
        app.session_state['bundle']=b;app.session_state['interval_runs']=runs
        with patch('forecasting.service.run',side_effect=AssertionError('Slider must never train')):
            app.run(timeout=30)
            slider=next(x for x in app.select_slider if x.label=='alpha（雙尾總機率）')
            slider.set_value(.1).run(timeout=30)
            self.assertEqual(len(app.exception),0)
            score_line=' '.join(x.value for x in app.markdown)
            self.assertIn('P5–P95',score_line)
            self.assertIn('100.0%',score_line)
            self.assertTrue(any('P95_HW' in table.value.columns for table in app.dataframe))
            next(x for x in app.select_slider if x.label=='alpha（雙尾總機率）').set_value(.2).run(timeout=30)
            self.assertIn('0.0%', ' '.join(x.value for x in app.markdown))
            self.assertTrue(any('P90_HW' in table.value.columns for table in app.dataframe))
            next(x for x in app.select_slider if x.label=='alpha（雙尾總機率）').set_value(.3).run(timeout=30)
            self.assertTrue(any('尚未備妥' in x.value for x in app.info))
            self.assertEqual(len(app.exception),0)


if __name__=='__main__':unittest.main()
