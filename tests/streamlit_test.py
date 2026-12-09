"""No fixtures are loaded by the production app. Tests cover real parameter plumbing."""
import contextlib
from dataclasses import replace
import io
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pipeline_test import fixture
import pandas as pd
from forecasting.config import TrainingConfig,HWConfig,LGBMConfig,LSTMConfig
from forecasting.data_io import read_table,load_result
from forecasting.charts import matrix,filter_scope
from forecasting.models.hw import fit_series
from forecasting.service import run


class StreamlitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config=TrainingConfig('2011-10-01',HWConfig(26,9,True,8),
            LGBMConfig(False,20,.1,15,3,5,5,0),LSTMConfig(8,16,2,32,.002))
        folder=Path('.runs/streamlit-test');folder.mkdir(parents=True,exist_ok=True)
        with (folder/'run.log').open('w',encoding='utf8') as output,contextlib.redirect_stdout(output):
            cls.bundle=run(fixture(),cls.config,folder)

    def test_parameter_training(self):
        audit=self.bundle['audit']
        self.assertEqual(audit['config'],self.config.to_dict())
        self.assertEqual(audit['lstm_epochs'],2)
        for q in ['P10','P50','P90']:
            params=audit['lightgbm_effective'][q]['parameters']
            self.assertEqual((params['num_leaves'],params['max_depth'],params['n_estimators']),(15,3,20))
        import torch
        weights=torch.load('.runs/streamlit-test/lstm/lstmq_weights.pt',weights_only=False)
        self.assertEqual(weights['lookback'],8)
        self.assertEqual(weights['state_dict']['lstm.weight_hh_l0'].shape[1],16)
        self.assertTrue(all(r['Date']>='2011-10-01' for r in self.bundle['predictions']))

    def test_matrix_and_scope(self):
        p=pd.DataFrame(self.bundle['predictions']);h=pd.DataFrame(self.bundle['history'])
        fig=matrix(p,h,weeks=8)
        self.assertEqual(len([k for k in fig.layout if k.startswith('xaxis')]),12)
        self.assertEqual(sum(trace.fill=='tonexty' for trace in fig.data),12)
        scoped=filter_scope(p,2,1)
        self.assertTrue(scoped.Store.eq(2).all() and scoped.Dept.eq(1).all())
        scoped_fig=matrix(scoped,filter_scope(h,2,1))
        self.assertEqual(sum(trace.fill=='tonexty' for trace in scoped_fig.data),6)
        empty=matrix(pd.DataFrame())
        self.assertEqual(len(empty.data),12)
        self.assertTrue(all(list(trace.y)==[None] for trace in empty.data))
        self.assertEqual(sum(a.text=='等待資料' for a in empty.layout.annotations),12)

    def test_import_and_validation(self):
        loaded=load_result(json.dumps(self.bundle).encode(),'result.json')
        self.assertEqual(len(loaded['predictions']),len(self.bundle['predictions']))
        frame=read_table(b'Store,Dept,Date,IsHoliday\n1,2,2012-01-06,False\n','test.csv')
        self.assertNotIn('Weekly_Sales',frame)
        bad=replace(self.config,hw=HWConfig(seasonal=8))
        with self.assertRaises(ValueError):bad.validate()

    def test_streamlit(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'streamlit_app.py')).run(timeout=30)
        self.assertEqual(len(app.exception),0)
        self.assertEqual(next(item for item in app.radio if item.label=='資料來源').value,'專題已訓練結果')
        next(item for item in app.radio if item.label=='資料來源').set_value('自行匯入／訓練').run(timeout=30)
        app.session_state['bundle']=self.bundle
        app.run(timeout=30)
        self.assertEqual(len(app.exception),0)
        store=next(item for item in app.selectbox if item.label=='門市')
        store.select(2).run(timeout=30)
        next(item for item in app.selectbox if item.label=='部門').select(1).run(timeout=30)
        self.assertEqual(len(app.exception),0)
        self.assertGreaterEqual(len(app.get('plotly_chart')),1)
        next(item for item in app.number_input if item.label=='訓練 epochs').set_value(3)
        next(item for item in app.button if item.label=='套用參數').click().run(timeout=30)
        self.assertEqual(app.session_state['training_config'].lstm.epochs,3)
        self.assertEqual(app.session_state['bundle']['audit']['lstm_epochs'],2)


if __name__=='__main__':unittest.main()
