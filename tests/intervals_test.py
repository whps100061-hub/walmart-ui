import contextlib
import copy
from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from pipeline_test import fixture
from forecasting.config import TrainingConfig,LGBMConfig,LSTMConfig
from forecasting.service import run
from forecasting.intervals import columns,coverage_table,compare_runs,scope_catalog
from forecasting.data_io import load_result,validate_predictions
from forecasting.charts import matrix


class IntervalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundles=[]
        cls.config=TrainingConfig(lgbm=LGBMConfig(n_estimators=10,min_child_samples=5),
                                  lstm=LSTMConfig(hidden_size=8,epochs=1,batch_size=32))
        for alpha in [.1,.3]:
            folder=Path(f'.runs/interval-test/{alpha}');folder.mkdir(parents=True,exist_ok=True)
            with (folder/'run.log').open('w',encoding='utf8') as out,contextlib.redirect_stdout(out):
                cls.bundles.append(run(fixture(),replace(cls.config,alpha=alpha),folder))

    def test_models_and_roundtrip(self):
        for alpha,bundle in zip([.1,.3],self.bundles):
            frame=pd.DataFrame(bundle['predictions'])
            for model in ['HW','LGBM','LSTM']:
                self.assertTrue(set(columns(model,alpha))<=set(frame))
            self.assertAlmostEqual(bundle['audit']['lightgbm_effective'][f'P{alpha*50:g}']['parameters']['alpha'],alpha/2)
            cfg=json.loads(Path(f'.runs/interval-test/{alpha}/lstm/config.json').read_text())
            self.assertEqual(cfg['quantiles'],[alpha/2,.5,1-alpha/2])
            restored=load_result(frame.to_csv(index=False).encode(),'result.csv')
            self.assertAlmostEqual(restored['predictions'][0]['IntervalAlpha'],alpha)
            self.assertEqual(sum(t.fill=='tonexty' for t in matrix(frame).data),12)
            self.assertTrue(any(f'P{alpha*50:g}' in (t.name or '') for t in matrix(frame).data))
        bad=pd.DataFrame(self.bundles[0]['predictions']).drop(columns='IntervalAlpha')
        with self.assertRaises(ValueError):validate_predictions(bad)

    def test_coverage_and_common_samples(self):
        frame=pd.DataFrame({'Store':[1]*3,'Dept':[1]*3,'Date':['a','b','c'],'XYZ':['X']*3,
            'Weekly_Sales':[0.,2.,None],'P5_HW':[0.,0.,0.],'P50_HW':[.5]*3,'P95_HW':[1.]*3,'IntervalAlpha':[.1]*3})
        metrics=coverage_table(frame)
        self.assertEqual(metrics.iloc[0]['實際覆蓋率'],.5)
        self.assertEqual(metrics.iloc[0]['樣本數'],2)
        shortened=copy.deepcopy(self.bundles[1]);shortened['predictions']=shortened['predictions'][1:]
        compared=compare_runs([self.bundles[0],shortened],store=1,dept=1)
        self.assertEqual(compared.alpha.nunique(),2)
        self.assertEqual(compared[compared['分群']=='整體']['樣本數'].nunique(),1)
        other=copy.deepcopy(shortened);other['audit']['data_sha256']='different'
        self.assertEqual(compare_runs([self.bundles[0],other]).alpha.nunique(),1)
        self.assertEqual(len(scope_catalog(pd.DataFrame(),pd.DataFrame(),fixture())),3)
        with self.assertRaises(ValueError):replace(self.config,alpha=0).validate()

    def test_ui_raw_scope_and_alpha(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'streamlit_app.py')).run(timeout=30)
        app.session_state['tables']=fixture()
        app.run(timeout=30)
        next(x for x in app.selectbox if x.label=='門市').select(2).run(timeout=30)
        next(x for x in app.selectbox if x.label=='部門').select(1).run(timeout=30)
        self.assertEqual(app.session_state['scope_store'],2)
        self.assertEqual(app.session_state['scope_dept'],1)
        next(x for x in app.select_slider if x.label=='alpha').set_value(.1).run(timeout=30)
        self.assertEqual(app.session_state['training_config'].alpha,.1)
        for bundle in self.bundles:
            app.session_state['bundle']=bundle;app.run(timeout=30)
        self.assertEqual(len(app.exception),0)
        self.assertGreaterEqual(len(app.get('plotly_chart')),2)
        self.assertTrue(any('LightGBM 決策主頁' in item.value for item in app.subheader))
        app.session_state['tables']=[]
        narrow=copy.deepcopy(self.bundles[-1]);narrow['predictions']=[r for r in narrow['predictions'] if r['Store']==3]
        narrow['history']=[]
        app.session_state['bundle']=narrow;app.run(timeout=30)
        self.assertEqual(app.session_state['scope_store'],'全部')
        self.assertEqual(len(app.exception),0)


if __name__=='__main__':unittest.main()
