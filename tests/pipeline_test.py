"""Synthetic data is isolated to tests; never bundled in dist."""
import contextlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from pipeline import prepare, run
import numpy as np
import pandas as pd


def fixture():
    dates = pd.date_range('2010-02-05', periods=100, freq='7D')
    sales, features = [], []
    for store in [1, 2, 3]:
        for i, date in enumerate(dates):
            sales.append([store, 1, str(date.date()), 1000 + store * 100 + np.sin(i/4)*store*80 + i*2, i % 20 == 0])
            features.append([store, str(date.date()), 20+np.sin(i/8)*8, 3+i/100, None, 0, 0, 0, 0, 200, 7])
    return [dict(name='train.csv',columns=['Store','Dept','Date','Weekly_Sales','IsHoliday'],records=sales),
            dict(name='stores.csv',columns=['Store','Type','Size'],records=[[s,'A',10000*s] for s in [1,2,3]]),
            dict(name='features.csv',columns=['Store','Date','Temperature','Fuel_Price','MarkDown1','MarkDown2','MarkDown3','MarkDown4','MarkDown5','CPI','Unemployment'],records=features)]


class PipelineTests(unittest.TestCase):
    def test_optional_unlabelled_test_file(self):
        tables=fixture()
        target=dict(name='test.csv',columns=['Store','Dept','Date','IsHoliday'],
                    records=[[1,1,'2012-01-06',False],[1,2,'2012-01-06',False]])
        baseline=prepare(tables)
        result=prepare(tables+[target])
        self.assertTrue(result.equals(baseline))
        self.assertEqual(len(result.attrs['pending_targets']),2)
        self.assertNotIn('Weekly_Sales',result.attrs['pending_targets'][0])
        with self.assertRaisesRegex(ValueError,'重複'):
            prepare(tables+[target,target])
        with self.assertRaisesRegex(ValueError,'缺少資料'):
            prepare([target])
        target['records']=[[1,1,'2010-02-05',False]]
        with self.assertRaisesRegex(ValueError,'重疊'):
            prepare(tables+[target])

    def test_preprocess(self):
        tables=fixture()
        result=prepare(tables)
        self.assertEqual(len(result),300)
        self.assertEqual(result.MarkDown1.isna().sum(),300)
        split={**tables[0], 'records':tables[0]['records'][150:]}
        tables[0]['records']=tables[0]['records'][:150]
        self.assertEqual(len(prepare(tables+[split])),300)
        with self.assertRaisesRegex(ValueError,'重複'):
            prepare(tables+[tables[0]])
        with self.assertRaisesRegex(ValueError,'缺少'):
            prepare(tables[:2])

    def test_original_models_end_to_end(self):
        folder=Path(__file__).resolve().parents[1]/'.runs'/'integration-test'
        folder.mkdir(parents=True,exist_ok=True)
        stages=[]
        with (folder/'test.log').open('w',encoding='utf-8') as log,contextlib.redirect_stdout(log):
            target=dict(name='test.csv',columns=['Store','Dept','Date','IsHoliday'],
                        records=[[1,1,'2012-01-06',False]])
            result=run(fixture()+[target],folder,stages.append)
        self.assertEqual(result['pending_targets'][0]['Date'],'2012-01-06')
        self.assertNotIn('Weekly_Sales',result['pending_targets'][0])
        self.assertEqual(stages,['preprocess','features','xyz','hw','lgbm','lstm','assemble','done'])
        self.assertEqual(result['audit']['lstm_epochs'],20)
        self.assertEqual(len(result['audit']['lightgbm_features']),19)
        self.assertEqual({r['XYZ'] for r in result['classification']},{'X','Y','Z'})
        self.assertEqual(len(result['predictions']),27)
        for row in result['predictions']:
            for model in ['HW','LGBM','LSTM']:
                values=[row[f'P{q}_{model}'] for q in [10,50,90]]
                self.assertTrue(np.isfinite(values).all())
                self.assertEqual(values,sorted(values))
        print('PASS: original cells, all three real models, 20 LSTM epochs, XYZ and common-key outputs')


if __name__=='__main__':
    unittest.main()
