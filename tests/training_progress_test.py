import contextlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pipeline_test import fixture
from forecasting.config import TrainingConfig,LGBMConfig,LSTMConfig
from forecasting.service import run
from forecasting.data_io import load_result


class ProgressTests(unittest.TestCase):
    def test_live_progress_and_partial_result_on_failure(self):
        config=TrainingConfig(lgbm=LGBMConfig(n_estimators=10,min_child_samples=5),
                              lstm=LSTMConfig(hidden_size=8,epochs=1,batch_size=32))
        folder=Path('.runs/progress-test');folder.mkdir(parents=True,exist_ok=True)
        messages=[]
        with (folder/'run.log').open('w',encoding='utf8') as out,contextlib.redirect_stdout(out):
            result=run(fixture(),config,folder,messages.append)
        self.assertTrue(any('LSTM 訓練 1/1' in m for m in messages))
        self.assertTrue(any('test 集推論' in m for m in messages))
        self.assertTrue(any('LightGBM P10 迭代' in m for m in messages))
        self.assertEqual(json.loads((folder/'progress.json').read_text(encoding='utf8'))['message'],'完成')
        self.assertTrue((folder/'lstm/training_history.csv').exists())
        with patch('forecasting.service.lstm.lstmq_fit',side_effect=RuntimeError('test interruption')):
            with self.assertRaisesRegex(RuntimeError,'test interruption'):
                run(fixture(),config,folder/'failed')
        partial=load_result((folder/'failed/partial_predictions.csv').read_bytes(),'partial.csv')
        self.assertIn('P50_HW',partial['predictions'][0])
        self.assertIn('P50_LGBM',partial['predictions'][0])
        self.assertNotIn('P50_LSTM',partial['predictions'][0])
        self.assertIn('P50_LSTM',result['predictions'][0])

    def test_quick_profile_is_explicit_and_restorable(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'streamlit_app.py')).run(timeout=30)
        next(x for x in app.radio if x.label=='資料來源').set_value('自行匯入／訓練').run(timeout=30)
        next(x for x in app.button if x.label=='套用快速試跑參數').click().run(timeout=30)
        self.assertEqual(app.session_state['training_config'].lstm.hidden_size,32)
        self.assertEqual(next(x for x in app.number_input if x.label=='訓練 epochs').value,3)
        next(x for x in app.button if x.label=='恢復最終模型參數').click().run(timeout=30)
        self.assertEqual(app.session_state['training_config'].lstm.hidden_size,512)
        self.assertEqual(next(x for x in app.number_input if x.label=='訓練 epochs').value,20)
        self.assertEqual(len(app.exception),0)


if __name__=='__main__':unittest.main()
