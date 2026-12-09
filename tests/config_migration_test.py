from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from forecasting.config import TrainingConfig,normalize_config


@dataclass
class HWConfig:
    period:int=52
    seasonal:int=9
    damped:bool=True
    moving_window:int=8


def legacy():
    return SimpleNamespace(cutoff='2011-10-01',hw=HWConfig(),
        lgbm=SimpleNamespace(n_estimators=20,num_leaves=15),
        lstm=SimpleNamespace(hidden_size=16,epochs=2,learning_rate=.002))


class MigrationTests(unittest.TestCase):
    def test_old_objects_preserve_values_fill_missing_fields(self):
        original=legacy();config=normalize_config(original);config.validate()
        self.assertEqual((config.hw.stl_trend,config.hw.trend,config.hw.interval_scale),(79,None,2.))
        self.assertEqual((config.hw.seasonal,config.hw.damped,config.hw.moving_window),(9,True,8))
        self.assertEqual(config.lgbm.n_estimators,20)
        self.assertEqual((config.lstm.hidden_size,config.lstm.num_layers,config.lstm.head_size),(16,2,32))
        self.assertEqual(config.alpha,.2)
        self.assertFalse(hasattr(original.hw,'stl_trend'))
        self.assertEqual(normalize_config(config).to_dict(),config.to_dict())

    def test_mapping_and_validation(self):
        self.assertEqual(normalize_config().to_dict(),TrainingConfig().to_dict())
        config=normalize_config({'alpha':.05,'hw':{'period':104}})
        config.validate();self.assertEqual(config.hw.stl_trend,105)
        with self.assertRaises(ValueError):normalize_config({'alpha':0}).validate()
        with self.assertRaises(ValueError):normalize_config({'hw':{'stl_trend':52}}).validate()

    def test_service_normalizes_before_preprocessing(self):
        from forecasting.service import run
        # Reaching preprocessing proves schema validation succeeded at the training boundary.
        with patch('forecasting.service.prepare',side_effect=RuntimeError('preprocessing reached')) as prepare:
            with self.assertRaisesRegex(RuntimeError,'preprocessing reached'):
                run([],legacy(),Path('.runs/config-migration-test'))
            self.assertEqual(prepare.call_args.args[1: ],('2011-10-01',26))

    def test_streamlit_stale_session(self):
        from streamlit.testing.v1 import AppTest
        app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'streamlit_app.py'))
        app.session_state['training_config']=legacy()
        app.run(timeout=30)
        self.assertEqual(len(app.exception),0)
        self.assertEqual(app.session_state['training_config'].hw.stl_trend,79)
        next(x for x in app.radio if x.label=='資料來源').set_value('自行匯入／訓練').run(timeout=30)
        self.assertEqual(len(app.exception),0)
        self.assertEqual(next(x for x in app.number_input if x.label=='隱藏單元數').value,16)
        next(x for x in app.button if x.label=='套用參數').click().run(timeout=30)
        self.assertEqual(len(app.exception),0)
        self.assertEqual(app.session_state['training_config'].hw.seasonal,9)


if __name__=='__main__':unittest.main()
