"""Regression against the final notebook's fitted-model specification."""
import contextlib
from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.stats import norm
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from pipeline_test import fixture
from forecasting.config import TrainingConfig,HWConfig
from forecasting.models.hw import fit_series
from forecasting.service import run


class FinalParametersTests(unittest.TestCase):
    def test_hw_reference_and_interval(self):
        values=1000+np.arange(90)*3+100*np.sin(np.arange(90)*2*np.pi/52)
        decomposition=STL(values,period=52,trend=79,robust=True).fit()
        fit=ExponentialSmoothing(values-decomposition.seasonal,trend=None,seasonal=None,
                                 initialization_method='estimated').fit(optimized=True)
        median=np.asarray(fit.forecast(6))+decomposition.seasonal[-52:][:6]
        std=max(float(np.std(decomposition.resid)),float(np.abs(values).mean())*.05,1.)
        actual,method=fit_series(values,6,HWConfig())
        self.assertEqual(method,'STL_HW')
        for q in [10,50,90]:np.testing.assert_allclose(actual[f'P{q}_HW'],median+norm.ppf(q/100)*std*2)
        for length,expected in [(30,'HW_trend_only'),(12,'moving_avg')]:
            self.assertEqual(fit_series(values[:length],6,HWConfig())[1],expected)
        with self.assertRaises(ValueError):
            replace(TrainingConfig(),hw=HWConfig(stl_trend=52)).validate()

    def test_full_default_training(self):
        config=TrainingConfig();config.validate()
        self.assertEqual((config.lstm.hidden_size,config.lstm.num_layers,config.lstm.head_size,
                          config.lstm.lookback,config.lstm.epochs,config.lstm.batch_size,config.lstm.learning_rate),
                         (512,2,32,26,20,1024,.003))
        folder=Path('.runs/final-parameters-test');folder.mkdir(parents=True,exist_ok=True)
        with (folder/'run.log').open('w',encoding='utf8') as log,contextlib.redirect_stdout(log):
            bundle=run(fixture(),config,folder)
        for q,n in [('P10',261),('P50',617),('P90',103)]:
            audit=bundle['audit']['lightgbm_effective'][q]
            self.assertEqual(audit['parameters']['n_estimators'],n)
            self.assertEqual(audit['parameters']['num_leaves'],127)
            self.assertEqual(audit['parameters']['min_child_samples'],127)
            self.assertFalse(audit['early_stopping_enabled'])
            # Tiny fixtures may exhaust all legal splits with min_child_samples=127.
            self.assertGreaterEqual(audit['trained_iterations'],1)
            self.assertLessEqual(audit['trained_iterations'],n)
        import torch
        checkpoint=torch.load(folder/'lstm/lstmq_weights.pt',weights_only=True)
        self.assertEqual(checkpoint['trained_epochs'],20)
        self.assertEqual(tuple(checkpoint['state_dict']['lstm.weight_hh_l1'].shape),(2048,512))
        self.assertEqual(tuple(checkpoint['state_dict']['head.0.weight'].shape),(32,512))
        self.assertTrue(bundle['predictions'])
        saved=json.loads((folder/'lstm/config.json').read_text())
        self.assertEqual((saved['num_layers'],saved['learning_rate']),(2,.003))


if __name__=='__main__':unittest.main()
