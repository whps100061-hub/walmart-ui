import contextlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from pipeline_test import fixture
from forecasting.config import TrainingConfig,LGBMConfig,LSTMConfig
from forecasting.runtime import select_device
from forecasting.service import run


class GPUTests(unittest.TestCase):
    def test_explicit_device_and_cpu_fallback(self):
        with patch('torch.cuda.is_available',return_value=False):
            self.assertEqual(str(select_device('auto')),'cpu')
            self.assertEqual(str(select_device('cpu')),'cpu')
            with self.assertRaisesRegex(ValueError,'CUDA'):select_device('cuda')

    @unittest.skipUnless(torch.cuda.is_available(),'Requires a real CUDA GPU')
    def test_actual_final_architecture_on_gpu(self):
        folder=Path('.runs/gpu-smoke');folder.mkdir(parents=True,exist_ok=True)
        config=TrainingConfig(lgbm=LGBMConfig(n_estimators=10,min_child_samples=5),
                              lstm=LSTMConfig(device='cuda',epochs=1,gpu_microbatch=32))
        torch.cuda.reset_peak_memory_stats()
        with (folder/'run.log').open('w',encoding='utf8') as out,contextlib.redirect_stdout(out):
            bundle=run(fixture(),config,folder)
        saved=json.loads((folder/'lstm/config.json').read_text())
        self.assertEqual(saved['device'],'cuda')
        self.assertEqual(saved['gpu_microbatch'],32)
        self.assertEqual(saved['hidden_size'],512)
        self.assertEqual(saved['num_layers'],2)
        self.assertTrue(bundle['predictions'])
        self.assertGreater(torch.cuda.max_memory_allocated(),0)
        print(f'GPU smoke peak allocation: {torch.cuda.max_memory_allocated()/1024**2:.1f} MiB')


if __name__=='__main__':unittest.main()
