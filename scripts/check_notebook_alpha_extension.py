"""Small synthetic integration check; no project training results are changed."""
import contextlib
import importlib.util
import io
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('extension', root / 'notebooks/alpha_extension.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
dates = pd.date_range('2011-01-01', periods=30, freq='7D')
src = pd.DataFrame(dict(Store=1, Dept=1, Date=dates, f=np.arange(30, dtype=float)))
x = src.loc[:25, ['f']]
y = pd.Series(np.arange(26) + 10.)
xt = src.loc[26:, ['f']]
base = dict(n_jobs=1, verbosity=-1, min_child_samples=2, num_leaves=4)
med = lgb.LGBMRegressor(**base, objective='quantile', alpha=.5, n_estimators=2).fit(x.iloc[:-5], y.iloc[:-5])
f = src.loc[26:, ['Store', 'Dept', 'Date']].copy()
f['Weekly_Sales'] = np.arange(4) + 36.
f['XYZ'] = 'X'
f['IsHoliday'] = False
for model in ['HW', 'LGBM', 'LSTM']:
    for q, offset in [(10, -2), (50, 0), (90, 2)]:
        f[f'P{q}_{model}'] = f.Weekly_Sales + offset
data = dict(features=['f'], lookback=2,
    history=np.arange(30, dtype=np.float32).reshape(1, 30, 1)/30,
    y=(np.arange(30, dtype=np.float32)+10).reshape(1, 30), scale=np.array([40], dtype=np.float32),
    indices={'train': np.array([[0, t] for t in range(1, 26)]), 'test': np.array([[0, t] for t in range(26, 30)])},
    pairs=pd.DataFrame(dict(Store=[1], Dept=[1])), dates=dates,
    labels=pd.DataFrame(dict(XYZ=['X'])), calendar=np.zeros((30, 3)),
    feature_mean=np.zeros(1), feature_std=np.ones(1), audit={})
ns = dict(final_df=f, hw_results={(1, 1): dict(dates=dates[26:], P10_HW=np.arange(4)+34., P50_HW=np.arange(4)+36., P90_HW=np.arange(4)+38.)},
    lstmq_data=data, X_train=x, y_train=y, X_test=xt, df_fe_full=src, LGBM_BASE=base,
    CONV_SETTINGS={p: dict(n_estimators=2, stopping_rounds=0, min_delta=.5) for p in ['P10', 'P50', 'P90']}, lgbm_models={'P50': med})
with tempfile.TemporaryDirectory(dir=root / '.runs') as tmp:
    with contextlib.redirect_stdout(io.StringIO()):
        paths = m.export_alpha_levels(ns, Path(tmp)/'out', alphas=(.1, .3, .4, .5))
    assert len(paths) == 5
    for a in [.1, .3, .4, .5]:
        pred = pd.read_csv(paths[str(a)])
        assert len(pred) == 4 and pred.filter(regex='^P').notna().all().all()
        assert np.allclose(pred.IntervalAlpha, a)
        assert np.allclose(pred.P50_LGBM, med.predict(xt), atol=.005)
        expected = 36 + (-2 / 1.2815515655446004) * (-__import__('scipy').stats.norm.ppf(a/2))
        assert abs(pred.iloc[0][f'P{a*50:g}_HW'] - expected) <= .005
    assert len(pd.read_csv(Path(tmp)/'out/coverage_all_alphas.csv')) == 60
print('PASS: four new alphas; real LightGBM + 20-epoch LSTM; five CSVs; 60 metric rows')
