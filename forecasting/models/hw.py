"""Final notebook cell 22: STL + level model, trend-only, then moving-average fallback."""
import numpy as np
import pandas as pd
from scipy.stats import norm
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.seasonal import STL
from forecasting.intervals import quantiles,label


def fit_series(values, horizon, config, alpha=.2):
    forecast, residual, method = None, None, None
    if len(values) >= config.period + 2:
        try:
            decomposition = STL(values, period=config.period, seasonal=config.seasonal, trend=config.stl_trend, robust=True).fit()
            fit = ExponentialSmoothing(values-decomposition.seasonal, trend=config.trend,
                damped_trend=config.damped if config.trend else False, seasonal=None, initialization_method='estimated').fit(optimized=True)
            forecast = np.asarray(fit.forecast(horizon)) + np.resize(decomposition.seasonal[-config.period:], horizon)
            residual, method = float(np.std(decomposition.resid)), 'STL_HW'
        except (ValueError, RuntimeError, FloatingPointError):
            forecast = None
    if forecast is None and len(values) >= 26:
        try:
            fit = ExponentialSmoothing(values, trend='add', damped_trend=config.damped,
                seasonal=None, initialization_method='estimated').fit(optimized=True)
            forecast, residual, method = np.asarray(fit.forecast(horizon)), float(np.std(fit.resid)), 'HW_trend_only'
        except (ValueError, RuntimeError, FloatingPointError):
            forecast = None
    if forecast is None:
        recent = values[-min(config.moving_window, len(values)):]
        mean = float(np.mean(recent))
        forecast, residual, method = np.full(horizon, mean), float(np.std(recent)) or mean*.2, 'moving_avg'
    residual = max(residual or 0, float(np.mean(np.abs(values)))*.05, 1.)
    return {f'{label(q)}_HW': forecast+norm.ppf(q)*residual*config.interval_scale for q in quantiles(alpha)}, method


def train(frame, cutoff, config, alpha=.2, progress=lambda message:None):
    frames=[]
    groups=frame.groupby(['Store','Dept'])
    for index,((store, dept), group) in enumerate(groups,1):
        group=group.sort_values('Date')
        history=group.loc[group.Date < cutoff, 'Weekly_Sales'].to_numpy()
        target=group.loc[group.Date >= cutoff, ['Date']].copy()
        if not len(history) or target.empty:
            continue
        predictions, method=fit_series(history, len(target), config, alpha)
        frames.append(target.assign(Store=store, Dept=dept, HW_Method=method, **predictions))
        if index==1 or index%25==0 or index==len(groups):progress(f'STL + HW 時序 {index:,}/{len(groups):,}')
    if not frames:
        raise ValueError('HW 沒有可訓練與回測的共同時序。')
    return pd.concat(frames, ignore_index=True)
