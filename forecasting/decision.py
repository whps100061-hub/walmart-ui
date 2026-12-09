"""Decision summaries computed only from observed backtest rows and model outputs."""
import numpy as np
import pandas as pd

from forecasting.data_io import MODELS
from forecasting.intervals import columns, frame_alpha


GROUPS = ('整體', 'X', 'Y', 'Z')
GOALS = {
    '降低平均絕對誤差（MAE）': ('MAE', '越低越好'),
    '降低相對誤差（MAPE）': ('MAPE', '越低越好；實績為零者不納入'),
    '接近名目覆蓋率': ('覆蓋率絕對差距', '越低越接近名目水準'),
    '降低區間分數（MIS）': ('MIS', '越低越好；同一 alpha 內比較'),
}


def performance_table(frame):
    """Score three models on identical finite rows, at the observation level.

    MAPE has an additional nonzero-actual denominator and reports that count.
    Crossed interval endpoints remain as published and are counted explicitly.
    """
    if frame.empty:
        return pd.DataFrame()
    alpha = frame_alpha(frame)
    required = ['Weekly_Sales', 'XYZ']
    for model in MODELS:
        required.extend(columns(model, alpha))
    if not set(required) <= set(frame):
        return pd.DataFrame()
    numbers = [name for name in required if name != 'XYZ']
    finite = np.isfinite(frame[numbers].to_numpy(dtype=float)).all(axis=1)
    shared = frame.loc[finite]
    rows = []
    for group in GROUPS:
        sample = shared if group == '整體' else shared[shared.XYZ.eq(group)]
        if sample.empty:
            continue
        actual = sample.Weekly_Sales.to_numpy(dtype=float)
        nonzero = actual != 0
        for model, label in MODELS.items():
            low_name, mid_name, high_name = columns(model, alpha)
            low = sample[low_name].to_numpy(dtype=float)
            mid = sample[mid_name].to_numpy(dtype=float)
            high = sample[high_name].to_numpy(dtype=float)
            absolute_error = np.abs(actual - mid)
            coverage = np.mean((actual >= low) & (actual <= high))
            mis = np.mean(high - low + (2 / alpha) *
                          (np.maximum(low - actual, 0) + np.maximum(actual - high, 0)))
            rows.append({
                '分群': group, '模型': model, '模型名稱': label,
                '門市篩選': int(sample.Store.iloc[0]) if 'Store' in sample and sample.Store.nunique() == 1 else '全部',
                '部門篩選': int(sample.Dept.iloc[0]) if 'Dept' in sample and sample.Dept.nunique() == 1 else '全部',
                '回測起始週': str(sample.Date.min()) if 'Date' in sample else '',
                '回測終止週': str(sample.Date.max()) if 'Date' in sample else '',
                'MAE': float(np.mean(absolute_error)),
                'MAPE': float(np.mean(absolute_error[nonzero] / np.abs(actual[nonzero])))
                        if nonzero.any() else float('nan'),
                'MAPE樣本數': int(nonzero.sum()),
                '實際覆蓋率': float(coverage), '名目覆蓋率': 1 - alpha,
                '覆蓋率絕對差距': float(abs(coverage - (1 - alpha))),
                'MIS': float(mis), '平均區間寬度': float(np.mean(high - low)),
                '共同樣本數': len(sample), '交叉區間筆數': int(np.sum(low > high)),
                'alpha': alpha,
            })
    return pd.DataFrame(rows)


def xyz_catalog(predictions, history=None):
    """Count Store/Dept series, not forecast rows; preserve published XYZ/CV."""
    if predictions.empty or not {'Store', 'Dept', 'XYZ'} <= set(predictions):
        return pd.DataFrame()
    result = predictions[['Store', 'Dept', 'XYZ']].drop_duplicates(['Store', 'Dept']).copy()
    source = predictions if 'CV' in predictions else history
    if source is not None and not source.empty and {'Store', 'Dept', 'CV'} <= set(source):
        cv = source[['Store', 'Dept', 'CV']].drop_duplicates(['Store', 'Dept'])
        result = result.merge(cv, on=['Store', 'Dept'], how='left')
    return result.sort_values(['Store', 'Dept']).reset_index(drop=True)


def model_choice(scores, group, goal):
    """Return an auditable ranking for one management objective and scope."""
    if goal not in GOALS:
        raise ValueError('未知的管理目標。')
    if scores.empty:
        return pd.DataFrame()
    metric, _ = GOALS[goal]
    rows = scores[scores['分群'].eq(group)].dropna(subset=[metric]).copy()
    if rows.empty:
        return rows
    rows = rows.sort_values([metric, '模型'], kind='stable').reset_index(drop=True)
    rows.insert(0, '順位', np.arange(1, len(rows) + 1))
    return rows
