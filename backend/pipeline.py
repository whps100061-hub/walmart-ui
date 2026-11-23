"""Execute the original Walmart notebook's model cells, with filesystem adaptation only."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SOURCE = Path(__file__).with_name('notebook_cells.json')
KEYS = ['Store', 'Dept', 'Date']
EXTERNAL = ['Temperature', 'Fuel_Price', 'MarkDown1', 'MarkDown2', 'MarkDown3',
            'MarkDown4', 'MarkDown5', 'CPI', 'Unemployment']


def records(frame):
    return json.loads(frame.to_json(orient='records', date_format='iso'))


def prepare(tables):
    buckets = {'train': [], 'stores': [], 'features': [], 'test': []}
    for item in tables:
        frame = pd.DataFrame(item['records'], columns=item['columns'])
        cols = set(frame.columns)
        role = ('train' if set(KEYS + ['Weekly_Sales', 'IsHoliday']) <= cols else
                'test' if set(KEYS + ['IsHoliday']) <= cols and 'Weekly_Sales' not in cols else
                'stores' if {'Store', 'Type', 'Size'} <= cols else
                'features' if set(['Store', 'Date'] + EXTERNAL) <= cols else None)
        if role is None:
            raise ValueError(f"無法識別 {item['name']}；支援 train、test、stores、features 原始欄位。")
        buckets[role].append(frame)
    missing = [key for key in ['train', 'stores', 'features'] if not buckets[key]]
    if missing:
        raise ValueError('缺少資料：' + ', '.join(missing))
    data = {key: pd.concat(parts, ignore_index=True) for key, parts in buckets.items() if parts}
    for key, frame in data.items():
        keys = KEYS if key in ['train', 'test'] else ['Store'] if key == 'stores' else ['Store', 'Date']
        frame.replace('', np.nan, inplace=True)
        for field in ['Store'] + (['Dept'] if key in ['train', 'test'] else []):
            frame[field] = pd.to_numeric(frame[field], errors='raise')
            if frame[field].isna().any() or (frame[field] % 1 != 0).any() or (frame[field] <= 0).any():
                raise ValueError(f'{key}: {field} 必須是正整數。')
        if 'Date' in keys:
            frame['Date'] = pd.to_datetime(frame.Date, format='%Y-%m-%d', errors='raise')
        if frame[keys].isna().any().any() or frame.duplicated(keys).any():
            raise ValueError(f'{key} 識別鍵缺失或重複；多檔資料不得有重疊列。')
    sales, stores, features = data['train'], data['stores'], data['features']
    sales = sales[KEYS + ['Weekly_Sales', 'IsHoliday']].copy()
    stores = stores[['Store', 'Type', 'Size']].copy()
    features = features[['Store', 'Date'] + EXTERNAL].copy()
    sales['Weekly_Sales'] = pd.to_numeric(sales.Weekly_Sales, errors='raise')
    if not np.isfinite(sales.Weekly_Sales).all():
        raise ValueError('原專題訓練／回測流程需要 Weekly_Sales 實績，不接受空白或無限值。')
    holiday = sales.IsHoliday.astype(str).str.lower()
    if not holiday.isin(['true', 'false', '1', '0', '1.0', '0.0']).all():
        raise ValueError('IsHoliday 必須為 true/false 或 1/0。')
    sales['IsHoliday'] = holiday.isin(['true', '1', '1.0'])
    if sales.groupby('Date').IsHoliday.nunique().gt(1).any():
        raise ValueError('同週 IsHoliday 標記不一致。')
    stores['Size'] = pd.to_numeric(stores.Size, errors='raise')
    if not np.isfinite(stores.Size).all() or (stores.Size <= 0).any() or not stores.Type.isin(['A', 'B', 'C']).all():
        raise ValueError('stores 的 Size 須為正數，Type 須為 A/B/C。')
    for col in EXTERNAL:
        features[col] = pd.to_numeric(features[col], errors='raise')
        if np.isinf(features[col]).any():
            raise ValueError(f'{col} 包含無限值。')
    if not sales.Store.isin(stores.Store).all():
        raise ValueError('stores 缺少銷售資料中的門市。')
    train = sales.merge(stores, on='Store', how='left', validate='many_to_one').merge(
        features, on=['Store', 'Date'], how='left', validate='many_to_one')
    train = train.sort_values(KEYS).reset_index(drop=True)
    boundary = pd.Timestamp('2011-11-01')
    dates = pd.date_range(train.Date.min(), train.Date.max(), freq='7D')
    if not train.Date.isin(dates).all():
        raise ValueError('日期必須落在同一個每週格點，符合原 LSTM 流程。')
    if not 26 < dates.searchsorted(boundary) < len(dates):
        raise ValueError('原專題固定 2011-11-01 切分，需切分前超過 26 週及切分後實績。')
    if not (train.groupby(['Store', 'Dept']).Weekly_Sales.mean() >= 100).any():
        raise ValueError('沒有平均銷售至少 100 的時序，原 XYZ 分群無法建立。')
    pending = data.get('test', pd.DataFrame(columns=KEYS + ['IsHoliday'])).copy()
    if not pending.empty:
        holiday = pending.IsHoliday.astype(str).str.lower()
        if not holiday.isin(['true', 'false', '1', '0', '1.0', '0.0']).all():
            raise ValueError('test 的 IsHoliday 必須為 true/false 或 1/0。')
        pending['IsHoliday'] = holiday.isin(['true', '1', '1.0'])
        if pending.groupby('Date').IsHoliday.nunique().gt(1).any():
            raise ValueError('test 同週 IsHoliday 標記不一致。')
        if not pending.merge(sales[KEYS], on=KEYS).empty:
            raise ValueError('test 與 train 的門市／部門／日期重疊。')
        pending['Date'] = pending.Date.dt.strftime('%Y-%m-%d')
    # The original notebook does not forecast Kaggle test.csv. Preserve it separately.
    train.attrs['pending_targets'] = records(pending[KEYS + ['IsHoliday']])
    return train


def run(tables, output, progress=lambda stage: None):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    progress('preprocess')
    train = prepare(tables)
    pending_targets = train.attrs.pop('pending_targets')
    np.random.seed(42)
    context = {'np': np, 'pd': pd, 'train': train, 'display': lambda *args: None,
               '__name__': '__main__'}
    cells = json.loads(SOURCE.read_text(encoding='utf-8'))
    for stage, numbers in [('features', [13, 14, 16]), ('xyz', [19]),
                           ('hw', [23]), ('lgbm', [26, 27]), ('lstm', [31, 32])]:
        progress(stage)
        for number in numbers:
            # Only redirect Colab output paths. No model parameters or data rules are replaced.
            code = cells[str(number)].replace('/content/', output.as_posix() + '/')
            exec(compile(code, f'original_notebook_cell_{number}', 'exec'), context)
    progress('assemble')
    hw = []
    for (store, dept), values in context['hw_results'].items():
        hw.append(pd.DataFrame({'Store': store, 'Dept': dept, 'Date': values['dates'],
                                **{f'P{q}_HW': values[f'P{q}_HW'] for q in [10, 50, 90]},
                                'HW_Method': values['method']}))
    base = context['df_fe_full'].loc[context['test_mask'], KEYS + ['Weekly_Sales', 'IsHoliday', 'XYZ', 'CV']].copy()
    for q in [10, 50, 90]:
        base[f'P{q}_LGBM'] = context['lgbm_preds'][f'P{q}']
    base = base.merge(pd.concat(hw, ignore_index=True), on=KEYS, validate='one_to_one')
    lstm = context['lstmq_result']['predictions']
    base = base.merge(lstm[KEYS + ['P10', 'P50', 'P90']].rename(
        columns={f'P{q}': f'P{q}_LSTM' for q in [10, 50, 90]}), on=KEYS, validate='one_to_one')
    crossings = {}
    for model in ['HW', 'LGBM', 'LSTM']:
        cols = [f'P{q}_{model}' for q in [10, 50, 90]]
        values = base[cols].to_numpy()
        if not np.isfinite(values).all():
            raise ValueError(f'{model} 產生非有限預測值。')
        crossings[model] = int(((values[:, 0] > values[:, 1]) | (values[:, 1] > values[:, 2])).sum())
        # Notebook export cell 46 sorts crossing quantiles before presentation.
        base[cols] = np.sort(values, axis=1)
    if base.empty:
        raise ValueError('三模型沒有共同可比較的預測樣本。')
    history = context['df_fe_full'][KEYS + ['Weekly_Sales', 'IsHoliday', 'XYZ', 'CV']].copy()
    for frame in [base, history]:
        frame['Date'] = frame.Date.dt.strftime('%Y-%m-%d')
    result = dict(predictions=records(base), history=records(history), pending_targets=pending_targets,
                  classification=records(context['cv_df']),
                  importance=records(context['fi_df']),
                  audit=dict(source='walmart_forecast曾暐翔用 (1).ipynb', cells=[13,14,16,19,23,26,27,31,32],
                             cutoff='2011-11-01', q40=float(context['Q_LOW']), q70=float(context['Q_HIGH']),
                             input_rows=len(train), prediction_rows=len(base),
                             missing_before=train.isna().sum().to_dict(), crossings=crossings,
                             lightgbm_features=context['FINAL_FEATURES'],
                             lstm_features=context['SELECTED_FEATURES'],
                             lstm_epochs=context['lstmq_result']['trained_epochs']))
    (output / 'result.json').write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    base.to_csv(output / 'predictions.csv', index=False)
    progress('done')
    return result


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    def report(stage):
        target = folder / 'status.json'
        temp = folder / 'status.tmp'
        temp.write_text(json.dumps({'stage': stage}), encoding='utf-8')
        temp.replace(target)
    try:
        payload = json.loads((folder / 'input.json').read_text(encoding='utf-8'))
        run(payload['tables'], folder, report)
    except Exception as error:
        (folder / 'status.json').write_text(json.dumps({'stage':'error','error':str(error)}, ensure_ascii=False), encoding='utf-8')
        raise
