"""Validated raw-data joins and optional test targets, shared by both application versions."""
import json
import numpy as np
import pandas as pd

KEYS = ['Store', 'Dept', 'Date']
EXTERNAL = ['Temperature','Fuel_Price','MarkDown1','MarkDown2','MarkDown3','MarkDown4','MarkDown5','CPI','Unemployment']

def records(frame):
    return json.loads(frame.to_json(orient='records', date_format='iso'))

def prepare(tables, cutoff='2011-11-01', lookback=26):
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
    boundary = pd.Timestamp(cutoff)
    dates = pd.date_range(train.Date.min(), train.Date.max(), freq='7D')
    if not train.Date.isin(dates).all():
        raise ValueError('日期必須落在同一個每週格點，符合原 LSTM 流程。')
    if not lookback < dates.searchsorted(boundary) < len(dates):
        raise ValueError(f'切分日期 {cutoff} 前需超過 {lookback} 週，且切分後需有回測實績。')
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
