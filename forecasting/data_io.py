"""File parsing and result contracts. Never deserializes pickle/model code from uploads."""
import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
from forecasting.intervals import columns as interval_columns,frame_alpha

KEYS=['Store','Dept','Date']
MODELS={'HW':'STL + HW','LGBM':'LightGBM','LSTM':'LSTM'}


def read_table(content,name,sheet=0,encoding='utf-8-sig'):
    suffix=Path(name).suffix.lower()
    if suffix in ['.xlsx','.xls']:
        frame=pd.read_excel(io.BytesIO(content),sheet_name=sheet)
    elif suffix=='.json':
        value=json.loads(content.decode(encoding))
        if not isinstance(value,list):raise ValueError('表格 JSON 必須為物件陣列。結果套件請使用結果匯入欄位。')
        frame=pd.DataFrame(value)
    elif suffix in ['.csv','.tsv']:
        frame=pd.read_csv(io.BytesIO(content),encoding=encoding,sep='\t' if suffix=='.tsv' else None,engine='python')
    else:raise ValueError('支援 CSV、TSV、JSON、XLSX、XLS。')
    frame.columns=frame.columns.astype(str).str.strip()
    if frame.empty or frame.columns.duplicated().any():raise ValueError('資料空白或欄名重複。')
    if 'Date' in frame:frame['Date']=pd.to_datetime(frame.Date,errors='raise').dt.strftime('%Y-%m-%d')
    return frame


def to_table(frame,name):
    return {'name':name,'columns':frame.columns.tolist(),
            'records':json.loads(frame.to_json(orient='values'))}


def role(frame):
    cols=set(frame)
    if set(KEYS+['Weekly_Sales','IsHoliday'])<=cols:return 'train'
    if set(KEYS+['IsHoliday'])<=cols:return 'test'
    if {'Store','Type','Size'}<=cols:return 'stores'
    if {'Store','Date','Temperature','Fuel_Price'}<=cols:return 'features'
    return 'unknown'


def validate_predictions(frame):
    frame=frame.copy()
    needed=KEYS+['XYZ']
    if set(needed)-set(frame):raise ValueError('預測缺少欄位：'+', '.join(sorted(set(needed)-set(frame))))
    frame['Date']=pd.to_datetime(frame.Date,errors='raise').dt.strftime('%Y-%m-%d')
    if frame.empty or frame[KEYS].isna().any().any() or frame.duplicated(KEYS).any():
        raise ValueError('預測資料為空或識別鍵缺失／重複。')
    for name in ['Store','Dept']:
        frame[name]=pd.to_numeric(frame[name],errors='raise')
        if not np.isfinite(frame[name]).all() or (frame[name]<=0).any() or (frame[name]%1!=0).any():raise ValueError('門市／部門須為正整數。')
        frame[name]=frame[name].astype(int)
    if not frame.XYZ.isin(['X','Y','Z']).all():raise ValueError('XYZ 只接受 X／Y／Z。')
    if frame.groupby(['Store','Dept']).XYZ.nunique().gt(1).any():raise ValueError('同一時序的 XYZ 不一致。')
    present=[]
    alpha=frame_alpha(frame)
    for model in MODELS:
        columns=interval_columns(model,alpha)
        if any(c in frame for c in columns):
            if not all(c in frame for c in columns):raise ValueError(model+' 分位數欄位不完整。')
            frame[columns]=frame[columns].apply(pd.to_numeric,errors='raise')
            values=frame[columns].to_numpy()
            if not np.isfinite(values).all() or (np.diff(values,axis=1)<0).any():raise ValueError(model+' 分位數非有限值或順序錯誤。')
            present.append(model)
    if not present:raise ValueError('至少需要一個模型的下界、中位數、上界；非 80% 區間請附 IntervalAlpha 欄。')
    if 'Weekly_Sales' not in frame:frame['Weekly_Sales']=np.nan
    frame['Weekly_Sales']=pd.to_numeric(frame.Weekly_Sales,errors='raise')
    if np.isinf(frame.Weekly_Sales).any():raise ValueError('實績不能包含無限值。')
    if 'IsHoliday' not in frame:frame['IsHoliday']=False
    holidays=frame.IsHoliday.astype(str).str.lower()
    if not holidays.isin(['true','false','0','1','0.0','1.0']).all():raise ValueError('IsHoliday 無法識別。')
    frame['IsHoliday']=holidays.isin(['true','1','1.0'])
    return frame


def load_result(content,name):
    if name.lower().endswith('.json'):
        value=json.loads(content.decode('utf-8-sig'))
        result=value if isinstance(value,dict) else {'predictions':value}
    else:result={'predictions':read_table(content,name).to_dict('records')}
    frame=validate_predictions(pd.DataFrame(result.get('predictions',[])))
    result['predictions']=json.loads(frame.to_json(orient='records'))
    # Normalize imported history to the same key/date/actual contract before charting.
    if result.get('history'):
        history=pd.DataFrame(result['history'])
        for field in KEYS+['Weekly_Sales','XYZ']:
            if field not in history:raise ValueError('歷史資料缺少 '+field)
        history['Date']=pd.to_datetime(history.Date,errors='raise').dt.strftime('%Y-%m-%d')
        for field in ['Store','Dept','Weekly_Sales']:history[field]=pd.to_numeric(history[field],errors='raise')
        if history.duplicated(KEYS).any() or history[KEYS].isna().any().any():raise ValueError('歷史資料鍵缺失或重複。')
        result['history']=json.loads(history.to_json(orient='records'))
    return result
