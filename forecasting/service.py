"""Training orchestration. No UI imports; callers receive progress and a serializable bundle."""
import json
import hashlib
import time
from pathlib import Path
import numpy as np
import pandas as pd
from forecasting.preprocessing import prepare,records
from forecasting.features import build_features_full,analyze_features,FINAL_FEATURES
from forecasting.segmentation import classify
from forecasting.models import hw,lightgbm,lstm
from forecasting.data_io import validate_predictions
from forecasting.intervals import columns,quantiles,label
from forecasting.config import normalize_config


def run(tables,config,output,progress=lambda stage:None):
    config=normalize_config(config)
    config.validate();output=Path(output);output.mkdir(parents=True,exist_ok=True)
    from forecasting.runtime import select_device
    select_device(config.lstm.device)
    notify=progress
    started=time.monotonic()
    def progress(message):
        event={'message':message,'elapsed_seconds':round(time.monotonic()-started,1)}
        (output/'progress.json').write_text(json.dumps(event,ensure_ascii=False),encoding='utf8')
        with (output/'progress.jsonl').open('a',encoding='utf8') as log:
            log.write(json.dumps(event,ensure_ascii=False)+'\n')
        notify(message)
    cutoff=pd.Timestamp(config.cutoff)
    progress('預處理')
    raw=prepare(tables,config.cutoff,config.lstm.lookback)
    pending=raw.attrs.pop('pending_targets')
    progress('特徵分析')
    frame=build_features_full(raw)
    importance,selected=analyze_features(frame,cutoff)
    progress('XYZ 分類')
    frame,classification,thresholds=classify(frame)
    progress('STL + HW')
    hw_result=hw.train(frame,cutoff,config.hw,config.alpha,progress)
    keys=['Store','Dept','Date']
    partial=frame.loc[frame.Date>=cutoff,keys+['Weekly_Sales','IsHoliday','XYZ']].merge(hw_result,on=keys,validate='one_to_one')
    partial['IntervalAlpha']=config.alpha
    partial.to_csv(output/'partial_predictions.csv',index=False)
    progress('LightGBM')
    lgbm_result,lgbm_audit=lightgbm.train(frame,cutoff,config.lgbm,config.alpha,progress)
    partial=partial.merge(lgbm_result,on=keys,validate='one_to_one')
    names=columns('LGBM',config.alpha)
    partial[names]=np.sort(partial[names].to_numpy(),axis=1)
    partial.to_csv(output/'partial_predictions.csv',index=False)
    progress('LSTM')
    context={'df_fe_full':frame,'SELECTED_FEATURES':selected,'TEST_START':cutoff,
             'config':config.lstm,'X_train':frame.loc[frame.Date<cutoff,FINAL_FEATURES]}
    data=lstm.lstmq_prepare_selected(context)
    lstm_result=lstm.lstmq_fit(data,config.lstm,output/'lstm',config.alpha,progress)
    keys=['Store','Dept','Date']
    base=frame.loc[frame.Date>=cutoff,keys+['Weekly_Sales','IsHoliday','XYZ','CV','XYZ_Fallback']].copy()
    base=base.merge(hw_result,on=keys,validate='one_to_one').merge(lgbm_result,on=keys,validate='one_to_one')
    names=[label(q) for q in quantiles(config.alpha)]
    base=base.merge(lstm_result['predictions'][keys+names].rename(
        columns={name:f'{name}_LSTM' for name in names}),on=keys,validate='one_to_one')
    crossings={}
    for model in ['HW','LGBM','LSTM']:
        names=columns(model,config.alpha)
        values=base[names].to_numpy()
        crossings[model]=int((np.diff(values,axis=1)<0).any(axis=1).sum())
        base[names]=np.sort(values,axis=1)
    base['IntervalAlpha']=config.alpha
    base=validate_predictions(base)
    history=frame[keys+['Weekly_Sales','IsHoliday','XYZ','CV','XYZ_Fallback']].copy()
    history['Date']=history.Date.dt.strftime('%Y-%m-%d')
    result={'predictions':records(base),'history':records(history),'pending_targets':pending,
        'classification':records(classification),'importance':records(importance),
        'audit':{'source':'最終參數 Notebook（2026-11-28）模組化適配',
                 'parameter_reference_sha256':'278DF19A5FC169643CEF056399A069BD1F7AEADD09A82A6189ECFD06BE205083','config':config.to_dict(),
                 'cutoff':config.cutoff,**thresholds,'crossings':crossings,
                 'data_sha256':hashlib.sha256(raw.to_json(orient='split',date_format='iso').encode()).hexdigest(),
                 'lightgbm_effective':lgbm_audit,'lightgbm_features':FINAL_FEATURES,
                 'lstm_features':selected,'lstm_epochs':lstm_result['trained_epochs'],
                 'lstm_device':lstm_result['device'],'lstm_effective_microbatch':lstm_result['microbatch'],
                 'input_rows':len(raw),'prediction_rows':len(base)}}
    (output/'result.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False),encoding='utf8')
    base.to_csv(output/'predictions.csv',index=False)
    progress('完成')
    return result
