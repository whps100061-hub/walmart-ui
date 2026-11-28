"""Training orchestration. No UI imports; callers receive progress and a serializable bundle."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from forecasting.preprocessing import prepare,records
from forecasting.features import build_features_full,analyze_features,FINAL_FEATURES
from forecasting.segmentation import classify
from forecasting.models import hw,lightgbm,lstm
from forecasting.data_io import validate_predictions


def run(tables,config,output,progress=lambda stage:None):
    config.validate();output=Path(output);output.mkdir(parents=True,exist_ok=True)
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
    hw_result=hw.train(frame,cutoff,config.hw)
    progress('LightGBM')
    lgbm_result,lgbm_audit=lightgbm.train(frame,cutoff,config.lgbm)
    progress('LSTM')
    context={'df_fe_full':frame,'SELECTED_FEATURES':selected,'TEST_START':cutoff,
             'config':config.lstm,'X_train':frame.loc[frame.Date<cutoff,FINAL_FEATURES]}
    data=lstm.lstmq_prepare_selected(context)
    lstm_result=lstm.lstmq_fit(data,config.lstm,output/'lstm')
    keys=['Store','Dept','Date']
    base=frame.loc[frame.Date>=cutoff,keys+['Weekly_Sales','IsHoliday','XYZ','CV','XYZ_Fallback']].copy()
    base=base.merge(hw_result,on=keys,validate='one_to_one').merge(lgbm_result,on=keys,validate='one_to_one')
    base=base.merge(lstm_result['predictions'][keys+['P10','P50','P90']].rename(
        columns={f'P{q}':f'P{q}_LSTM' for q in [10,50,90]}),on=keys,validate='one_to_one')
    crossings={}
    for model in ['HW','LGBM','LSTM']:
        columns=[f'P{q}_{model}' for q in [10,50,90]]
        values=base[columns].to_numpy()
        crossings[model]=int((np.diff(values,axis=1)<0).any(axis=1).sum())
        base[columns]=np.sort(values,axis=1)
    base=validate_predictions(base)
    history=frame[keys+['Weekly_Sales','IsHoliday','XYZ','CV','XYZ_Fallback']].copy()
    history['Date']=history.Date.dt.strftime('%Y-%m-%d')
    result={'predictions':records(base),'history':records(history),'pending_targets':pending,
        'classification':records(classification),'importance':records(importance),
        'audit':{'source':'最終參數 Notebook（2026-11-28）模組化適配',
                 'parameter_reference_sha256':'278DF19A5FC169643CEF056399A069BD1F7AEADD09A82A6189ECFD06BE205083','config':config.to_dict(),
                 'cutoff':config.cutoff,**thresholds,'crossings':crossings,
                 'lightgbm_effective':lgbm_audit,'lightgbm_features':FINAL_FEATURES,
                 'lstm_features':selected,'lstm_epochs':lstm_result['trained_epochs'],
                 'input_rows':len(raw),'prediction_rows':len(base)}}
    (output/'result.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False),encoding='utf8')
    base.to_csv(output/'predictions.csv',index=False)
    progress('完成')
    return result
