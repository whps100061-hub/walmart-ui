"""Export explicitly supplied trained results into a lightweight public data package."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from forecasting.data_io import validate_predictions
from forecasting.intervals import frame_alpha,comparison_signature,PUBLIC_ALPHAS


def export(paths,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    manifest={'description':'已訓練正式模型回測結果；不在公開網站執行訓練','levels':[]}
    signature=None
    for index,path in enumerate(paths):
        payload=Path(path).read_bytes();bundle=json.loads(payload)
        current=comparison_signature(bundle)
        if current is None:raise ValueError('結果缺少可驗證的資料指紋或參數。')
        if signature is not None and signature!=current:raise ValueError('不同資料或參數不可混入同一公開結果集。')
        signature=current
        frame=validate_predictions(pd.DataFrame(bundle['predictions']))
        alpha=frame_alpha(frame)
        if alpha not in PUBLIC_ALPHAS:raise ValueError('公開水準只允許 0.1、0.2、0.3、0.4、0.5。')
        if any(item['alpha']==alpha for item in manifest['levels']):raise ValueError('alpha 重複。')
        name=f'alpha-{alpha:g}.parquet'
        frame.to_parquet(output/name,index=False,compression='zstd')
        if index==0:
            history=pd.DataFrame(bundle['history'])
            history[['Store','Dept','Date','Weekly_Sales','IsHoliday','XYZ']].to_parquet(output/'history.parquet',index=False,compression='zstd')
        metadata={'alpha':alpha,'file':name,'rows':len(frame),'start':frame.Date.min(),'end':frame.Date.max(),
                  'source_sha256':hashlib.sha256(payload).hexdigest(),'audit':bundle['audit']}
        manifest['levels'].append(metadata)
    manifest['levels'].sort(key=lambda item:item['alpha'])
    (output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    return manifest


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--result',type=Path,action='append',required=True)
    p.add_argument('--output',type=Path,default=Path('public_app/data'))
    a=p.parse_args();manifest=export(a.result,a.output)
    print([(item['alpha'],item['rows']) for item in manifest['levels']])
