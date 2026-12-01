"""Central prediction interval contract: alpha is total tail probability."""
import numpy as np
import pandas as pd
import json

PUBLIC_ALPHAS=(.1,.2,.3,.4,.5)


def quantiles(alpha=.2):
    if not .01 <= float(alpha) <= .5:
        raise ValueError('alpha 須介於 0.01 與 0.50。')
    return (float(alpha)/2,.5,1-float(alpha)/2)


def label(q):return f'P{q*100:g}'


def columns(model,alpha=.2):return [f'{label(q)}_{model}' for q in quantiles(alpha)]


def frame_alpha(frame):
    if 'IntervalAlpha' not in frame:return .2  # Legacy P10/P90 results.
    values=pd.to_numeric(frame.IntervalAlpha,errors='raise')
    if values.isna().any() or values.nunique()!=1:raise ValueError('一份結果只能包含一個有效 alpha。')
    alpha=float(values.iloc[0]);quantiles(alpha)
    return alpha


def coverage_table(frame):
    rows=[]
    if frame.empty:return pd.DataFrame()
    alpha=frame_alpha(frame)
    for group in ['整體','X','Y','Z']:
        sub=frame if group=='整體' else frame[frame.XYZ.eq(group)]
        for model in ['HW','LGBM','LSTM']:
            names=columns(model,alpha)
            if sub.empty or not set(names+['Weekly_Sales'])<=set(sub):continue
            valid=sub.dropna(subset=names+['Weekly_Sales'])
            if valid.empty:continue
            low,mid,high=[valid[c].to_numpy() for c in names]
            y=valid.Weekly_Sales.to_numpy()
            coverage=float(np.mean((y>=low)&(y<=high)))
            rows.append({'分群':group,'模型':model,'alpha':alpha,'名目覆蓋率':1-alpha,
                         '實際覆蓋率':coverage,'覆蓋率差距':coverage-(1-alpha),
                         '平均區間寬度':float(np.mean(high-low)),'樣本數':len(valid)})
    return pd.DataFrame(rows)


def scope_catalog(predictions,history,tables):
    parts=[f[['Store','Dept']] for f in [predictions,history] if not f.empty and {'Store','Dept'}<=set(f)]
    for table in tables:
        f=pd.DataFrame(table['records'],columns=table['columns'])
        if {'Store','Dept','Weekly_Sales'}<=set(f):parts.append(f[['Store','Dept']])
    if not parts:return pd.DataFrame(columns=['Store','Dept'])
    result=pd.concat(parts).drop_duplicates()
    for col in ['Store','Dept']:result[col]=pd.to_numeric(result[col],errors='raise').astype(int)
    return result.sort_values(['Store','Dept'])


def comparison_signature(bundle):
    audit=bundle.get('audit',{})
    if not audit.get('data_sha256') or not audit.get('config'):return None
    config=dict(audit['config']);config.pop('alpha',None)
    # Runtime selection does not change the model specification; legacy outputs predate these fields.
    if 'lstm' in config:
        config['lstm']=dict(config['lstm'])
        config['lstm'].pop('device',None);config['lstm'].pop('gpu_microbatch',None)
    return audit['data_sha256']+json.dumps(config,sort_keys=True)


def compare_runs(bundles,store=None,dept=None,dates=None):
    """Same source, parameters, keys and finite actuals for every compared level."""
    from forecasting.charts import filter_scope
    if not bundles:return pd.DataFrame()
    signature=comparison_signature(bundles[-1])
    if signature is None:return pd.DataFrame()
    frames=[]
    keys=['Store','Dept','Date']
    for bundle in bundles:
        if comparison_signature(bundle)!=signature:continue
        frame=filter_scope(pd.DataFrame(bundle['predictions']),store,dept)
        if dates is not None:frame=frame[frame.Date.isin(dates)]
        alpha=frame_alpha(frame) if not frame.empty else .2
        needed=['Weekly_Sales']+[c for m in ['HW','LGBM','LSTM'] for c in columns(m,alpha)]
        if not set(needed)<=set(frame):continue
        frame=frame.dropna(subset=needed)
        frames.append(frame.set_index(keys))
    if not frames:return pd.DataFrame()
    common=frames[0].index
    for frame in frames[1:]:common=common.intersection(frame.index)
    if common.empty:return pd.DataFrame()
    reference=frames[0].loc[common]
    for frame in frames[1:]:
        if not np.allclose(reference.Weekly_Sales,frame.loc[common].Weekly_Sales):
            raise ValueError('不同 alpha 結果的共同樣本實績不一致，無法比較。')
    return pd.concat([coverage_table(frame.loc[common].reset_index()) for frame in frames],ignore_index=True)
