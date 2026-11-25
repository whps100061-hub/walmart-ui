"""Notebook XYZ definition; low-mean series retain an explicitly identified X fallback."""
import numpy as np


def classify(frame):
    stats=frame.groupby(['Store','Dept']).Weekly_Sales.agg(mean_sales='mean',std_sales='std',count='count').reset_index()
    valid=stats[stats.mean_sales>=100].copy()
    valid['CV']=valid.std_sales/valid.mean_sales
    low,high=valid.CV.quantile([.4,.7])
    if not np.isfinite([low,high]).all():
        raise ValueError('有效時序不足，無法建立 XYZ 百分位門檻。')
    valid['XYZ']=np.where(valid.CV<=low,'X',np.where(valid.CV<=high,'Y','Z'))
    output=frame.merge(valid[['Store','Dept','CV','XYZ']],on=['Store','Dept'],how='left',validate='many_to_one')
    output['XYZ_Fallback']=output.XYZ.isna()
    output['XYZ']=output.XYZ.fillna('X')
    output['CV']=output.CV.fillna(0)
    return output,valid,{'q40':float(low),'q70':float(high)}
