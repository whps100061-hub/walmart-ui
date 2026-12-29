import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from forecasting.intervals import mis_table,coverage_table,columns
from forecasting.charts import matrix,filter_scope


def fixture(alpha=.2):
    frame=pd.DataFrame({'Store':[1,1,2,2],'Dept':[1]*4,
        'Date':pd.to_datetime(['2020-01-01','2020-01-08']*2),
        'XYZ':['X','X','Y','Z'],'Weekly_Sales':[5.,12.,-2.,5.],
        'IsHoliday':[False]*4,'IntervalAlpha':[alpha]*4})
    for model in ['HW','LGBM','LSTM']:
        for col,value in zip(columns(model,alpha),[0.,5.,10.]):frame[col]=value
    return frame


class MISTests(unittest.TestCase):
    def test_formula_all_levels(self):
        for alpha in [.1,.2,.3,.4]:
            table=mis_table(fixture(alpha))
            self.assertEqual(len(table),12)
            self.assertAlmostEqual(table.iloc[0].MIS,10+2/alpha)
            self.assertEqual(table.iloc[0]['MIS共同樣本數'],4)
            self.assertIn('MIS',coverage_table(fixture(alpha)))

    def test_common_samples_and_crossing(self):
        frame=fixture();frame.loc[0,'P90_LSTM']=np.nan;frame.loc[1,'Weekly_Sales']=np.inf
        table=mis_table(frame)
        self.assertEqual(table.iloc[0]['MIS共同樣本數'],2)
        self.assertEqual(table.iloc[0]['MIS未納入筆數'],2)
        frame=fixture().iloc[:1].copy();frame['P10_HW']=8.;frame['P90_HW']=2.
        row=mis_table(frame).iloc[0]
        self.assertEqual(row.MIS,54.)
        self.assertEqual(row['交叉區間筆數'],1)

    def test_twelve_labels_and_scope(self):
        fig=matrix(fixture(),weeks=1)
        labels=[a.text for a in fig.layout.annotations if a.text.startswith('MIS')]
        self.assertEqual(len(labels),12)
        self.assertEqual(labels[0],'MIS $20.00 · n=2 · 覆蓋率 50.0%')
        badges=[a for a in fig.layout.annotations if a.text.startswith('MIS')]
        self.assertTrue(all(a.y==1 and a.yshift>0 and a.yanchor=='bottom' for a in badges))
        self.assertEqual(sum('━ 實際值' in a.text for a in fig.layout.annotations),12)
        self.assertTrue(all(getattr(fig.layout,'yaxis'+(str(i) if i>1 else '')).range==(0,100_000_000)
                            for i in range(1,13)))
        for alpha in [.1,.2,.3,.4]:
            chart=matrix(fixture(alpha))
            legends=[a.text for a in chart.layout.annotations if '━ 實際值' in a.text]
            self.assertTrue(all(f'區間 P{alpha*50:g}–P{100-alpha*50:g}' in s for s in legends))
            self.assertTrue(any('區間下界' in (t.hovertemplate or '') for t in chart.data))
            self.assertTrue(any('區間上界' in (t.hovertemplate or '') for t in chart.data))
        fig=matrix(filter_scope(fixture(),store=1),weeks=1)
        labels=[a.text for a in fig.layout.annotations if a.text.startswith('MIS')]
        self.assertEqual(labels[0],'MIS $10.00 · n=1 · 覆蓋率 100.0%')
        self.assertEqual(labels.count('MIS — 無法評估'),6)
        series=filter_scope(fixture(),store=1,dept=1)
        focused=matrix(series,groups=['X'])
        self.assertEqual(len([key for key in focused.layout if key.startswith('xaxis')]),3)
        self.assertTrue(all(getattr(focused.layout,'yaxis'+(str(i) if i>1 else '')).range==(0,80_000)
                            for i in range(1,4)))
        self.assertEqual(len([a for a in focused.layout.annotations if a.text.startswith('MIS')]),3)
        self.assertEqual(sum('━ 實際值' in a.text for a in focused.layout.annotations),3)
        self.assertFalse(any(a.text in ('整體','Y','Z') for a in focused.layout.annotations))
        empty=fixture();empty['Weekly_Sales']=np.nan
        self.assertTrue(all(a.text=='MIS — 無法評估' for a in matrix(empty).layout.annotations if a.text.startswith('MIS')))

    def test_lightgbm_decision_chart_uses_only_its_model_column(self):
        chart=matrix(fixture(),models=('LGBM',))
        self.assertEqual(len([a for a in chart.layout.annotations if a.text.startswith('MIS')]),4)
        self.assertEqual(len([a for a in chart.layout.annotations if '━ 實際值' in a.text]),4)
        self.assertFalse(any('STL + HW' in (trace.name or '') or 'LSTM' in (trace.name or '')
                             for trace in chart.data))
        self.assertTrue(all(getattr(chart.layout,'yaxis'+(str(i) if i>1 else '')).range==(0,100_000_000)
                            for i in range(1,5)))
        focused=matrix(filter_scope(fixture(),store=1,dept=1),groups=['X'],models=('LGBM',))
        self.assertEqual(len([a for a in focused.layout.annotations if a.text.startswith('MIS')]),1)
        self.assertEqual(focused.layout.yaxis.range,(0,80_000))


if __name__=='__main__':unittest.main()
