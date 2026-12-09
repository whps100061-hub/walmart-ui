"""Public, read-only presentation. No training, upload, credentials or GPU dependencies."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
import streamlit as st
from forecasting.charts import matrix,filter_scope,training_history
from forecasting.intervals import coverage_table,PUBLIC_ALPHAS
from forecasting.theme import apply_theme,heading,coverage_strip
from forecasting.decision_ui import render_xyz,render_performance,render_choice,render_inventory_limit,render_weekly_detail
from forecasting.decision import performance_table

ROOT=Path(__file__).parent/'data'
st.set_page_config(page_title='Walmart｜公開預測展示',page_icon='📊',layout='wide')
apply_theme(st)


@st.cache_data
def manifest():return json.loads((ROOT/'manifest.json').read_text(encoding='utf8'))


@st.cache_data(max_entries=6)
def predictions(filename):return pd.read_parquet(ROOT/filename)


@st.cache_data
def history():return pd.read_parquet(ROOT/'history.parquet')


try:metadata=manifest()
except FileNotFoundError:
    st.error('尚未發布訓練結果。');st.stop()
levels=metadata['levels'];alphas=[item['alpha'] for item in levels]
if st.session_state.get('public_alpha') not in PUBLIC_ALPHAS:st.session_state.public_alpha=.2
intro,level_control=st.columns([2.8,1.2],vertical_alignment='bottom')
with intro:
    heading(st,'Walmart 需求預測','比較三種模型在整體與 X／Y／Z 分群的區間預測。')
with level_control:
    alpha=st.select_slider('alpha（雙尾總機率）',options=list(PUBLIC_ALPHAS),key='public_alpha',
                           help='雙尾總機率；調整後直接顯示對應的已訓練結果。')
if alpha not in alphas:
    st.info(f'alpha={alpha:g} 的正式模型結果尚未發布。已備妥：'+ '、'.join(f'{a:g}' for a in alphas))
    st.stop()
entry=next(item for item in levels if item['alpha']==alpha)
data=predictions(entry['file']);past=history()
filters=st.columns([1,1,1.3,1,1])
store=filters[0].selectbox('門市',['全部']+sorted(data.Store.unique().tolist()),key='public_store')
store=None if store=='全部' else store
subset=filter_scope(data,store)
depts=['全部']+sorted(subset.Dept.unique().tolist())
if st.session_state.get('public_dept') not in depts:st.session_state.public_dept='全部'
dept=filters[1].selectbox('部門',depts,key='public_dept');dept=None if dept=='全部' else dept
subset=filter_scope(subset,dept=dept);past=filter_scope(past,store,dept)
dates=sorted(subset.Date.unique())
if not dates:st.info('此範圍無共同預測結果。');st.stop()
if st.session_state.get('public_start') not in dates:st.session_state.public_start=dates[0]
start=filters[2].selectbox('起始週',dates,key='public_start')
weeks=filters[3].selectbox('測試期顯示週數',[4,8,13,26,52],index=4)
history_weeks=filters[4].selectbox('訓練歷史週數',[4,8,12,26,52,91],index=5)
cutoff=entry['audit']['config']['cutoff']
past=training_history(past,cutoff)
st.caption(f'訓練期 {training_history(history(),cutoff).Date.nunique()} 週｜測試期 {data.Date.nunique()} 週｜切分日 {cutoff}；圖中虛線為測試起點。')
selected_dates=[d for d in dates if d>=start][:weeks]
selected=subset[subset.Date.isin(selected_dates)]
metrics=coverage_table(selected)
decision_scores=performance_table(selected)
coverage_strip(st,alpha,metrics)
st.caption('歷史回測｜目前分群：'+'、'.join(sorted(subset.XYZ.unique()))+'。依列比較整體與分群，依欄比較三種模型。')
tabs=st.tabs(['12 圖預測總覽','XYZ 需求分析','模型績效','模型選擇','資料與匯出','庫存決策延伸'])
with tabs[0]:
    st.plotly_chart(matrix(subset,past,start,weeks,history_weeks,height=560),width='stretch',theme=None,
                    config={'displaylogo':False,'scrollZoom':False},key='public_matrix')
    st.caption('灰線＝實績；彩線＝P50；陰影＝預測區間；◆＝節慶。整體／分類帶狀圖為逐序列分位數加總的參考範圍；覆蓋率使用逐筆門市／部門／週計算。')
    st.caption('每圖 MIS 按目前門市、部門與日期範圍的三模型共同有效樣本逐筆計算；同一 alpha 下比較。')
    if store is not None and dept is not None:
        with st.expander('查詢單一門市／部門的逐週分位數'):
            render_weekly_detail(st,selected)
with tabs[1]:
    render_xyz(st,subset,past)
with tabs[2]:
    render_performance(st,decision_scores)
    with st.expander('MIS 如何判讀？'):
        st.latex(r'\mathrm{MIS}_{\alpha}=\frac{1}{n}\sum_{i=1}^{n}\left[(U_i-L_i)+\frac{2}{\alpha}\max(L_i-y_i,0)+\frac{2}{\alpha}\max(y_i-U_i,0)\right]')
        st.write('MIS 同時計入區間寬度與實績越界懲罰；交叉端點保留來源數值並列出筆數。')
with tabs[3]:
    render_choice(st,decision_scores)
with tabs[4]:
    st.dataframe(metrics,hide_index=True,width='stretch')
    st.download_button('下載目前查詢預測 CSV',selected.to_csv(index=False).encode('utf-8-sig'),
                       f'walmart-alpha-{alpha:g}.csv','text/csv')
    st.download_button('下載目前覆蓋率 CSV',metrics.to_csv(index=False).encode('utf-8-sig'),'coverage.csv','text/csv')
    st.json({'alpha':alpha,'筆數':entry['rows'],'回測起點':entry['start'],'回測終點':entry['end'],
             '模型設定':entry['audit']['config'],'來源校驗':entry['source_sha256']})
    st.caption('此為歷史回測，不是未知未來的即時預測。HW 為固定起點多步，其餘模型使用逐週已知歷史；XYZ 沿用全期間資料。')
with tabs[5]:
    render_inventory_limit(st)
st.caption('只提供已發布的 alpha，不插值、不偽造其他水準。公開網站不接受原始資料上傳，也不執行模型訓練。')
