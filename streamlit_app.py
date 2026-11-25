"""Streamlit entry point. Import, parameter controls, orchestration and charts live in separate modules."""
import hmac
import io
import json
import os
from pathlib import Path
import threading
import uuid
import pandas as pd
import streamlit as st
from forecasting.charts import matrix,filter_scope
from forecasting.controls import parameter_form
from forecasting.data_io import read_table,to_table,role,load_result

st.set_page_config(page_title='Walmart｜三模型決策面板',page_icon='📊',layout='wide',initial_sidebar_state='collapsed')
st.markdown('''<style>
.block-container{padding-top:3.5rem;padding-bottom:.5rem;max-width:1900px}
h1{font-size:1.55rem!important;padding-bottom:.1rem!important}
[data-testid="stVerticalBlock"]{gap:.45rem}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.7rem}
</style>''',unsafe_allow_html=True)


@st.cache_resource
def training_lock():return threading.Lock()


def allowed_to_train():
    secret=os.environ.get('TRAINING_TOKEN','')
    if not secret:
        try:secret=st.secrets.get('TRAINING_TOKEN','')
        except (FileNotFoundError,st.errors.StreamlitSecretNotFoundError):pass
    if not secret:return True
    password=st.sidebar.text_input('運算存取密碼',type='password')
    return hmac.compare_digest(secret,password)


st.title('Walmart 決策預測面板')
st.caption('三模型 × 整體／XYZ · P10–P90 帶狀區間 · 實線＝實績　彩線＝P50　◆＝節慶　虛直線＝預測起點')
st.sidebar.title('資料與模型設定')
st.sidebar.caption('V4.0 · Python / Streamlit · 不載入示範資料')
with st.sidebar.expander('匯入預測結果',expanded=False):
    result_file=st.file_uploader('三模型 CSV 或完整 result.json',type=['csv','tsv','json','xlsx','xls'],key='result_file')
    if st.button('載入結果',disabled=result_file is None,width='stretch'):
        try:
            bundle=load_result(result_file.getvalue(),result_file.name)
            st.session_state.bundle=bundle;st.session_state.source=result_file.name
            st.session_state.pop('display_start',None)
            st.success('已載入真實結果；匯入本身不會訓練。')
        except Exception as error:st.error(str(error))

with st.sidebar.expander('多檔原始資料',expanded=False):
    uploads=st.file_uploader('train / stores / features；test 選填',accept_multiple_files=True,
        type=['csv','tsv','json','xlsx','xls'],key='raw_uploads')
    encoding=st.selectbox('CSV 文字編碼',['utf-8-sig','big5','utf-16'])
    sheets={}
    for index,file in enumerate(uploads):
        if file.name.lower().endswith(('.xlsx','.xls')):
            try:
                book=pd.ExcelFile(io.BytesIO(file.getvalue()))
                sheets[index]=st.selectbox(file.name+' 工作表',book.sheet_names,key=f'sheet_{index}')
            except Exception as error:st.error(str(error))
    if st.button('確認這批資料',disabled=not uploads,width='stretch'):
        try:
            if len(uploads)>30 or sum(f.size for f in uploads)>80*1024*1024:raise ValueError('整批上限為 30 檔／80 MB。')
            tables=[];summary=[]
            for i,file in enumerate(uploads):
                frame=read_table(file.getvalue(),file.name,sheets.get(i,0),encoding)
                kind=role(frame)
                if kind=='unknown':raise ValueError(file.name+' 缺少可辨識的原專題欄位。')
                tables.append(to_table(frame,file.name));summary.append({'檔案':file.name,'類型':kind,'列數':len(frame)})
            st.session_state.tables=tables;st.session_state.input_summary=summary
            st.success('資料已載入，尚未開始訓練。')
        except Exception as error:st.error(str(error))
    if st.session_state.get('input_summary'):st.dataframe(pd.DataFrame(st.session_state.input_summary),hide_index=True)
    st.caption('test.csv 不需 Weekly_Sales；目前僅保留待預測清單。模型仍執行 train 內回測。')

config=parameter_form()
authorized=allowed_to_train()
tables=st.session_state.get('tables',[])
train_clicked=st.sidebar.button('開始三模型訓練',type='primary',disabled=not tables or not authorized,width='stretch')
if train_clicked:
    lock=training_lock()
    if not lock.acquire(blocking=False):st.warning('已有訓練任務執行中，請稍後再試。')
    else:
        try:
            from forecasting.service import run
            folder=Path(__file__).parent/'.runs'/('streamlit-'+uuid.uuid4().hex)
            with st.status('執行原專題模型流程',expanded=True) as status:
                def progress(stage):status.update(label='正在執行：'+stage);st.write(stage)
                bundle=run(tables,config,folder,progress)
                status.update(label='三模型訓練完成',state='complete',expanded=False)
            st.session_state.bundle=bundle;st.session_state.source='本次模型訓練'
            st.session_state.pop('display_start',None)
        except Exception as error:
            st.error('訓練未完成：'+str(error))
        finally:lock.release()

bundle=st.session_state.get('bundle',{})
predictions=pd.DataFrame(bundle.get('predictions',[]))
history=pd.DataFrame(bundle.get('history',[]))
filters=st.columns([1,1,1.5,1,1,1])
stores=['全部']+(sorted(predictions.Store.unique().tolist()) if not predictions.empty else [])
store=filters[0].selectbox('門市',stores)
store=None if store=='全部' else store
store_frame=filter_scope(predictions,store)
departments=['全部']+(sorted(store_frame.Dept.unique().tolist()) if not store_frame.empty else [])
dept=filters[1].selectbox('部門',departments)
dept=None if dept=='全部' else dept
selected=filter_scope(predictions,store,dept)
past=filter_scope(history,store,dept)
dates=sorted(selected.Date.unique()) if not selected.empty else ['尚無資料']
if st.session_state.get('display_start') not in dates:st.session_state.display_start=dates[0]
start=filters[2].selectbox('顯示起始週',dates,key='display_start')
weeks=filters[3].selectbox('預測週數',[4,8,13,26,52],index=2)
history_weeks=filters[4].selectbox('歷史週數',[4,8,12,26,52],index=2)
density=filters[5].selectbox('圖表密度',['總覽 12 圖','放大閱讀'])
tabs=st.tabs(['12 圖總覽','資料與匯出','特徵與模型稽核'])
with tabs[0]:
    st.plotly_chart(matrix(selected,past,start if start!='尚無資料' else None,weeks,history_weeks,
                           480 if density=='總覽 12 圖' else 900),width='stretch',theme=None,
                    config={'displaylogo':False,'scrollZoom':False},key='forecast_matrix')
    if selected.empty:st.caption('尚無結果。展開左側設定，可匯入模型輸出，或載入原始資料後開始訓練。12 格保留空白，不產生示範曲線。')
    else:
        labels='、'.join(sorted(selected.XYZ.unique()))
        st.caption(f'來源：{st.session_state.get("source", "結果")}｜分類：{labels}｜同列三模型共用刻度；跨時序分位數加總僅為參考範圍，非校準後總需求區間。')
        if store is not None and dept is not None and 'XYZ_Fallback' in selected and selected.XYZ_Fallback.any():
            st.caption('此部門為低均值時序，依原程式回填 X，並非通過 CV 門檻的穩定需求判定。')
    used=bundle.get('audit',{}).get('config')
    if used and used!=config.to_dict():st.caption('目前圖表使用上次訓練參數；新設定須按「開始三模型訓練」才會更新結果。')
with tabs[1]:
    if not selected.empty:
        display_dates=[d for d in dates if d>=start][:weeks]
        exported=selected[selected.Date.isin(display_dates)]
        st.download_button('下載所選門市／部門預測 CSV',exported.to_csv(index=False).encode('utf-8-sig'),
                           f'forecast_store-{store or "all"}_dept-{dept or "all"}.csv','text/csv')
        st.download_button('下載完整結果與參數 JSON',json.dumps(bundle,ensure_ascii=False,allow_nan=False),
                           'walmart_result.json','application/json')
        st.dataframe(exported,hide_index=True,width='stretch')
    pending=bundle.get('pending_targets',[])
    if pending:st.info(f'已保留 {len(pending):,} 筆 test 待預測資料；圖表不包含這些資料的未來預測。')
with tabs[2]:
    st.write('多檔匯入 → 預處理 → 特徵分析 → XYZ → STL＋HW／LightGBM／LSTM → 共同樣本區間圖')
    st.caption('XYZ 沿用全期間 CV 的 40／70 百分位。LightGBM 使用固定 19 欄；LSTM 使用 XGBoost 篩選清單。HW 為固定起點多步，其餘逐週使用已知歷史。')
    if bundle.get('importance'):st.dataframe(pd.DataFrame(bundle['importance']),hide_index=True)
    if bundle.get('audit'):st.json(bundle['audit'])
    else:st.info('尚未載入訓練稽核；已匯入 CSV 的結果不會被假定為目前參數所產生。')
