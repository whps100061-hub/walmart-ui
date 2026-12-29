"""Streamlit entry point. Import, parameter controls, orchestration and charts live in separate modules."""
import hmac
import io
import json
import os
from pathlib import Path
import threading
import uuid
from dataclasses import replace
import pandas as pd
import streamlit as st
from forecasting import charts, theme
from importlib import reload

if getattr(charts, 'OVERVIEW_Y_MAX', None) != 100_000_000:
    reload(charts)
if not hasattr(theme, 'COVERAGE_SCOPE'):
    reload(theme)
from forecasting.charts import matrix,filter_scope,training_history
from forecasting.controls import parameter_form
from forecasting.data_io import read_table,to_table,role,load_result
from forecasting.intervals import scope_catalog,frame_alpha,coverage_table,compare_runs,comparison_signature
from forecasting.presentation import remember,available_results,select_result
from forecasting.intervals import PUBLIC_ALPHAS
from forecasting.prepared import levels as prepared_levels, load as load_prepared
from forecasting.archive_results import ARCHIVE as COLAB_ARCHIVE, load as load_colab_archive
from forecasting.theme import apply_theme,heading,coverage_strip
from forecasting.decision_ui import render_xyz,render_performance,render_choice,render_inventory_limit,render_weekly_detail
from forecasting.decision import performance_table
from forecasting.config import normalize_config

st.set_page_config(page_title='零售管理決策支援面板｜Walmart',page_icon='📊',layout='wide',initial_sidebar_state='collapsed')
apply_theme(st)


@st.cache_resource
def training_lock():return threading.Lock()


@st.cache_resource(max_entries=1,show_spinner='載入已訓練預測結果…')
def prepared_result(alpha,history_revision):
    if alpha == .2:
        return load_colab_archive()
    bundle=load_prepared(alpha)
    bundle['source_label']=f'本機既有 alpha={alpha:g} 訓練結果'
    return bundle


def allowed_to_train():
    secret=os.environ.get('TRAINING_TOKEN','')
    if not secret:
        try:secret=st.secrets.get('TRAINING_TOKEN','')
        except (FileNotFoundError,st.errors.StreamlitSecretNotFoundError):pass
    if not secret:return True
    password=st.sidebar.text_input('運算存取密碼',type='password')
    return hmac.compare_digest(secret,password)


source_mode=st.radio('資料來源',['專題已訓練結果','自行匯入／訓練'],horizontal=True,
    index=1 if st.session_state.get('bundle') or st.session_state.get('tables') else 0,
    help='展示模式優先讀取 Colab 壓縮檔 alpha=0.2；其餘 alpha 使用本機既有結果。自行匯入模式保留多檔讀取、切分、模型參數與訓練。')
training_mode=source_mode=='自行匯入／訓練'
st.sidebar.title('資料與模型設定' if training_mode else '展示說明')
st.sidebar.caption('V4.0 · Python / Streamlit')
if not training_mode:
    st.sidebar.caption('alpha=0.2 顯示 Colab 壓縮檔結果；其他水準顯示本機既有結果。切至「自行匯入／訓練」可載入資料、調整參數並訓練。')
if training_mode:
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

config=parameter_form() if training_mode else normalize_config(st.session_state.get('training_config'))
authorized=allowed_to_train() if training_mode else False
tables=st.session_state.get('tables',[])
base_bundle=st.session_state.get('bundle',{}) if source_mode=='自行匯入／訓練' else {}
runs=st.session_state.setdefault('interval_runs',{})
remember(runs,base_bundle)
if base_bundle.get('predictions') and st.session_state.get('alpha_source_id')!=id(base_bundle):
    st.session_state.main_alpha=frame_alpha(pd.DataFrame(base_bundle['predictions']))
    st.session_state.alpha_source_id=id(base_bundle)
if 'main_alpha' not in st.session_state:st.session_state.main_alpha=config.alpha
if st.session_state.main_alpha not in PUBLIC_ALPHAS:st.session_state.main_alpha=.2
options=available_results(runs,base_bundle) if source_mode=='自行匯入／訓練' else prepared_levels()
intro,level_control=st.columns([2.8,1.2],vertical_alignment='bottom')
with intro:
    heading(st,'零售管理決策支援面板','以 LightGBM 區間預測支援門市與部門決策；三模型比較另設專頁。')
with level_control:
    alpha=st.select_slider('alpha',options=list(PUBLIC_ALPHAS),key='main_alpha',
                    help='調整後立即顯示相同資料與模型參數的已備妥結果，不會觸發訓練。')
    st.caption('可用 alpha：'+('、'.join(f'{a:g}' for a in sorted(options)) or '尚無結果'))
config=replace(config,alpha=alpha)
st.session_state.training_config=config
prepare_clicked=False
train_clicked=False
levels=[]
if training_mode:
    with st.expander('準備即時演示所需的水準',expanded=False):
        levels=st.multiselect('預先訓練的 alpha',list(PUBLIC_ALPHAS),default=list(PUBLIC_ALPHAS))
        st.caption('這一步會依序訓練所選水準，可能耗時；完成後拖動主畫面 alpha 即可切圖，無須套用或重訓。已有各水準完整 JSON 也可依序從側欄載入。')
        prepare_clicked=st.button('預先訓練所選水準',disabled=not tables or not authorized or not levels)
    train_clicked=st.sidebar.button('開始三模型訓練',type='primary',disabled=not tables or not authorized,width='stretch')
if train_clicked or prepare_clicked:
    lock=training_lock()
    if not lock.acquire(blocking=False):st.warning('已有訓練任務執行中，請稍後再試。')
    else:
        try:
            from forecasting.service import run
            live_progress=st.empty()
            with st.status('執行原專題模型流程',expanded=True) as status:
                for level in (sorted(set(levels+[alpha])) if prepare_clicked else [alpha]):
                    folder=Path(__file__).parent/'.runs'/('streamlit-'+uuid.uuid4().hex)
                    def progress(stage):
                        status.update(label=f'alpha={level:g}｜'+stage)
                        live_progress.info(stage)
                    completed=run(tables,replace(config,alpha=level),folder,progress)
                    remember(runs,completed)
                    st.session_state.bundle=completed
                    st.session_state.source='本次模型訓練'
                status.update(label='三模型訓練完成',state='complete',expanded=False)
            live_progress.success('訓練及評估完成，結果已儲存。')
            st.session_state.pop('display_start',None)
        except Exception as error:
            st.error('訓練未完成：'+str(error))
        finally:lock.release()

base_bundle=st.session_state.get('bundle',{}) if source_mode=='自行匯入／訓練' else {}
remember(runs,base_bundle)
options=available_results(runs,base_bundle) if source_mode=='自行匯入／訓練' else {}
bundle=select_result(options,alpha)
if source_mode=='專題已訓練結果' and alpha in prepared_levels():
    bundle=prepared_result(alpha,'colab-archive-20261229-v2')
    base_bundle=bundle
if base_bundle:
    st.session_state.alpha_source_id=id(base_bundle)
if not bundle and base_bundle.get('predictions'):
    st.info(f'alpha={alpha:g} 尚未備妥，因此不顯示其他水準的舊曲線。請選上方已備妥的 alpha 即時演示，或展開「準備即時演示所需的水準」。')
if source_mode=='專題已訓練結果':
    if bundle.get('archive_result'):
        st.caption('目前來源：2026-12-29 Colab 壓縮檔三模型共同樣本預測（alpha=0.2）；訓練期 91 週實績由本機既有資料補入，測試期逐筆實績已核對一致。')
    elif bundle:
        st.warning(f'alpha={alpha:g}：壓縮檔未提供此水準，改用本機既有訓練結果。它與壓縮檔 alpha=0.2 的模型輸出不同，不視為同批跨 alpha 比較。')
predictions=pd.DataFrame(bundle.get('predictions',[]))
history=pd.DataFrame(bundle.get('history',[]))
catalog=scope_catalog(pd.DataFrame(base_bundle.get('predictions',[])),pd.DataFrame(base_bundle.get('history',[])),tables)
signature=comparison_signature(base_bundle)
filters=st.columns([1,1,1.5,1,1,1]) if training_mode else st.columns([1,1,1])
prepared_departments={1:[17],2:[46],31:[3]}
stores=['全部']+sorted(catalog.Store.unique().tolist()) if training_mode else ['全部',*sorted(prepared_departments)]
if st.session_state.get('scope_store') not in stores:st.session_state.scope_store='全部'
store=filters[0].selectbox('門市',stores,key='scope_store',help='可輸入編號搜尋；原始資料確認後即可選擇，無須等待模型訓練。')
store=None if store=='全部' else store
store_frame=filter_scope(catalog,store)
departments=(['全部']+(sorted(store_frame.Dept.unique().tolist()) if not store_frame.empty else [])
             if training_mode else (prepared_departments[store] if store is not None else ['全部']))
if st.session_state.get('scope_dept') not in departments:st.session_state.scope_dept=departments[0]
dept=filters[1].selectbox('部門',departments,key='scope_dept',help='只列出所選門市存在的部門，可輸入編號搜尋。')
dept=None if dept=='全部' else dept
selected=filter_scope(predictions,store,dept)
past=filter_scope(history,store,dept)
dates=sorted(selected.Date.unique()) if not selected.empty else ['尚無資料']
if training_mode:
    if st.session_state.get('display_start') not in dates:st.session_state.display_start=dates[0]
    start=filters[2].selectbox('顯示起始週',dates,key='display_start')
    weeks=filters[3].selectbox('測試期顯示週數',[4,8,13,26,52],index=4 if bundle.get('prepared') else 2)
    history_weeks=filters[4].selectbox('訓練歷史週數',[4,8,12,26,52,91],index=5 if bundle.get('prepared') else 2)
    density=filters[5].selectbox('圖表密度',['標準檢視','放大閱讀'])
else:
    start=dates[0]
    weeks=52
    history_weeks=91
    density=filters[2].selectbox('圖表密度',['標準檢視','放大閱讀'])
single_series=store is not None and dept is not None
cutoff=bundle.get('audit',{}).get('config',{}).get('cutoff') or (predictions.Date.min() if not predictions.empty else config.cutoff)
training_past=training_history(past,cutoff)
if bundle.get('prepared'):
    st.caption(f'訓練期 {training_history(history,cutoff).Date.nunique()} 週｜測試期 {predictions.Date.nunique()} 週｜切分日 {cutoff}；圖中虛線為測試起點。')
display_dates=[d for d in dates if d>=start][:weeks]
exported=selected if len(display_dates)==len(dates) else selected[selected.Date.isin(display_dates)]
scope_metrics=coverage_table(exported)
decision_scores=performance_table(exported)
if catalog.empty:
    st.info('請先確認原始資料或載入預測結果，門市／部門選單才會有可查詢編號。')


def forecast_chart(models, key):
    """Use the same source data and window on both decision pages."""
    if selected.empty and single_series:
        st.info('此門市／部門尚無預測結果。可載入模型輸出或開始三模型訓練。')
    elif single_series and selected.XYZ.nunique()!=1:
        st.error('此門市／部門出現多個 XYZ 分類，請先確認來源資料。')
    else:
        groups=[selected.XYZ.iloc[0]] if single_series else None
        if single_series:
            st.subheader(f'門市 {store}・部門 {dept}｜{groups[0]} 類')
            st.caption('僅顯示此門市／部門的區間預測；整體與其他 XYZ 類別已隱藏。')
        graph_height=((280 if density=='標準檢視' else 400) if single_series
                      else (720 if len(models)==1 and density=='標準檢視' else 900 if len(models)==1
                            else 640 if density=='標準檢視' else 800))
        st.plotly_chart(matrix(selected,training_past,start if start!='尚無資料' else None,
                               weeks,history_weeks,graph_height,groups=groups,models=models,metrics=scope_metrics,
                               overall_actuals=history if bundle.get('prepared') and not single_series else None),
                        width='stretch',theme=None,config={'displaylogo':False,'scrollZoom':False},key=key)
        st.caption('單一門市／部門縱軸固定 0–80K（千美元）；超出刻度的數值仍保留於逐週表。' if single_series
                   else '整體與 XYZ 顯示每週銷售總額，縱軸為 0–100M（美元）。')
    if bundle.get('prepared') and not single_series:
        st.caption('整體實績涵蓋全店銷售紀錄。預測區間、MIS 與覆蓋率使用模型預測樣本。')
    if selected.empty:
        st.caption('尚無預測結果。可載入模型輸出或開始三模型訓練；原始資料本身不會產生預測曲線。')
    else:
        labels='、'.join(sorted(selected.XYZ.unique()))
        st.caption(f'來源：{bundle.get("source_label", "專題預先訓練結果" if bundle.get("prepared") else st.session_state.get("source", "結果"))}｜分類：{labels}。'+
                   ('' if single_series else '區間上下界與 P50 為各門市／部門分位數加總，僅供參考。'))
        st.caption('每圖 MIS 使用三模型共同有效的逐筆樣本；同一 alpha 下越低越好。實線＝實績，彩線＝P50，陰影＝區間，◆＝節慶。')
        if bundle.get('archive_result'):
            st.caption('壓縮檔保留原始分位數：LightGBM 有 297 筆下界高於上界，MIS 依原始端點計算；XYZ 分群檔有 321 個序列缺少 CV，分類沿用預測檔標籤。')
        if store is not None and dept is not None and 'XYZ_Fallback' in selected and selected.XYZ_Fallback.any():
            st.caption('此部門為低均值時序，依原程式回填 X，並非通過 CV 門檻的穩定需求判定。')
        if single_series:
            with st.expander('查詢單一門市／部門的逐週分位數'):
                render_weekly_detail(st,exported,models=models)
    used=bundle.get('audit',{}).get('config')
    if used and not bundle.get('prepared') and json.dumps(used,sort_keys=True)!=json.dumps(config.to_dict(),sort_keys=True):
        st.caption('目前圖表使用上次訓練參數；新設定須按「開始三模型訓練」才會更新結果。')


def render_export():
    if not selected.empty:
        st.download_button('下載所選門市／部門預測 CSV',exported.to_csv(index=False).encode('utf-8-sig'),
                           f'forecast_store-{store or "all"}_dept-{dept or "all"}.csv','text/csv')
        if not bundle.get('prepared'):
            st.download_button('下載完整結果與參數 JSON',json.dumps(bundle,ensure_ascii=False,allow_nan=False),
                               'walmart_result.json','application/json')
        st.dataframe(exported,hide_index=True,width='stretch')
    pending=bundle.get('pending_targets',[])
    if pending:st.info(f'已保留 {len(pending):,} 筆 test 待預測資料；圖表不包含這些資料的未來預測。')


def render_audit():
    st.write('多檔匯入 → 預處理 → 特徵分析 → XYZ → STL＋HW／LightGBM／LSTM → 共同樣本區間圖')
    if bundle.get('archive_result'):
        st.caption('壓縮檔提供 XYZ 分類、部分 CV、特徵重要性及三模型輸出；未附完整前處理、模型參數與訓練紀錄，不能由輸出反推其實際設定。')
    else:
        st.caption('XYZ 沿用全期間 CV 的 40／70 百分位。LightGBM 使用固定 19 欄；LSTM 使用 XGBoost 篩選清單。HW 為固定起點多步，其餘逐週使用已知歷史。')
    if bundle.get('importance'):st.dataframe(pd.DataFrame(bundle['importance']),hide_index=True)
    if bundle.get('archive_result'):
        st.caption('下表直接取自 Colab 壓縮檔，為整個測試期的原始評估；上方隨門市、部門調整的數值由逐筆預測重新計算。')
        st.dataframe(pd.DataFrame(bundle['published_evaluation']),hide_index=True,width='stretch')
    if bundle.get('audit'):st.json(bundle['audit'])
    else:st.info('尚未載入訓練稽核；已匯入 CSV 的結果不會被假定為目前參數所產生。')


def render_alpha():
    st.caption('alpha 為雙尾總機率，名目預測區間水準＝1−alpha。覆蓋率以逐筆門市／部門／週的實績落在上下界內的比例計算，套用上方門市、部門與日期篩選；不是加總圖帶的覆蓋率。')
    metrics=scope_metrics
    st.caption('MIS 同時考慮區間寬度與落在區間外的懲罰。非有限值不納入共同樣本；交叉端點按輸入原值計分，筆數列於表中。')
    if metrics.empty:st.info('尚無可評估的實績與預測區間。')
    else:
        st.dataframe(metrics,hide_index=True,width='stretch')
        st.download_button('下載目前覆蓋率 CSV',metrics.to_csv(index=False).encode('utf-8-sig'),'coverage.csv','text/csv')
    st.caption('自行匯入模式可在同一工作階段依序訓練四組 alpha；只比較資料指紋及其他參數相同的結果，使用各水準共同且有實績的樣本。')
    candidates=[b for (s,a),b in st.session_state.get('interval_runs',{}).items() if s==signature]
    compared=compare_runs(candidates,store,dept,display_dates)
    if not compared.empty and compared.alpha.nunique()>1:
        import plotly.express as px
        compared=compared.sort_values(['分群','模型','名目覆蓋率'])
        fig=px.line(compared,x='名目覆蓋率',y='實際覆蓋率',color='模型',facet_col='分群',markers=True,
                    hover_data=['alpha','平均區間寬度','樣本數'])
        for col in range(1,compared['分群'].nunique()+1):
            fig.add_shape(type='line',x0=.5,x1=1,y0=.5,y1=1,line={'dash':'dot','color':'gray'},row=1,col=col)
        fig.update_xaxes(tickformat='.0%');fig.update_yaxes(tickformat='.0%',range=[0,1.02])
        st.plotly_chart(fig,width='stretch')
        st.dataframe(compared,hide_index=True,width='stretch')
        st.download_button('下載 alpha 比較 CSV',compared.to_csv(index=False).encode('utf-8-sig'),'alpha_comparison.csv','text/csv')
    else:st.info('累積至少兩個相同資料與參數、不同 alpha 的結果後，會顯示覆蓋率比較圖。')
    if bundle.get('archive_result'):
        st.caption('壓縮檔僅有 alpha=0.2，未附完整訓練參數；切換其他 alpha 會使用本機既有結果，不能作為同批模型的跨 alpha 比較。')
    else:
        st.caption('名目水準不保證實際覆蓋率；請同時看區間寬度。HW 仍沿用最終 Notebook 的標準差倍率 2；調整 alpha 不等同重新校準。其他 alpha 沿用最終樹數上限，尚未重新最佳化。')


def decision_page():
    st.subheader('LightGBM 決策主頁')
    if not selected.empty:
        overall_metrics=scope_metrics
        if store is not None or dept is not None:
            overall_metrics=coverage_table(predictions[predictions.Date.isin(display_dates)])
        coverage_strip(st,frame_alpha(selected),overall_metrics,models=('LGBM',),scope='整體')
        score=(decision_scores[(decision_scores['分群']=='整體')&(decision_scores['模型']=='LGBM')]
               if not decision_scores.empty else decision_scores)
        if not score.empty:
            row=score.iloc[0]
            st.metric('LightGBM · MIS',f'${row.MIS:,.2f}' if pd.notna(row.MIS) else '—')
    tabs=st.tabs(['單一門市／部門預測' if single_series else 'LightGBM 區間總覽','XYZ 需求分析',
                  '資料與匯出','特徵與模型稽核','覆蓋率與 alpha 比較','庫存決策延伸'])
    with tabs[0]:forecast_chart(('LGBM',),'lightgbm_forecast')
    with tabs[1]:render_xyz(st,selected,training_past)
    with tabs[2]:render_export()
    with tabs[3]:render_audit()
    with tabs[4]:render_alpha()
    with tabs[5]:render_inventory_limit(st)


def comparison_page():
    st.subheader('三模型對比')
    st.caption('STL + HW、LightGBM、LSTM 使用相同門市、部門、alpha 與測試週範圍。')
    if not selected.empty:
        coverage_strip(st,frame_alpha(selected),scope_metrics)
    labels=['單一門市／部門三模型' if single_series else '12 圖三模型總覽','模型績效','模型選擇']
    if bundle.get('archive_result'):labels.append('Colab 原始輸出')
    tabs=st.tabs(labels)
    with tabs[0]:forecast_chart(('HW','LGBM','LSTM'),'comparison_forecast')
    with tabs[1]:render_performance(st,decision_scores)
    with tabs[2]:render_choice(st,decision_scores)
    if bundle.get('archive_result'):
        with tabs[3]:
            st.subheader('Colab 原始輸出')
            st.caption('以下表格與圖片取自兩個壓縮檔；內容是完整 52 週整體與 XYZ 結果，不隨上方門市／部門篩選變動。MIS 由逐筆實績及原始區間在互動圖中重新計算。')
            st.dataframe(pd.DataFrame(bundle['published_evaluation']),hide_index=True,width='stretch')
            st.dataframe(pd.DataFrame(bundle['representatives']),hide_index=True,width='stretch')
            for figure in bundle['source_figures']:
                st.image(str(COLAB_ARCHIVE / figure['file']),caption=figure['title'],width='stretch')


page=st.navigation([
    st.Page(decision_page,title='LightGBM 決策主頁',url_path='',default=True),
    st.Page(comparison_page,title='三模型對比',url_path='comparison'),
],position='top')
page.run()
