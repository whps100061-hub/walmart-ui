"""Streamlit parameter forms; values are applied only by submitting the form."""
from datetime import date
from dataclasses import replace
import streamlit as st
from forecasting.config import TrainingConfig,HWConfig,LGBMConfig,LSTMConfig,normalize_config


def parameter_form():
    current=normalize_config(st.session_state.get('training_config'))
    if st.sidebar.button('套用快速試跑參數'):
        current=replace(current,lgbm=replace(current.lgbm,grid_search=False,n_estimators=100),
                        lstm=replace(current.lstm,hidden_size=32,num_layers=1,epochs=3,batch_size=256))
        st.sidebar.info('已改為快速試跑：LSTM 32 單元／1 層／3 輪、LightGBM 各 100 棵。按開始訓練執行；結果不代表最終專題設定。')
    st.sidebar.caption('最終 LSTM 512 單元 × 2 層 × 20 輪在 CPU 上可能需數小時。快速試跑會降低模型規模；正式結果請恢復最終設定。')
    if st.sidebar.button('恢復最終模型參數'):
        current=replace(TrainingConfig(),cutoff=current.cutoff,alpha=current.alpha)
    st.session_state.training_config=current
    with st.sidebar.form('model_parameters'):
        st.subheader('模型參數')
        cutoff=st.date_input('訓練／回測切分日',value=date.fromisoformat(current.cutoff))
        alpha=st.number_input('alpha（雙尾總機率）',.01,.50,current.alpha,step=.01,format='%.2f')
        st.caption(f'名目預測區間：{1-alpha:.0%}；分位數 {alpha/2:.3f}／0.500／{1-alpha/2:.3f}。更改後須重訓。')
        with st.expander('STL + HW',expanded=False):
            period=st.number_input('季節週期（週）',2,104,current.hw.period)
            seasonal=st.number_input('STL 平滑視窗（奇數）',7,51,current.hw.seasonal,step=2)
            stl_trend=st.number_input('STL 趨勢視窗（大於週期的奇數）',3,301,current.hw.stl_trend,step=2)
            trend=st.selectbox('去季節化後 HW 趨勢',['無','add'],index=0 if current.hw.trend is None else 1)
            interval_scale=st.number_input('HW 區間標準差倍率',.1,10.,current.hw.interval_scale,step=.1)
            damped=st.checkbox('阻尼趨勢',current.hw.damped)
            st.caption('主模型趨勢為「無」時不使用阻尼；短序列的趨勢備援仍使用此設定。')
            moving=st.number_input('短時序移動均值視窗',1,52,current.hw.moving_window)
        with st.expander('LightGBM',expanded=False):
            grid=st.checkbox('沿用原網格搜尋',current.lgbm.grid_search)
            st.caption('啟用搜尋時，葉數／深度／最小樣本由網格選定；手動值僅於關閉搜尋時生效。')
            trees=current.lgbm.quantile_estimators if current.lgbm.n_estimators is None else (current.lgbm.n_estimators,)*3
            quantile_trees=tuple(st.number_input(f'{name} 最大樹數',1,10000,n) for name,n in zip(['下界','中位數','上界'],trees))
            rate=st.number_input('LightGBM 學習率',.001,1.,current.lgbm.learning_rate,step=.005,format='%.3f')
            leaves=st.number_input('葉節點數（手動）',2,256,current.lgbm.num_leaves)
            depth=st.number_input('最大深度（-1 不限；手動）',-1,32,current.lgbm.max_depth)
            samples=st.number_input('最小葉樣本（手動）',1,1000,current.lgbm.min_child_samples)
            stopping=st.number_input('Early stopping 輪數（0＝停用）',0,1000,current.lgbm.stopping_rounds)
            delta=st.number_input('最小改善幅度',0.,100.,current.lgbm.min_delta,step=.1)
        with st.expander('LSTM',expanded=False):
            lookback=st.number_input('LSTM 歷史視窗（週）',2,104,current.lstm.lookback)
            hidden=st.number_input('隱藏單元數',8,1024,current.lstm.hidden_size,step=8)
            layers=st.number_input('LSTM 層數',1,4,current.lstm.num_layers)
            head=st.number_input('輸出頭隱藏單元',1,256,current.lstm.head_size)
            epochs=st.number_input('訓練 epochs',1,200,current.lstm.epochs)
            batch=st.selectbox('Batch size',[32,64,128,256,512,1024],index=[32,64,128,256,512,1024].index(current.lstm.batch_size))
            lr=st.number_input('LSTM 學習率',.0001,.1,current.lstm.learning_rate,step=.0001,format='%.4f')
        submitted=st.form_submit_button('套用參數',width='stretch')
    if submitted:
        updated=TrainingConfig(str(cutoff),HWConfig(period,seasonal,damped,moving,stl_trend,None if trend=='無' else 'add',interval_scale),
            LGBMConfig(grid,None,rate,leaves,depth,samples,stopping,delta,quantile_trees),
            LSTMConfig(lookback,hidden,epochs,batch,lr,layers,head),alpha)
        try:
            updated.validate();st.session_state.training_config=updated
            st.sidebar.success('參數已套用；按「開始訓練」產生新結果。')
        except ValueError as error:st.sidebar.error(str(error))
    return st.session_state.get('training_config',current)
