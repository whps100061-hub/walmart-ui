"""Shared read-only Streamlit decision views for the full and public apps."""
import pandas as pd
import plotly.graph_objects as go

from forecasting.decision import GOALS, model_choice, xyz_catalog
from forecasting.data_io import MODELS
from forecasting.intervals import columns, frame_alpha
from forecasting.theme import INK, LINE, MODEL_COLORS, PAPER


def _chart_style(fig, height=300):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=28, b=30),
                      paper_bgcolor=PAPER, plot_bgcolor=PAPER,
                      font=dict(family='Noto Sans TC, Microsoft JhengHei, sans-serif',
                                size=12, color=INK), showlegend=False)
    fig.update_yaxes(gridcolor=LINE, zeroline=False)
    fig.update_xaxes(showgrid=False)
    return fig


def render_xyz(st, predictions, history=None):
    st.subheader('XYZ 需求特性')
    st.caption('分類沿用原專題結果；占比以不同門市／部門需求序列計算，避免把 52 個回測週重複當成 52 個部門。')
    catalog = xyz_catalog(predictions, history)
    if catalog.empty:
        st.info('目前沒有可查詢的門市、部門與 XYZ 分類。')
        return catalog
    counts = catalog.XYZ.value_counts().reindex(['X', 'Y', 'Z'], fill_value=0)
    fig = go.Figure(go.Bar(x=counts.index.tolist(), y=counts.tolist(),
                           marker_color=['#2868A8', '#B87528', '#C14D67'],
                           text=[f'{n:,} · {n / len(catalog):.1%}' for n in counts],
                           textposition='outside', hovertemplate='%{x} 類<br>%{y:,} 個門市／部門<extra></extra>'))
    fig.update_yaxes(title='門市／部門序列數', rangemode='tozero')
    st.plotly_chart(_chart_style(fig), width='stretch', key='xyz_series_chart')
    if 'CV' not in catalog:
        st.caption('本次結果未附原流程 CV，僅顯示原專題已發布的 XYZ 分類；不以回測週重新分群。')
    st.dataframe(catalog.rename(columns={'Store': '門市', 'Dept': '部門', 'XYZ': '需求類別', 'CV': '原流程 CV'}),
                 hide_index=True, width='stretch')
    return catalog


def render_performance(st, scores):
    st.subheader('模型績效比較')
    st.caption('MAE／MAPE 由所選回測週的實績與 P50 直接計算；三模型使用相同且有限的逐筆樣本。MAPE 排除實績為零的觀測，並單列樣本數。')
    if scores.empty:
        st.info('需要同一批回測資料的 Weekly_Sales 及三模型完整分位數，才能計算真實 MAE、MAPE、Coverage 與 MIS。')
        return scores
    group = st.selectbox('比較範圍', scores['分群'].drop_duplicates().tolist(), key='performance_group')
    rows = scores[scores['分群'].eq(group)].copy()
    left, right = st.columns(2)
    with left:
        fig = go.Figure(go.Bar(x=rows['模型名稱'], y=rows.MAE,
                               marker_color=[MODEL_COLORS[m] for m in rows['模型']],
                               hovertemplate='%{x}<br>MAE $%{y:,.2f}<extra></extra>'))
        fig.update_layout(title='P50 平均絕對誤差 · 越低越好')
        fig.update_yaxes(title='MAE（美元）')
        st.plotly_chart(_chart_style(fig), width='stretch', key='performance_mae')
    with right:
        fig = go.Figure(go.Bar(x=rows['模型名稱'], y=rows.MAPE * 100,
                               marker_color=[MODEL_COLORS[m] for m in rows['模型']],
                               hovertemplate='%{x}<br>MAPE %{y:.1f}%<extra></extra>'))
        fig.update_layout(title='P50 平均絕對百分比誤差 · 越低越好')
        fig.update_yaxes(title='MAPE（%）')
        st.plotly_chart(_chart_style(fig), width='stretch', key='performance_mape')
    display = rows[['模型名稱', 'MAE', 'MAPE', 'MAPE樣本數', '名目覆蓋率', '實際覆蓋率',
                    'MIS', '平均區間寬度', '共同樣本數', '交叉區間筆數']].copy()
    display['MAE'] = display.MAE.round(2)
    display['MAPE'] = (display.MAPE * 100).round(2)
    display['名目覆蓋率'] = (display['名目覆蓋率'] * 100).round(2)
    display['實際覆蓋率'] = (display['實際覆蓋率'] * 100).round(2)
    display['MIS'] = display.MIS.round(2)
    display['平均區間寬度'] = display['平均區間寬度'].round(2)
    st.dataframe(display.rename(columns={'模型名稱': '模型', 'MAPE': 'MAPE (%)',
                                          '名目覆蓋率': '名目覆蓋率 (%)',
                                          '實際覆蓋率': '實際覆蓋率 (%)'}),
                 hide_index=True, width='stretch')
    threshold = st.slider('低覆蓋率提醒門檻（低於名目水準的百分點）', 1, 30, 5,
                          key='coverage_alert_pp')
    alerts = rows[rows['實際覆蓋率'] < rows['名目覆蓋率'] - threshold / 100]
    if not alerts.empty:
        names = '、'.join(f'{row["模型名稱"]} {row["實際覆蓋率"]:.1%}'
                         for _, row in alerts.iterrows())
        st.warning(f'{group}：{names}，低於名目水準超過 {threshold} 個百分點。')
    st.caption('Coverage 應與名目水準比較；MIS 在相同 alpha 與樣本下越低越好。MAPE 遇接近零的實績仍可能失真。交叉端點沿用來源值計分。')
    st.download_button('下載目前範圍績效 CSV', scores.to_csv(index=False).encode('utf-8-sig'),
                       'model_performance.csv', 'text/csv', key='performance_csv')
    return scores


def render_choice(st, scores):
    st.subheader('依管理目標選擇模型')
    if scores.empty:
        st.info('尚無三模型共同回測實績，暫不提供模型建議。')
        return
    groups = scores['分群'].drop_duplicates().tolist()
    group, goal = st.columns(2)
    with group:
        chosen_group = st.selectbox('需求範圍', groups, key='choice_group')
    with goal:
        chosen_goal = st.selectbox('決策重點', list(GOALS), key='choice_goal')
    ranked = model_choice(scores, chosen_group, chosen_goal)
    if ranked.empty:
        st.info('所選範圍缺少可計算的指標，無法提出模型選擇。')
        return
    metric, rule = GOALS[chosen_goal]
    winner = ranked.iloc[0]
    st.metric('目前範圍較具優勢的模型', winner['模型名稱'])
    st.caption(f'依據：{metric} {rule}。使用 {winner["共同樣本數"]:,} 筆共同回測樣本；此為統計績效比較，非庫存成本最佳化。')
    columns = list(dict.fromkeys(['順位', '模型名稱', metric, '實際覆蓋率', 'MIS',
                                  '共同樣本數', '交叉區間筆數']))
    details = ranked[columns].copy()
    details['實際覆蓋率'] = details['實際覆蓋率'].map(lambda value: f'{value:.1%}')
    if metric == 'MAPE':
        details[metric] = details[metric].map(lambda value: f'{value:.1%}')
    elif metric == '覆蓋率絕對差距':
        details[metric] = details[metric].map(lambda value: f'{value * 100:.1f} 個百分點')
    else:
        details[metric] = details[metric].map(lambda value: f'{value:,.2f}')
    if metric != 'MIS':
        details['MIS'] = details['MIS'].map(lambda value: f'{value:,.2f}')
    st.dataframe(details.rename(columns={'模型名稱': '模型'}), hide_index=True, width='stretch')
    if ranked['交叉區間筆數'].gt(0).any():
        st.warning('部分模型出現下界高於上界的區間；上表保留來源結果，解讀區間與 MIS 時請留意。')
    if metric == '覆蓋率絕對差距':
        st.caption(f'名目覆蓋率為 {1 - float(winner["alpha"]):.0%}；依實際覆蓋率與名目水準的絕對差距排序，並非單純選最高覆蓋率。')


def render_inventory_limit(st):
    st.subheader('庫存決策延伸')
    st.info('目前預測目標為門市／部門週銷售金額。現有結果不足以計算 SKU 訂購件數，因此不產生模擬補貨量。')
    st.write('若日後要建立補貨決策，需另提供 SKU 銷量與價格、現有及在途庫存、欠貨、補貨前置時間與檢查週期。')
    st.caption('P90 是週需求分位數，不等於安全庫存；多週 P90 也不能直接相加當作保護期間的 P90。')


def render_weekly_detail(st, frame, models=None):
    """A real observation-level reading of the bands for one Store/Dept."""
    if frame.empty or frame[['Store', 'Dept']].drop_duplicates().shape[0] != 1:
        return
    alpha = frame_alpha(frame)
    week = st.selectbox('查詢單週預測', sorted(frame.Date.unique()), key='detail_week')
    row = frame[frame.Date.eq(week)].iloc[0]
    records = []
    low_q, _, high_q = int(alpha * 50), 50, int(100 - alpha * 50)
    for model in (MODELS if models is None else models):
        name = MODELS[model]
        low, mid, high = columns(model, alpha)
        if not {low, mid, high} <= set(row.index):
            continue
        actual = row.get('Weekly_Sales')
        breach = ('無法判定' if pd.isna(actual) or pd.isna(row[low]) or pd.isna(row[high])
                  else '高於上界' if actual > row[high]
                  else '低於下界' if actual < row[low] else '區間內')
        records.append({'模型': name, f'P{low_q} 下界': row[low], 'P50 中位數': row[mid],
                        f'P{high_q} 上界': row[high], '實績': actual, '實績位置': breach})
    if records:
        st.dataframe(records, hide_index=True, width='stretch')
        st.caption('這是歷史回測週的單一門市／部門實績對照；尚未發生的週期不會有實績或越界判定。')
