"""Visual language shared by the two Python/Streamlit decision interfaces."""
from html import escape

INK = '#183047'
MUTED = '#617487'
LINE = '#D8E2EA'
PAPER = '#FFFFFF'
CANVAS = '#F3F7FA'
MODEL_COLORS = {'HW': '#2868A8', 'LGBM': '#B87528', 'LSTM': '#087F79'}
HOLIDAY = '#C14D67'


STYLE = f"""<style>
html, body, [data-testid="stApp"] {{font-family:'Noto Sans TC','Microsoft JhengHei','PingFang TC',sans-serif; color:{INK}; font-variant-numeric:tabular-nums}}
[data-testid="stAppViewContainer"] {{background:{CANVAS}}}
.block-container {{max-width:1810px;padding-top:5rem;padding-bottom:1.2rem}}
[data-testid="stVerticalBlock"] {{gap:.32rem}}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{gap:.62rem}}
[data-testid="stSidebar"] {{background:#ECF2F6;border-right:1px solid {LINE}}}
[data-testid="stPlotlyChart"] {{background:{PAPER};border:1px solid #C5D6E2;border-radius:12px;padding:.55rem .65rem;box-shadow:0 8px 24px rgba(24,48,71,.07)}}
[data-baseweb="tab-list"] button {{font-size:.9rem;font-weight:600}}
[data-testid="stSelectbox"] label,[data-testid="stSlider"] label {{font-weight:600;color:{INK}}}
[data-testid="stSelectbox"] [data-baseweb="select"]>div {{background:{PAPER};border-color:#C7D5DF}}
[data-testid="stSelectbox"] [data-baseweb="select"]>div:focus-within {{box-shadow:0 0 0 2px #70A9C8}}
.forecast-heading {{border-left:4px solid #2868A8;padding:.08rem 0 .08rem .9rem;margin:.15rem 0 .6rem}}
.forecast-heading h1 {{font-size:1.85rem;line-height:1.2;letter-spacing:-.035em;margin:0;color:{INK};font-weight:750}}
.forecast-heading p {{color:{MUTED};font-size:.94rem;line-height:1.45;margin:.35rem 0 0}}
.forecast-strip {{display:flex;align-items:stretch;flex-wrap:wrap;background:{PAPER};border:1px solid {LINE};border-radius:7px;margin:.25rem 0 .45rem}}
.forecast-strip .metric {{min-width:145px;flex:1;padding:.52rem .8rem;border-left:1px solid {LINE}}}
.forecast-strip .metric:first-child {{border-left:0;flex:1.2}}
.forecast-strip .metric span {{display:block;color:{MUTED};font-size:.82rem;line-height:1.3}}
.forecast-strip .metric strong {{display:block;color:{INK};font-size:1.2rem;font-weight:700;line-height:1.45}}
.forecast-strip .metric strong b {{font-weight:700}}
.forecast-strip .metric small {{display:block;color:{MUTED};font-size:.78rem}}
.forecast-note {{font-size:.84rem;color:{MUTED};line-height:1.5;margin:.15rem 0 .45rem}}
@media(max-width:800px) {{.block-container {{padding:4.5rem .7rem 1rem}} .forecast-heading h1 {{font-size:1.25rem}} .forecast-strip .metric {{min-width:45%;border-top:1px solid {LINE}}} .forecast-strip .metric:nth-child(-n+2) {{border-top:0}}}}
@media(prefers-reduced-motion:reduce) {{*,*::before,*::after {{scroll-behavior:auto!important;transition-duration:.01ms!important;animation-duration:.01ms!important}}}}
</style>"""


def apply_theme(st):
    st.markdown(STYLE, unsafe_allow_html=True)


def heading(st, title, description):
    st.markdown(
        f'<div class="forecast-heading"><h1>{escape(title)}</h1>'
        f'<p>{escape(description)}</p></div>', unsafe_allow_html=True)


def coverage_strip(st, alpha, metrics, models=None):
    """Compact score ledger; only observation-level coverage is shown here."""
    if metrics.empty:
        return
    overall = metrics[metrics['分群'].eq('整體')]
    cells = [f'<div class="metric"><span>名目區間</span><strong>{1-alpha:.0%}</strong>'
             f'<small>P{alpha*50:g}–P{100-alpha*50:g} · alpha {alpha:g}</small></div>']
    for model, label in [('HW', 'STL + HW'), ('LGBM', 'LightGBM'), ('LSTM', 'LSTM')]:
        if models is not None and model not in models:
            continue
        row = overall[overall['模型'].eq(model)]
        if row.empty:
            continue
        rate = float(row.iloc[0]['實際覆蓋率'])
        cells.append(f'<div class="metric"><span>{escape(label)} · 實際覆蓋率</span>'
                     f'<strong style="color:{MODEL_COLORS[model]}">{rate:.1%}</strong>'
                     f'<small>逐筆門市／部門／週</small></div>')
    st.markdown('<div class="forecast-strip" role="group" aria-label="名目及實際覆蓋率">'
                + ''.join(cells) + '</div>', unsafe_allow_html=True)
