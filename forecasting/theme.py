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
:root {{--forecast-ink:{INK};--forecast-muted:{MUTED};--forecast-line:{LINE};--forecast-accent:#B87528;--forecast-ring:#D69B54}}
html, body, [data-testid="stApp"] {{font-family:'Noto Sans TC','Microsoft JhengHei','PingFang TC',sans-serif;color:{INK};font-variant-numeric:tabular-nums}}
[data-testid="stAppViewContainer"] {{background:radial-gradient(circle at 90% 0%,#FBEFD9 0,transparent 27rem),linear-gradient(180deg,#F6F9FC 0%,#EDF3F7 100%)}}
.block-container {{max-width:1680px;padding-top:5.2rem;padding-bottom:2rem}}
[data-testid="stVerticalBlock"] {{gap:.44rem}}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{gap:.62rem}}
[data-testid="stSidebar"] {{background:#F8FAFC;border-right:1px solid {LINE}}}
[data-testid="stPlotlyChart"] {{background:{PAPER};border:1px solid #CBD8E2;border-radius:18px;padding:.8rem;box-shadow:0 14px 36px rgba(24,48,71,.07)}}
[data-testid="stMetric"] {{height:100%;background:linear-gradient(100deg,{PAPER} 0%,#FFFBF4 100%);border:1px solid {LINE};border-left:4px solid #B87528;border-radius:14px;padding:.85rem 1rem;box-shadow:0 5px 18px rgba(24,48,71,.04);transition:transform .18s ease,box-shadow .18s ease}}
[data-testid="stMetric"]:hover {{transform:translateY(-2px);box-shadow:0 12px 28px rgba(24,48,71,.1)}}
[data-testid="stMetricLabel"] {{color:{MUTED};font-weight:650}}
[data-testid="stMetricValue"] {{font-size:1.38rem;color:{INK};font-weight:750;letter-spacing:-.035em}}
[data-baseweb="tab-list"] {{gap:.35rem;border-bottom:1px solid {LINE};padding-bottom:.15rem}}
[data-baseweb="tab-list"] button {{font-size:.88rem;font-weight:650;border-radius:9px 9px 0 0;transition:background .18s ease,color .18s ease}}
[data-baseweb="tab-list"] button:hover {{background:#EAF1F6}}
[data-baseweb="tab-list"] button[aria-selected="true"] {{color:#9C5E15;background:#FFF7EA}}
[data-testid="stSelectbox"] label,[data-testid="stSlider"] label,[data-testid="stRadio"] label {{font-weight:650;color:{INK}}}
[data-testid="stSelectbox"] [data-baseweb="select"]>div {{background:{PAPER};border-color:#C7D5DF;border-radius:10px}}
[data-testid="stSelectbox"] [data-baseweb="select"]>div:focus-within {{box-shadow:0 0 0 2px var(--forecast-ring)}}
[data-testid="stButton"] button,[data-testid="stDownloadButton"] button {{border-radius:10px;font-weight:650;transition:transform .18s ease,box-shadow .18s ease}}
[data-testid="stButton"] button:hover,[data-testid="stDownloadButton"] button:hover {{transform:translateY(-1px);box-shadow:0 6px 16px rgba(24,48,71,.12)}}
[data-testid="stDataFrame"],[data-testid="stExpander"] {{border-radius:12px;overflow:hidden}}
.forecast-heading {{position:relative;isolation:isolate;overflow:hidden;background:linear-gradient(115deg,#122C42 0%,#1B4660 68%,#315C69 100%);border:1px solid #214D62;border-radius:19px;padding:1.25rem 1.55rem;margin:.3rem 0 1rem;box-shadow:0 16px 38px rgba(18,44,66,.16);animation:forecast-rise .55s ease both}}
.forecast-heading::before {{content:"";position:absolute;z-index:-1;inset:-90% -15% auto auto;width:31rem;height:31rem;border-radius:50%;background:radial-gradient(circle,rgba(255,194,103,.25),rgba(255,194,103,0) 68%);animation:forecast-glow 8s ease-in-out infinite alternate}}
.forecast-heading::after {{content:"";position:absolute;z-index:-1;inset:0;background-image:linear-gradient(rgba(255,255,255,.035) 1px,transparent 1px),linear-gradient(90deg,rgba(255,255,255,.035) 1px,transparent 1px);background-size:26px 26px;mask-image:linear-gradient(90deg,transparent 35%,#000 100%)}}
.forecast-eyebrow {{display:inline-flex;align-items:center;gap:.5rem;color:#FFD49B;font-size:.7rem;font-weight:750;letter-spacing:.15em;text-transform:uppercase;margin-bottom:.55rem}}
.forecast-eyebrow::before {{content:"";width:.45rem;height:.45rem;border-radius:50%;background:#F5B95C;box-shadow:0 0 0 4px rgba(245,185,92,.16)}}
.forecast-heading h1 {{position:relative;font-size:2rem;line-height:1.18;letter-spacing:-.04em;margin:0;color:#FFF;font-weight:780}}
.forecast-heading p {{position:relative;color:#D5E4EB;font-size:.96rem;line-height:1.55;margin:.55rem 0 0}}
.forecast-strip {{display:flex;align-items:stretch;flex-wrap:wrap;background:{PAPER};border:1px solid {LINE};border-radius:14px;margin:.35rem 0 .7rem;box-shadow:0 6px 24px rgba(24,48,71,.045)}}
.forecast-strip .metric {{min-width:180px;flex:1;padding:.75rem 1rem;border-left:1px solid {LINE}}}
.forecast-strip .metric:first-child {{border-left:0;flex:1.15}}
.forecast-strip .metric span {{display:block;color:{MUTED};font-size:.8rem;line-height:1.3;font-weight:600}}
.forecast-strip .metric strong {{display:block;color:{INK};font-size:1.27rem;font-weight:750;line-height:1.5;letter-spacing:-.025em}}
.forecast-strip .metric small {{display:block;color:{MUTED};font-size:.76rem}}
.forecast-note {{font-size:.84rem;color:{MUTED};line-height:1.5;margin:.15rem 0 .45rem}}
@keyframes forecast-rise {{from {{opacity:0;transform:translateY(10px)}}to {{opacity:1;transform:translateY(0)}}}}
@keyframes forecast-glow {{from {{transform:translate(-10px,-8px);opacity:.7}}to {{transform:translate(18px,10px);opacity:1}}}}
@media(max-width:800px) {{.block-container {{padding:4.8rem .7rem 1rem}} .forecast-heading {{padding:1rem 1.1rem}} .forecast-heading h1 {{font-size:1.45rem}} .forecast-strip .metric {{min-width:45%;border-top:1px solid {LINE}}} .forecast-strip .metric:nth-child(-n+2) {{border-top:0}}}}
@media(prefers-reduced-motion:reduce) {{*,*::before,*::after {{scroll-behavior:auto!important;transition-duration:.01ms!important;animation-duration:.01ms!important}}}}
</style>"""


def apply_theme(st):
    st.markdown(STYLE, unsafe_allow_html=True)


def heading(st, title, description):
    st.markdown(
        f'<div class="forecast-heading"><span class="forecast-eyebrow">Walmart · Forecast Intelligence</span><h1>{escape(title)}</h1>'
        f'<p>{escape(description)}</p></div>', unsafe_allow_html=True)


COVERAGE_SCOPE = True

def coverage_strip(st, alpha, metrics, models=None, scope="目前範圍"):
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
        cells.append(f'<div class="metric"><span>{escape(label)} · {scope}實際覆蓋率</span>'
                     f'<strong style="color:{MODEL_COLORS[model]}">{rate:.1%}</strong>'
                     f'<small>逐筆門市／部門／週</small></div>')
    st.markdown('<div class="forecast-strip" role="group" aria-label="名目及實際覆蓋率">'
                + ''.join(cells) + '</div>', unsafe_allow_html=True)
