"""Band charts for the LightGBM decision page and three-model comparison."""
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from forecasting.data_io import MODELS
from forecasting.intervals import columns as interval_columns,frame_alpha,quantiles,coverage_table
from forecasting.theme import INK,MUTED,LINE,PAPER,MODEL_COLORS,HOLIDAY

GROUPS=['整體','X','Y','Z']
COLORS=MODEL_COLORS
BANDS={'HW':'rgba(40,104,168,.27)','LGBM':'rgba(184,117,40,.27)','LSTM':'rgba(8,127,121,.27)'}
OVERVIEW_Y_MAX=100_000_000
SERIES_Y_MAX=80_000


def filter_scope(frame,store=None,dept=None):
    if frame.empty:return frame
    return frame.loc[(frame.Store.eq(store) if store is not None else True)&
                     (frame.Dept.eq(dept) if dept is not None else True)].copy() if store is not None or dept is not None else frame.copy()


def training_history(frame,cutoff):
    """Show actuals from the fit period, excluding held-out test weeks."""
    if frame.empty:return frame
    return frame[pd.to_datetime(frame.Date)<pd.Timestamp(cutoff)].copy()


def weekly(frame,model):
    columns=interval_columns(model,frame_alpha(frame))
    groups=frame.groupby('Date',sort=True)
    result=groups[columns].sum(min_count=1)
    result['Weekly_Sales']=groups.Weekly_Sales.agg(lambda x:x.sum() if x.notna().all() else float('nan'))
    result['IsHoliday']=groups.IsHoliday.max()
    return result.reset_index()


def matrix(predictions,history=None,start=None,weeks=13,history_weeks=12,height=720,groups=None,models=None,metrics=None,overall_actuals=None):
    """Show selected model columns and scope rows on a common time window."""
    shown_groups=list(GROUPS if groups is None else groups)
    if not shown_groups or any(group not in GROUPS for group in shown_groups):
        raise ValueError('圖表分群必須為整體、X、Y 或 Z。')
    shown_models=list(MODELS if models is None else models)
    if not shown_models or len(set(shown_models))!=len(shown_models) or any(model not in MODELS for model in shown_models):
        raise ValueError('圖表模型必須為 HW、LGBM 或 LSTM，且不可重複。')
    model_count=len(shown_models)
    fig=make_subplots(rows=len(shown_groups),cols=model_count,shared_yaxes='rows',horizontal_spacing=.038,
        vertical_spacing=.14 if len(shown_groups)>1 else 0,column_titles=[MODELS[model] for model in shown_models])
    for title,model in zip(fig.layout.annotations,shown_models):
        title.update(yshift=43,font={'size':17,'color':COLORS[model],'family':'Noto Sans TC, Microsoft JhengHei, sans-serif'})
    frame=predictions.copy()
    alpha=frame_alpha(frame) if not frame.empty else .2
    lower,_,upper=quantiles(alpha)
    if not frame.empty:
        dates=sorted(frame.Date.unique());start=start or dates[0]
        target_dates=[d for d in dates if d>=start][:weeks]
        frame=frame[frame.Date.isin(target_dates)]
    scores=coverage_table(frame) if metrics is None else metrics
    for row,group in enumerate(shown_groups,1):
        axis_name='yaxis'+('' if row==1 else str((row-1)*model_count+1))
        domain=fig.layout[axis_name].domain
        fig.add_annotation(x=0,xshift=-14,y=sum(domain)/2,xref='paper',yref='paper',text=f'<b>{group}</b>',
                           xanchor='right',showarrow=False,bgcolor='#E5EDF3',borderpad=6,
                           font={'size':15,'color':INK})
        row_scores=scores[scores['分群'].eq(group)] if not scores.empty else scores
        valid_scores=row_scores.dropna(subset=['MIS']) if not row_scores.empty else row_scores
        best=valid_scores.loc[valid_scores.MIS.idxmin(),'模型'] if not valid_scores.empty else None
        for col,model in enumerate(shown_models,1):
            label=MODELS[model]
            sample=frame if group=='整體' or frame.empty else frame[frame.XYZ==group]
            axis=(row-1)*model_count+col;suffix='' if axis==1 else str(axis)
            score=scores[(scores['分群']==group)&(scores['模型']==model)] if not scores.empty else scores
            metric=score.iloc[0] if not score.empty else None
            text=(f'MIS ${metric["MIS"]:,.2f} · n={int(metric["MIS共同樣本數"]):,}'
                  if metric is not None and pd.notna(metric['MIS']) else 'MIS — 無法評估')
            if metric is not None:
                text+=f' · 覆蓋率 {metric["實際覆蓋率"]:.1%}'
            fig.add_annotation(x=0,y=1,yshift=27,xref=f'x{suffix} domain',yref=f'y{suffix} domain',
                xanchor='left',yanchor='bottom',text=text,showarrow=False,
                bgcolor=PAPER,bordercolor=COLORS[model] if model==best else LINE,
                borderwidth=1,borderpad=3,font={'size':12,'color':INK},
                hovertext='MIS 越低越好；按目前日期、門市、部門的三模型共同有效樣本逐筆平均。')
            color=COLORS[model]
            fig.add_annotation(x=0,y=1,yshift=5,xref=f'x{suffix} domain',yref=f'y{suffix} domain',
                xanchor='left',yanchor='bottom',showarrow=False,font={'size':11},
                text=(f'<span style="color:{INK}">━ 實際值</span>　'
                      f'<span style="color:{color}">● 預測 P50　┄ 區間 P{lower*100:g}–P{upper*100:g}</span>'),
                hovertext=f'實線：實際值；圓點彩線：P50 預測；虛線上下界與陰影：{1-alpha:.0%} 名目預測區間。')
            if sample.empty or f'P50_{model}' not in sample:
                # Plotly drops unused axes; an all-null trace keeps the empty panel visible.
                fig.add_trace(go.Scatter(x=[None],y=[None],showlegend=False,hoverinfo='skip'),row=row,col=col)
                fig.update_xaxes(showticklabels=False,row=row,col=col)
                fig.update_yaxes(showticklabels=False,row=row,col=col)
                fig.add_annotation(x=.5,y=.5,xref=f'x{suffix} domain',yref=f'y{suffix} domain',
                    text='等待資料' if predictions.empty else '此範圍無資料／模型',showarrow=False,font={'color':'#617487','size':13})
                continue
            data=weekly(sample,model);color=COLORS[model]
            common={'row':row,'col':col}
            fig.add_vrect(x0=data.Date.iloc[0],x1=data.Date.iloc[-1],
                fillcolor='#EAF3F8',opacity=.5,line_width=0,layer='below',**common)
            for q in [lower,upper]:
                qname=f'P{q*100:g}'
                bound='下界' if q==lower else '上界'
                fig.add_trace(go.Scatter(x=data.Date,y=data[f'{qname}_{model}'],mode='lines',line={'width':1.1,'dash':'dot','color':color},
                    fill='tonexty' if q==upper else None,fillcolor=BANDS[model],
                    name=f'{label} 區間{bound} {qname}',showlegend=False,hovertemplate=f'%{{x}}<br>區間{bound} {qname} $%{{y:,.2f}}<extra></extra>'),**common)
            fig.add_trace(go.Scatter(x=data.Date,y=data[f'P50_{model}'],mode='lines+markers',line={'color':color,'width':2.3},marker={'size':4},
                name=label+' 預測值 P50',showlegend=False,hovertemplate='%{x}<br>預測值 P50 $%{y:,.2f}<extra></extra>'),**common)
            actual=data[['Date','Weekly_Sales']]
            if history is not None and not history.empty:
                past=history[(history.Date<start)&(history.XYZ.eq(group) if group!='整體' else True)]
                if not past.empty:
                    past=past.groupby('Date').Weekly_Sales.agg(lambda x:x.sum() if x.notna().all() else float('nan')).tail(history_weeks).reset_index()
                    actual=pd.concat([past,actual])
            if group=='整體' and overall_actuals is not None:
                totals=overall_actuals.groupby('Date').Weekly_Sales.sum(min_count=1)
                actual=actual.copy()
                actual['Weekly_Sales']=actual.Date.map(totals).fillna(actual.Weekly_Sales)
            fig.add_trace(go.Scatter(x=actual.Date,y=actual.Weekly_Sales,mode='lines',connectgaps=False,line={'color':INK,'width':1.9},name='實績',showlegend=False,
                hovertemplate='%{x}<br>實際值 $%{y:,.2f}<extra></extra>'),**common)
            holidays=data[data.IsHoliday.astype(bool)]
            fig.add_trace(go.Scatter(x=holidays.Date,y=holidays[f'P50_{model}'],mode='markers',marker={'color':HOLIDAY,'size':7,'symbol':'diamond'},name='節慶',showlegend=False,
                hovertemplate='%{x}<br>節慶週 P50 %{y:,.2f}<extra></extra>'),**common)
            fig.add_vline(x=data.Date.iloc[0],line_dash='dot',line_color='#7891A3',line_width=1,**common)
    fig.update_layout(height=max(height,260 if len(shown_groups)==1 else 640),margin={'l':76,'r':12,'t':78,'b':18},paper_bgcolor=PAPER,plot_bgcolor=PAPER,
        hovermode='x unified',font={'family':'Noto Sans TC, Microsoft JhengHei, sans-serif','size':12,'color':INK},
        hoverlabel={'bgcolor':PAPER,'font_size':13,'font_color':INK},uirevision='matrix')
    fig.update_xaxes(type='date',tickformat='%y/%m',nticks=3,showgrid=False,tickfont={'size':11,'color':MUTED})
    fig.update_yaxes(nticks=3,tickformat='~s',gridcolor=LINE,zeroline=False,tickfont={'size':11,'color':MUTED})
    if len(shown_groups)>1:
        fig.update_yaxes(range=[0,OVERVIEW_Y_MAX],tickmode='array',
            tickvals=[0,50_000_000,OVERVIEW_Y_MAX],ticktext=['0','50M','100M'])
    else:
        fig.update_yaxes(range=[0,SERIES_Y_MAX],tickmode='array',
            tickvals=[0,40_000,SERIES_Y_MAX],ticktext=['0','40K','80K'])
    return fig
