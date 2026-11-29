"""One 4×3 figure keeps all 12 panels visible, with a common time window and row scale."""
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from forecasting.data_io import MODELS
from forecasting.intervals import columns as interval_columns,frame_alpha,quantiles,label

GROUPS=['整體','X','Y','Z']
COLORS={'HW':'#3977cb','LGBM':'#ce8a20','LSTM':'#169786'}


def filter_scope(frame,store=None,dept=None):
    if frame.empty:return frame
    return frame.loc[(frame.Store.eq(store) if store is not None else True)&
                     (frame.Dept.eq(dept) if dept is not None else True)].copy() if store is not None or dept is not None else frame.copy()


def weekly(frame,model):
    columns=interval_columns(model,frame_alpha(frame))
    groups=frame.groupby('Date',sort=True)
    result=groups[columns].sum(min_count=1)
    result['Weekly_Sales']=groups.Weekly_Sales.agg(lambda x:x.sum() if x.notna().all() else float('nan'))
    result['IsHoliday']=groups.IsHoliday.max()
    return result.reset_index()


def matrix(predictions,history=None,start=None,weeks=13,history_weeks=12,height=560):
    fig=make_subplots(rows=4,cols=3,shared_yaxes='rows',horizontal_spacing=.045,
        vertical_spacing=.065,column_titles=list(MODELS.values()))
    frame=predictions.copy()
    alpha=frame_alpha(frame) if not frame.empty else .2
    lower,_,upper=quantiles(alpha)
    if not frame.empty:
        dates=sorted(frame.Date.unique());start=start or dates[0]
        target_dates=[d for d in dates if d>=start][:weeks]
        frame=frame[frame.Date.isin(target_dates)]
    for row,group in enumerate(GROUPS,1):
        axis_name='yaxis'+('' if row==1 else str((row-1)*3+1))
        domain=fig.layout[axis_name].domain
        fig.add_annotation(x=0,xshift=-20,y=sum(domain)/2,xref='paper',yref='paper',text=group,
                           xanchor='right',showarrow=False,font={'size':14,'color':'#24415d'})
        for col,(model,label) in enumerate(MODELS.items(),1):
            sample=frame if group=='整體' or frame.empty else frame[frame.XYZ==group]
            axis=(row-1)*3+col;suffix='' if axis==1 else str(axis)
            if sample.empty or f'P50_{model}' not in sample:
                # Plotly drops unused axes; an all-null trace keeps the empty panel visible.
                fig.add_trace(go.Scatter(x=[None],y=[None],showlegend=False,hoverinfo='skip'),row=row,col=col)
                fig.update_xaxes(showticklabels=False,row=row,col=col)
                fig.update_yaxes(showticklabels=False,row=row,col=col)
                fig.add_annotation(x=.5,y=.5,xref=f'x{suffix} domain',yref=f'y{suffix} domain',
                    text='等待資料' if predictions.empty else '此範圍無資料／模型',showarrow=False,font={'color':'#93a4b7','size':11})
                continue
            data=weekly(sample,model);color=COLORS[model]
            common={'row':row,'col':col}
            for q in [lower,upper]:
                qname=f'P{q*100:g}'
                fig.add_trace(go.Scatter(x=data.Date,y=data[f'{qname}_{model}'],mode='lines',line={'width':0},
                    fill='tonexty' if q==upper else None,fillcolor={'HW':'rgba(57,119,203,.20)','LGBM':'rgba(206,138,32,.20)','LSTM':'rgba(22,151,134,.20)'}[model],
                    name=f'{label} {qname}',showlegend=False,hovertemplate=f'%{{x}}<br>{qname} %{{y:,.2f}}<extra></extra>'),**common)
            fig.add_trace(go.Scatter(x=data.Date,y=data[f'P50_{model}'],mode='lines+markers',line={'color':color,'width':1.6},marker={'size':3},
                name=label+' P50',showlegend=False,hovertemplate='%{x}<br>P50 %{y:,.2f}<extra></extra>'),**common)
            actual=data[['Date','Weekly_Sales']]
            if history is not None and not history.empty:
                past=history[(history.Date<start)&(history.XYZ.eq(group) if group!='整體' else True)]
                if not past.empty:
                    past=past.groupby('Date').Weekly_Sales.agg(lambda x:x.sum() if x.notna().all() else float('nan')).tail(history_weeks).reset_index()
                    actual=pd.concat([past,actual])
            fig.add_trace(go.Scatter(x=actual.Date,y=actual.Weekly_Sales,mode='lines',connectgaps=False,line={'color':'#334155','width':1.3},name='實績',showlegend=False,
                hovertemplate='%{x}<br>實績 %{y:,.2f}<extra></extra>'),**common)
            holidays=data[data.IsHoliday.astype(bool)]
            fig.add_trace(go.Scatter(x=holidays.Date,y=holidays[f'P50_{model}'],mode='markers',marker={'color':'#d5486a','size':5,'symbol':'diamond'},name='節慶',showlegend=False,
                hovertemplate='%{x}<br>節慶週 P50 %{y:,.2f}<extra></extra>'),**common)
            fig.add_vline(x=data.Date.iloc[0],line_dash='dot',line_color='#90a3b8',line_width=1,**common)
    fig.update_layout(height=height,margin={'l':65,'r':16,'t':38,'b':20},paper_bgcolor='white',plot_bgcolor='#f7f9fc',
        hovermode='x unified',font={'family':'Arial, sans-serif','size':10},uirevision='matrix')
    fig.update_xaxes(type='date',tickformat='%m/%d',nticks=4,showgrid=False,tickfont={'size':9})
    fig.update_yaxes(nticks=3,tickformat='~s',gridcolor='#e4eaf2',zeroline=False,tickfont={'size':9})
    return fig
