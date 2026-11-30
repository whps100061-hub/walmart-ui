"""Notebook cells 26–27; manual mode uses supplied parameters without a grid override."""
import lightgbm as lgb
import pandas as pd
from sklearn.model_selection import ParameterGrid
from sklearn.metrics import mean_pinball_loss
from forecasting.features import FINAL_FEATURES
from forecasting.intervals import quantiles,label


def train(frame,cutoff,config,alpha=.2,progress=lambda message:None):
    history=frame[frame.Date<cutoff]
    target=frame[frame.Date>=cutoff]
    x=history[FINAL_FEATURES].fillna(0);y=history.Weekly_Sales
    val_size=int(len(x)*.2)
    if val_size<1 or len(x)-val_size<2:
        raise ValueError('LightGBM 訓練或驗證樣本不足。')
    base=dict(boosting_type='gbdt',max_depth=config.max_depth,num_leaves=config.num_leaves,
        learning_rate=config.learning_rate,subsample=.8,colsample_bytree=.8,
        min_child_samples=config.min_child_samples,reg_alpha=.1,reg_lambda=.1,
        random_state=42,n_jobs=4,verbose=-1)
    grid=list(ParameterGrid(dict(num_leaves=[15,31,63],max_depth=[6,-1],min_child_samples=[20,100],colsample_bytree=[.8,1.])))
    split=history.Date < cutoff-pd.Timedelta(weeks=13)
    if config.grid_search and (not split.any() or split.all()):
        raise ValueError('網格搜尋需要切分日前最後 13 週驗證資料與更早的訓練資料。')
    result=target[['Store','Dept','Date']].copy();audit={}
    for index,q in enumerate(quantiles(alpha)):
        progress(f'LightGBM {label(q)}：開始訓練'+('（含 24 組搜尋）' if config.grid_search else ''))
        selected={};best_loss=float('inf')
        if config.grid_search:
            for trial_index,candidate in enumerate(grid,1):
                progress(f'LightGBM {label(q)} 搜尋 {trial_index}/{len(grid)}')
                trial=lgb.LGBMRegressor(**{**base,**candidate,'learning_rate':.1,'n_estimators':2000},objective='quantile',alpha=q)
                trial.fit(x.loc[split],y.loc[split],eval_set=[(x.loc[~split],y.loc[~split])],callbacks=[lgb.early_stopping(50,verbose=False)])
                loss=mean_pinball_loss(y.loc[~split],trial.predict(x.loc[~split]),alpha=q)
                if loss<best_loss:best_loss,selected=loss,candidate
        trees=config.n_estimators if config.n_estimators is not None else config.quantile_estimators[index]
        params={**base,**selected,'n_estimators':trees,'objective':'quantile','alpha':q}
        model=lgb.LGBMRegressor(**params)
        callbacks=([lgb.early_stopping(config.stopping_rounds,min_delta=config.min_delta,verbose=False)]
                   if config.stopping_rounds > 0 else [])
        def report_iteration(env):
            if env.iteration==0 or (env.iteration+1)%50==0 or env.iteration+1==trees:
                progress(f'LightGBM {label(q)} 迭代 {env.iteration+1}/{trees}')
        callbacks.append(report_iteration)
        model.fit(x.iloc[:-val_size],y.iloc[:-val_size],eval_set=[(x.iloc[-val_size:],y.iloc[-val_size:])],
            callbacks=callbacks)
        result[f'{label(q)}_LGBM']=model.predict(target[FINAL_FEATURES].fillna(0))
        audit[label(q)]={'parameters':params,'best_iteration':model.best_iteration_,
                      'trained_iterations':model.n_estimators_,'early_stopping_enabled':config.stopping_rounds > 0}
    return result,audit
