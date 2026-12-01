"""Adapted directly from notebook cells 31–32; configuration replaces hardcoded sizes and dates."""

def lstmq_prepare_selected(context):
    import numpy as np
    import pandas as pd
    from IPython.display import display

    for name in ['df_fe_full', 'SELECTED_FEATURES']:
        if name not in context:
            raise RuntimeError(f'請先執行原特徵工程與 XGBoost 篩選，建立 {name}。')
    features = list(context['SELECTED_FEATURES'])
    if not features or len(features) != len(set(features)):
        raise ValueError('SELECTED_FEATURES 必須是非空且不重複的欄位清單。')
    # 僅接受原特徵工程中的候選欄位，禁止目標值、分群及預測值混入輸入。
    allowed = {'Week','Month','Year_idx','Sin_week','Cos_week','IsHoliday',
               'Pre_holiday_1','Pre_holiday_2','Post_holiday','Lag_1','Lag_2',
               'Lag_4','Lag_8','Lag_52','Roll_mean_4','Roll_std_4','Roll_mean_12',
               'Roll_std_12','Roll_mean_26','Roll_std_26','Temperature','Fuel_Price',
               'MarkDown1','MarkDown2','MarkDown3','MarkDown4','MarkDown5',
               'CPI','Unemployment','Size_norm','Type_A','Type_B'}
    if set(features) - allowed:
        raise ValueError(f'需先確認資訊可用性的非原候選特徵：{set(features)-allowed}')
    source = context['df_fe_full'].copy(deep=True)
    needed = list(dict.fromkeys(['Store','Dept','Date','Weekly_Sales','IsHoliday']+features))
    if set(needed)-set(source):
        raise ValueError(f'特徵工程資料缺少：{set(needed)-set(source)}')
    source['Date'] = pd.to_datetime(source['Date'])
    if source[['Store','Dept','Date']].isna().any().any() or source.duplicated(['Store','Dept','Date']).any():
        raise ValueError('門市、部門、日期不得缺失或重複。')
    source = source.sort_values(['Store','Dept','Date']).reset_index(drop=True)
    boundary = pd.Timestamp(context['TEST_START'])
    dates = pd.date_range(source.Date.min(), source.Date.max(), freq='7D')
    if not source.Date.isin(dates).all():
        raise ValueError('日期未落在每週時間格點。')
    cut, lookback = int(dates.searchsorted(boundary)), context['config'].lookback
    if not lookback < cut < len(dates):
        raise ValueError('訓練或測試週數不足。')
    train_rows = source.Date < boundary
    pairs = source.loc[train_rows,['Store','Dept']].drop_duplicates().reset_index(drop=True)
    panel = pairs.merge(pd.DataFrame({'Date':dates}),how='cross').merge(
        source[needed],on=['Store','Dept','Date'],how='left',validate='one_to_one')
    y = panel.Weekly_Sales.to_numpy(dtype=np.float32).reshape(len(pairs),len(dates))
    observed = np.isfinite(y)
    if np.isinf(y).any():
        raise ValueError('銷售目標包含無限值。')
    filled = np.nan_to_num(y,nan=0.)
    scale = np.maximum(np.abs(filled[:,:cut]).sum(axis=1)/np.maximum(observed[:,:cut].sum(axis=1),1),100.).astype(np.float32)
    # 與原 LightGBM 一樣以 0 填補缺失；標準化參數僅由訓練期原始資料列估計。
    x_train = source.loc[train_rows,features].apply(pd.to_numeric,errors='raise').fillna(0).to_numpy(dtype=np.float64)
    if not np.isfinite(x_train).all():
        raise ValueError('訓練特徵包含無限值。')
    feature_mean = x_train.mean(axis=0)
    feature_std = x_train.std(axis=0)
    feature_std[feature_std < 1e-8] = 1.
    values = panel[features].apply(pd.to_numeric,errors='raise').fillna(0).to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError('特徵包含無限值。')
    history = ((values-feature_mean)/feature_std).astype(np.float32).reshape(len(pairs),len(dates),len(features))
    indices = {}
    for name, lo, hi in [('train',lookback,cut),('test',cut,len(dates))]:
        g,t = np.where(observed[:,lo:hi])
        indices[name] = np.column_stack([g,t+lo]).astype(np.int64)
        if not len(g):
            raise ValueError(f'{name} 沒有有效目標。')
    # 以下僅用於評估標籤，不加入 LSTM 特徵。
    if 'XYZ' in source:
        if source.groupby(['Store','Dept']).XYZ.nunique().gt(1).any():
            raise ValueError('同一序列有不一致的 XYZ 分群。')
        labels = pairs.merge(source.groupby(['Store','Dept'],as_index=False).XYZ.first(),on=['Store','Dept'],how='left')
    elif 'cv_df' in context:
        labels = pairs.merge(context['cv_df'][['Store','Dept','XYZ']],on=['Store','Dept'],how='left',validate='one_to_one')
    else:
        labels = pairs.assign(XYZ='Unclassified')
    labels['XYZ'] = labels.XYZ.fillna('Unclassified')
    holiday_text = source.IsHoliday.astype(str).str.lower()
    if not holiday_text.isin(['true','false','0','1','0.0','1.0']).all():
        raise ValueError('無法識別 IsHoliday。')
    holidays = source[['Date']].assign(value=holiday_text.isin(['true','1','1.0']))
    if holidays.groupby('Date').value.nunique().gt(1).any():
        raise ValueError('同週假日標記不一致。')
    calendar = np.zeros((len(dates),3),dtype=np.float32)
    calendar[:,2] = holidays.groupby('Date').value.first().reindex(dates,fill_value=False).to_numpy()
    actual_columns = list(context['X_train'].columns) if hasattr(context.get('X_train'),'columns') else None
    same = actual_columns is not None and set(actual_columns)==set(features)
    print(f'XGBoost 輸出 {len(features)} 項特徵：{features}')
    print('LSTM 僅使用上述特徵；不額外加入原五項序列或七項背景特徵。')
    print('每筆視窗使用設定的工程特徵週數；不輸入當週實際銷售。')
    print('評估分群沿用原標籤，僅供描述；如原分群使用全期間資料，這裡亦沿用。')
    if not same:
        print('注意：目前 X_train 的欄位與 SELECTED_FEATURES 不一致或無法查核。')
        print('尚不能宣稱與舊 LightGBM 為同特徵比較；需另行重訓相同清單的 LightGBM。')
    if actual_columns is not None:
        print('僅新版 LSTM 使用的欄位：',[f for f in features if f not in actual_columns])
        print('僅目前 LightGBM 輸入使用的欄位：',[f for f in actual_columns if f not in features])
    if set(features)&{'Temperature','Fuel_Price','CPI','Unemployment','MarkDown1','MarkDown2','MarkDown3','MarkDown4','MarkDown5'}:
        print('注意：沿用原資料中的當週外生值；實務部署須確認預測時已知，否則需改用落後值或預測值，並同步重訓兩模型。')
    summary = []
    for name,index in indices.items():
        summary.append({'資料集':name,'樣本數':len(index),'首個目標日期':dates[index[:,1].min()], '最後目標日期':dates[index[:,1].max()]})
    display(pd.DataFrame(summary))
    audit = dict(selected_features=features,lightgbm_input_columns=actual_columns,
                 lightgbm_feature_set_matches=same,window=f't-{lookback-1} through t',
                 note='欄位相同不代表時間資訊量或舊模型權重來源已驗證')
    return dict(y=y,history=history,scale=scale,calendar=calendar,indices=indices,
                pairs=pairs,dates=dates,labels=labels,lookback=lookback,cut=cut,
                features=features,feature_mean=feature_mean,feature_std=feature_std,audit=audit)

def lstmq_fit(data, config, output, alpha=.2, progress=lambda message:None):
    import time
    from forecasting.intervals import quantiles,label
    from forecasting.runtime import select_device
    levels=quantiles(alpha)
    prediction_columns=[label(q) for q in levels]
    import json
    import random
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import torch
    from torch import nn
    from IPython.display import display

    seed, max_epochs, batch_size = 42, config.epochs, config.batch_size
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    device = select_device(config.device)
    microbatch=min(batch_size,config.gpu_microbatch) if device.type=='cuda' else batch_size
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    taus = torch.tensor(levels, device=device)

    class QuantileLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(len(data['features']), config.hidden_size, num_layers=config.num_layers, batch_first=True)
            self.head = nn.Sequential(nn.Linear(config.hidden_size, config.head_size), nn.ReLU(), nn.Linear(config.head_size, 3))
        def forward(self, seq):
            _, (h, _) = self.lstm(seq)
            z = self.head(h[-1])
            # 中位數 + 正間距，直接保證分位數不交叉；保留可能的負銷售。
            mid = z[:, 0]
            return torch.stack([mid-nn.functional.softplus(z[:, 1]), mid,
                                mid+nn.functional.softplus(z[:, 2])], dim=1)

    def batch(index):
        g, t = index.T
        pos = t[:, None] - np.arange(data['lookback']-1, -1, -1)
        seq = data['history'][g[:, None], pos]
        target = data['y'][g, t] / data['scale'][g]
        return (torch.as_tensor(seq, device=device),
                torch.as_tensor(target, device=device), torch.as_tensor(data['scale'][g], device=device))

    def loss(pred, target):
        error = target[:, None] - pred
        return torch.maximum(taus*error, (taus-1)*error).mean()

    model = QuantileLSTM().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    rng = np.random.default_rng(seed)
    history = []
    print(f'LSTM-Q 裝置：{device}；固定 {max_epochs} epochs；不留驗證集，不使用 early stopping')
    print('訓練 loss 是縮放後的平均 Pinball loss；下方評估表還原美元尺度。')
    training_started=time.monotonic()
    last_report=training_started
    batches_per_epoch=(len(data['indices']['train'])+batch_size-1)//batch_size
    progress(f'LSTM 裝置={device}｜{len(data["indices"]["train"]):,} 筆｜{max_epochs} 輪，每輪 {batches_per_epoch} 批次｜實際分批 {microbatch}')
    for epoch in range(1, max_epochs+1):
        model.train()
        index = data['indices']['train'][rng.permutation(len(data['indices']['train']))]
        total = 0.
        for start in range(0, len(index), batch_size):
            logical=index[start:start+batch_size]
            optimizer.zero_grad()
            for offset in range(0,len(logical),microbatch):
                seq,target,scale=batch(logical[offset:offset+microbatch])
                value=loss(model(seq),target)
                (value*(len(target)/len(logical))).backward()
                total+=value.item()*len(target)
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            now=time.monotonic()
            if now-last_report>=5 or start+batch_size>=len(index):
                completed=(epoch-1)*batches_per_epoch+start//batch_size+1
                elapsed=now-training_started
                remaining=elapsed/completed*(max_epochs*batches_per_epoch-completed)
                progress(f'LSTM 訓練 {epoch}/{max_epochs} 輪｜批次 {start//batch_size+1}/{batches_per_epoch}｜'
                         f'已用 {elapsed/60:.1f} 分鐘｜訓練剩餘約 {remaining/60:.1f} 分鐘（不含評估）')
                last_report=now
        train_loss = total/len(index)
        history.append(dict(epoch=epoch, train_loss=train_loss))
        pd.DataFrame(history).to_csv(out/'training_history.csv',index=False)
        print(f'Epoch {epoch:02d} | train={train_loss:.6f}', flush=True)
        if not np.isfinite(train_loss):
            raise RuntimeError('訓練損失非有限值')
    model.eval()
    metrics, tables = [], {}
    for split in ['train', 'test']:
        index = data['indices'][split]
        progress(f'LSTM {split} 集推論與評估｜{len(index):,} 筆；訓練已完成')
        last_report=time.monotonic()
        predicted = []
        with torch.no_grad():
            for start in range(0, len(index), microbatch):
                seq, target, scale = batch(index[start:start+microbatch])
                predicted.append((model(seq)*scale[:, None]).cpu().numpy())
                now=time.monotonic()
                if now-last_report>=5 or start+microbatch>=len(index):
                    progress(f'LSTM {split} 集推論 {min(start+microbatch,len(index)):,}/{len(index):,} 筆')
                    last_report=now
        pred = np.concatenate(predicted)
        g, t = index.T
        frame = data['pairs'].iloc[g].reset_index(drop=True).copy()
        frame['Date'] = data['dates'][t]
        frame['Weekly_Sales'] = data['y'][g, t]
        frame['XYZ'] = data['labels'].XYZ.to_numpy()[g]
        frame['IsHoliday'] = data['calendar'][t, 2].astype(bool)
        frame[prediction_columns] = pred
        tables[split] = frame
        for group in ['All', 'X', 'Y', 'Z', 'Unclassified']:
            sub = frame if group == 'All' else frame[frame.XYZ == group]
            if sub.empty:
                continue
            y = sub.Weekly_Sales.to_numpy()
            p = sub[prediction_columns].to_numpy()
            error = y[:, None]-p
            pb = np.maximum(np.array(levels)*error, (np.array(levels)-1)*error).mean(axis=0)
            mask = y >= 100
            weights = np.where(sub.IsHoliday, 5., 1.)
            metrics.append(dict(Split=split, XYZ=group, N=len(sub),
                MAE=np.abs(y-p[:,1]).mean(), RMSE=np.sqrt(np.mean((y-p[:,1])**2)),
                WMAE=np.average(np.abs(y-p[:,1]), weights=weights),
                MAPE=np.mean(np.abs((y[mask]-p[mask,1])/y[mask])) if mask.any() else np.nan,
                PinballLower=pb[0], Pinball50=pb[1], PinballUpper=pb[2], Alpha=alpha,
                NominalCoverage=1-alpha,Coverage=np.mean((y>=p[:,0]) & (y<=p[:,2])), Width=np.mean(p[:,2]-p[:,0])))
    metric_df = pd.DataFrame(metrics)
    history_df = pd.DataFrame(history)
    history_df.to_csv(out/'training_history.csv', index=False)
    metric_df.to_csv(out/'metrics.csv', index=False)
    tables['test'].to_csv(out/'test_predictions.csv', index=False)
    torch.save({'state_dict': {k:v.cpu() for k,v in model.state_dict().items()},
                'trained_epochs': len(history), 'seed': seed, 'lookback': data['lookback'], 'features': data['features'],
                'hidden_size': config.hidden_size, 'num_layers': config.num_layers, 'head_size': config.head_size}, out/'lstmq_weights.pt')
    np.savez_compressed(out/'preprocessing.npz', scale=data['scale'], feature_mean=data['feature_mean'], feature_std=data['feature_std'], features=np.array(data['features']),
                        pairs=data['pairs'].to_numpy(), dates=data['dates'].to_numpy())
    (out/'config.json').write_text(json.dumps(dict(seed=seed, max_epochs=max_epochs,
        batch_size=batch_size, trained_epochs=len(history), hidden_size=config.hidden_size,
        num_layers=config.num_layers, head_size=config.head_size, learning_rate=config.learning_rate,
        device=str(device), gpu_microbatch=microbatch, torch_version=torch.__version__,
        evaluation='rolling one-step ahead', alpha=alpha, quantiles=levels, features=data['features'], input_dim=len(data['features']), window=f't-{data["lookback"]-1} through t', feature_audit=data['audit']), indent=2), encoding='utf-8')
    print(f'\n訓練完成：實際 {len(history)} epochs，使用最後一個 epoch 的權重；未使用測試資料選擇 epoch。')
    display(history_df.tail())
    print('整體訓練／測試結果（MAPE、Coverage 為 0~1 比例）：')
    display(metric_df[metric_df.XYZ=='All'].round(4))
    print('測試集分群結果（沿用原資料標籤，僅供描述分析）：')
    display(metric_df[metric_df.Split=='test'].round(4))
    print(f'名目覆蓋率為 {1-alpha:.0%}，需連同區間寬度判讀，不是越高越好。')
    print('結果目錄：', out)
    return dict(model=model, history=history_df, metrics=metric_df, predictions=tables['test'],
                trained_epochs=len(history), output_dir=out, features=data['features'], feature_audit=data['audit'],
                device=str(device),microbatch=microbatch)
