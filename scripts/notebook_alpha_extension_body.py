def interval_metrics(frame, alpha):
    import numpy as np
    import pandas as pd
    rows = []
    qs = [alpha / 2, .5, 1 - alpha / 2]
    for group in ['All', 'X', 'Y', 'Z']:
        sub = frame if group == 'All' else frame[frame.XYZ == group]
        for model in ['HW', 'LGBM', 'LSTM']:
            cols = [f'P{q * 100:g}_{model}' for q in qs]
            values = sub[['Weekly_Sales'] + cols].to_numpy(dtype=float)
            valid = np.isfinite(values).all(axis=1)
            y, lo, mid, hi = values[valid].T
            score = hi - lo + (2 / alpha) * (np.maximum(lo-y, 0) + np.maximum(y-hi, 0))
            rows.append(dict(Alpha=alpha, NominalCoverage=1-alpha, XYZ=group, Model=model,
                N=len(y), Missing=len(sub)-len(y),
                Coverage=np.mean((y >= lo) & (y <= hi)) if len(y) else np.nan,
                MeanWidth=np.mean(hi-lo) if len(y) else np.nan,
                MIS=np.mean(score) if len(y) else np.nan))
    return pd.DataFrame(rows)


def recover_alpha02_frame(ns):
    """Assemble existing predictions only; never fit or overwrite notebook globals."""
    import numpy as np
    import pandas as pd
    keys = ['Store', 'Dept', 'Date']
    meta = keys + ['Weekly_Sales', 'IsHoliday', 'XYZ']
    base_cols = meta + [f'P{q}_{m}' for m in ['HW', 'LGBM'] for q in [10, 50, 90]]
    all_cols = base_cols + [f'P{q}_LSTM' for q in [10, 50, 90]]

    def checked(frame, name):
        frame = frame.copy()
        frame['Date'] = pd.to_datetime(frame.Date, errors='raise')
        if frame[keys].isna().any().any() or frame.duplicated(keys).any():
            raise ValueError(f'{name} 的 Store/Dept/Date 缺失或重複，不能合併。')
        if 'IntervalAlpha' in frame and not np.allclose(frame.IntervalAlpha, .2):
            raise ValueError(f'{name} 不是 alpha=0.2。')
        return frame

    if isinstance(ns.get('final_df'), pd.DataFrame):
        result = checked(ns['final_df'], 'final_df')
        if not set(all_cols) <= set(result):
            raise ValueError('final_df 欄位不完整，請檢查原三模型匯出儲存格。')
        return result
    base = ns.get('predictions_df')
    if isinstance(base, pd.DataFrame) and set(base_cols) <= set(base):
        base = checked(base, 'predictions_df')[base_cols]
    else:
        needed = ['hw_results', 'lgbm_models', 'X_test', 'df_fe_full']
        missing = [k for k in needed if k not in ns]
        if missing:
            raise ValueError(f'無 final_df 或完整 predictions_df；重建合併表缺少：{missing}')
        rows = []
        for (store, dept), r in ns['hw_results'].items():
            row = pd.DataFrame(dict(Store=store, Dept=dept, Date=r['dates'],
                Weekly_Sales=r['actual'], IsHoliday=r['is_holiday'], XYZ=r['xyz']))
            for q in [10, 50, 90]: row[f'P{q}_HW'] = r[f'P{q}_HW']
            rows.append(row)
        if not rows: raise ValueError('hw_results 沒有結果，請先完成 HW 預測。')
        base = checked(pd.concat(rows, ignore_index=True), 'hw_results')
        source, xtest = ns['df_fe_full'], ns['X_test']
        if not source.index.is_unique or not xtest.index.is_unique:
            raise ValueError('特徵索引不唯一，無法對齊原 LightGBM 結果。')
        pd.testing.assert_frame_equal(source.loc[xtest.index, xtest.columns].fillna(0), xtest)
        lg = checked(source.loc[xtest.index, keys], 'X_test')
        for q in [10, 50, 90]:
            model = ns['lgbm_models'][f'P{q}']
            if model.get_params().get('alpha') != q/100:
                raise ValueError(f'原 LightGBM P{q} 模型分位數不符。')
            lg[f'P{q}_LGBM'] = model.predict(xtest)
        base = base.merge(lg, on=keys, how='left', validate='one_to_one')
    lstm = ns.get('lstmq_result')
    if not isinstance(lstm, dict) or not isinstance(lstm.get('predictions'), pd.DataFrame):
        raise ValueError('缺少 lstmq_result["predictions"]；請先執行原 LSTM 結果儲存格。')
    lp = checked(lstm['predictions'], 'lstmq_result')
    names = ['P10', 'P50', 'P90']
    if not set(names) <= set(lp):
        raise ValueError('原 LSTM 結果必須含 P10/P50/P90（alpha=0.2）。')
    if 'Weekly_Sales' in lp:
        match = base[keys+['Weekly_Sales']].merge(lp[keys+['Weekly_Sales']], on=keys, validate='one_to_one')
        if not np.allclose(match.Weekly_Sales_x, match.Weekly_Sales_y, atol=.02, rtol=1e-6, equal_nan=True):
            raise ValueError('LSTM 與 HW 的共同樣本實績不一致，請確認為同一次資料流程。')
    lp = lp[keys+names].rename(columns={n:n+'_LSTM' for n in names})
    result = base.merge(lp, on=keys, how='left', validate='one_to_one')
    # Exactly the original export policy: keep missing values, expand crossings around P50.
    for model in ['HW', 'LGBM', 'LSTM']:
        lo, mid, hi = [f'P{q}_{model}' for q in [10, 50, 90]]
        result[lo] = result[[lo, mid]].min(axis=1, skipna=False)
        result[hi] = result[[hi, mid]].max(axis=1, skipna=False)
    numeric = ['Weekly_Sales'] + [f'P{q}_{m}' for m in ['HW', 'LGBM', 'LSTM'] for q in [10, 50, 90]]
    result[numeric] = result[numeric].apply(pd.to_numeric, errors='raise').round(2)
    print(f'已由既有預測重建 alpha=0.2 合併表：{len(result):,} 筆，未重新訓練。')
    return result.sort_values(keys).reset_index(drop=True)


def export_alpha_levels(ns, output_dir, alphas=(.1, .3, .4, .5)):
    import json
    from pathlib import Path
    import lightgbm as lgb
    import numpy as np
    import pandas as pd
    from scipy.stats import norm

    needed = ['hw_results', 'lstmq_data', 'X_train', 'y_train', 'X_test',
              'df_fe_full', 'LGBM_BASE', 'CONV_SETTINGS', 'lgbm_models']
    missing = [key for key in needed if key not in ns]
    if missing:
        raise ValueError(f'請在原 Notebook 完成三模型後執行，缺少：{missing}')
    if any(a not in (.1, .3, .4, .5) for a in alphas) or len(set(alphas)) != len(alphas):
        raise ValueError('新增 alpha 僅能為 0.1、0.3、0.4、0.5，且不可重複。')
    root = Path(output_dir)
    if root.exists() and any(root.iterdir()):
        raise ValueError('輸出目錄已有檔案，請換新目錄名稱；避免覆蓋既有結果。')
    keys = ['Store', 'Dept', 'Date']
    metadata = keys + ['Weekly_Sales', 'IsHoliday', 'XYZ']
    original = recover_alpha02_frame(ns)
    original['Date'] = pd.to_datetime(original.Date)
    required = metadata + [f'P{q}_{m}' for m in ['HW', 'LGBM', 'LSTM'] for q in [10, 50, 90]]
    if not set(required).issubset(original.columns) or original.duplicated(keys).any():
        raise ValueError('final_df 必須是原 alpha=0.2 三模型結果，且 Store/Dept/Date 不可重複。')
    if 'IntervalAlpha' in original and not np.allclose(original.IntervalAlpha, .2):
        raise ValueError('final_df 不是 alpha=0.2。')
    xtrain, ytrain, xtest = ns['X_train'], ns['y_train'], ns['X_test']
    source = ns['df_fe_full']
    if not source.index.is_unique or not xtest.index.is_unique:
        raise ValueError('特徵索引不唯一，無法安全對應預測資料。')
    pd.testing.assert_frame_equal(source.loc[xtest.index, xtest.columns].fillna(0), xtest)
    test_keys = source.loc[xtest.index, keys].copy().reset_index(drop=True)
    test_keys['Date'] = pd.to_datetime(test_keys.Date)
    if test_keys.duplicated(keys).any():
        raise ValueError('X_test 有重複的門市、部門、日期。')
    nval = int(len(xtrain) * .2)
    if nval < 1 or len(xtrain) <= nval:
        raise ValueError('訓練資料不足。')
    median_model = ns['lgbm_models']['P50']
    if median_model.get_params().get('alpha') != .5:
        raise ValueError('原 P50 模型不是中位數模型。')
    median = median_model.predict(xtest)
    root.mkdir(parents=True, exist_ok=True)
    original['IntervalAlpha'] = .2
    original.to_csv(root / 'predictions_alpha_0.2.csv', index=False, encoding='utf-8-sig')
    all_metrics = [interval_metrics(original, .2)]
    paths = {'.2': str(root / 'predictions_alpha_0.2.csv')}
    all_metrics[0].to_csv(root / 'coverage_all_alphas.csv', index=False)
    for alpha in alphas:
        print(f'\n=== Alpha {alpha:g}：名目覆蓋率 {1-alpha:.0%} ===', flush=True)
        folder = root / f'alpha_{alpha:g}'
        folder.mkdir()
        qs = [alpha / 2, .5, 1 - alpha / 2]
        names = [f'P{q * 100:g}' for q in qs]
        hw_rows = []
        for (store, dept), result in ns['hw_results'].items():
            lower, mid, upper = [np.asarray(result[c], dtype=float) for c in ['P10_HW', 'P50_HW', 'P90_HW']]
            if not np.allclose((lower+upper)/2, mid, atol=1e-5) or np.any(upper < lower):
                raise ValueError('HW 原始區間不符合對稱常態區間，請重新檢查 fit_hw_quantile。')
            sigma = (upper-lower) / (2 * norm.ppf(.9))
            row = pd.DataFrame({'Store': store, 'Dept': dept, 'Date': pd.to_datetime(result['dates'])})
            for q, name in zip(qs, names):
                row[name+'_HW'] = mid + norm.ppf(q)*sigma
            hw_rows.append(row)
        frame = original[metadata].merge(pd.concat(hw_rows, ignore_index=True), on=keys, how='left', validate='one_to_one')
        lg = test_keys.copy()
        lg['P50_LGBM'] = median
        fitted = {}
        for q, name, old_name in [(qs[0], names[0], 'P10'), (qs[2], names[2], 'P90')]:
            cfg = ns['CONV_SETTINGS'][old_name]
            model = lgb.LGBMRegressor(**{**ns['LGBM_BASE'], 'objective': 'quantile', 'alpha': q, 'n_estimators': cfg['n_estimators']})
            callbacks = [lgb.log_evaluation(period=500)]
            if cfg['stopping_rounds'] > 0:
                callbacks.append(lgb.early_stopping(cfg['stopping_rounds'], min_delta=cfg['min_delta'], verbose=False))
            print(f'LightGBM {name}，quantile={q:g}', flush=True)
            model.fit(xtrain.iloc[:-nval], ytrain.iloc[:-nval],
                eval_set=[(xtrain.iloc[-nval:], ytrain.iloc[-nval:])], callbacks=callbacks)
            lg[name+'_LGBM'] = model.predict(xtest)
            (folder / f'lgbm_{name}.txt').write_text(model.booster_.model_to_string(), encoding='utf-8')
            fitted[name] = model.best_iteration_ or model.n_estimators_
        (folder / 'lgbm_P50.txt').write_text(median_model.booster_.model_to_string(), encoding='utf-8')
        frame = frame.merge(lg, on=keys, how='left', validate='one_to_one')
        frame.to_csv(folder / 'partial_HW_LGBM.csv', index=False)
        lstm = lstmq_fit_alpha(ns['lstmq_data'], alpha, folder / 'lstm')
        lp = lstm['predictions'][keys + names].copy()
        lp['Date'] = pd.to_datetime(lp.Date)
        lp = lp.rename(columns={c: c+'_LSTM' for c in names})
        frame = frame.merge(lp, on=keys, how='left', validate='one_to_one')
        frame['IntervalAlpha'] = alpha
        frame.to_csv(folder / 'predictions_raw.csv', index=False)
        # Match the uploaded notebook: preserve P50; expand crossed bounds to P50.
        crossings = {}
        for model in ['HW', 'LGBM', 'LSTM']:
            lo, mid, hi = [n+'_'+model for n in names]
            crossings[model] = int(((frame[lo] > frame[mid]) | (frame[hi] < frame[mid])).sum())
            frame[lo] = frame[[lo, mid]].min(axis=1, skipna=False)
            frame[hi] = frame[[hi, mid]].max(axis=1, skipna=False)
        numeric = ['Weekly_Sales'] + [n+'_'+m for m in ['HW', 'LGBM', 'LSTM'] for n in names]
        frame[numeric] = frame[numeric].round(2)
        path = root / f'predictions_alpha_{alpha:g}.csv'
        frame.sort_values(keys).to_csv(path, index=False, encoding='utf-8-sig')
        metrics = interval_metrics(frame, alpha)
        metrics.to_csv(folder / 'coverage.csv', index=False)
        all_metrics.append(metrics)
        pd.concat(all_metrics, ignore_index=True).to_csv(root / 'coverage_all_alphas.csv', index=False)
        config = dict(alpha=alpha, quantiles=qs, lgbm_base=ns['LGBM_BASE'], convergence=ns['CONV_SETTINGS'],
                      best_iterations=fitted, corrected_crossings=crossings,
                      lstm=dict(hidden_size=lstm['model'].lstm.hidden_size,
                                num_layers=lstm['model'].lstm.num_layers,
                                learning_rate=.003, epochs=20, batch_size=1024),
                      evaluation='rolling one-step ahead; original test dates; original XYZ labels')
        (folder / 'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
        paths[str(alpha)] = str(path)
        print(f'已完成：{path}', flush=True)
        del lstm
    print('全部完成：', root)
    return paths
