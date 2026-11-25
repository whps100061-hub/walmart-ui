import numpy as np
import pandas as pd


def analyze_features(frame, cutoff):
    import xgboost as xgb
    training=frame[frame.Date < cutoff]
    x=training[ALL_FEATURES].fillna(0)
    y=training.Weekly_Sales
    # Legacy notebook uses RandomState seed 42 for the same sampling sequence.
    sample=np.random.RandomState(42).choice(len(x),min(15000,len(x)),replace=False)
    model=xgb.XGBRegressor(n_estimators=200,max_depth=5,learning_rate=.1,
        subsample=.8,colsample_bytree=.8,random_state=42,n_jobs=4,verbosity=0)
    model.fit(x.iloc[sample],y.iloc[sample])
    importance=pd.DataFrame({'feature':ALL_FEATURES,'importance':model.feature_importances_}).sort_values('importance',ascending=False)
    selected=list(dict.fromkeys(importance.loc[importance.importance>=.005,'feature'].tolist()+['IsHoliday','Pre_holiday_1','Year_idx','Month']))
    return importance,selected

def build_features_full(df):
    """
    建立特徵，保留全部時序資料。
    早期週次的 Lag/Rolling NaN 填 0，
    讓 LightGBM 自行學習「無歷史資料」的情境。
    """
    df = df.copy().sort_values(['Store','Dept','Date']).reset_index(drop=True)

    # 時間特徵
    df['Week']          = df['Date'].dt.isocalendar().week.astype(int)
    df['Month']         = df['Date'].dt.month
    df['Year_idx']      = df['Date'].dt.year - 2010
    df['Sin_week']      = np.sin(2 * np.pi * df['Week'] / 52)
    df['Cos_week']      = np.cos(2 * np.pi * df['Week'] / 52)

    # 節慶特徵
    df['IsHoliday']     = df['IsHoliday'].astype(int)
    df['Pre_holiday_1'] = df.groupby(['Store','Dept'])['IsHoliday'].shift(-1).fillna(0).astype(int)
    df['Pre_holiday_2'] = df.groupby(['Store','Dept'])['IsHoliday'].shift(-2).fillna(0).astype(int)
    df['Post_holiday']  = df.groupby(['Store','Dept'])['IsHoliday'].shift(1).fillna(0).astype(int)

    # Lag 特徵（NaN 填 0）
    grp = df.groupby(['Store','Dept'])['Weekly_Sales']
    for lag in [1, 2, 4, 8, 52]:
        df[f'Lag_{lag}'] = grp.shift(lag).fillna(0)#第一年的資料沒有「去年同週」可以參考

    # Rolling 統計（NaN 填 0）
    key     = df['Store'].astype(str) + '_' + df['Dept'].astype(str)
    shifted = grp.shift(1)#計算過去 4 週平均，必須先「退後一週」
    for win in [4, 12, 26]:
        df[f'Roll_mean_{win}'] = shifted.groupby(key).transform(
            lambda x: x.rolling(win, min_periods=1).mean()#計算移動平均
        ).fillna(0)
        df[f'Roll_std_{win}']  = shifted.groupby(key).transform(
            lambda x: x.rolling(win, min_periods=1).std()
        ).fillna(0)

    # 分店特徵
    df['Size_norm'] = df['Size'] / df['Size'].max()#.max() 正規化：把店鋪面積縮放到 0 ~ 1 之間。
    df['Type_A']    = (df['Type'] == 'A').astype(int)
    df['Type_B']    = (df['Type'] == 'B').astype(int)

    # MarkDown 填 0
    for col in ['MarkDown1','MarkDown2','MarkDown3','MarkDown4','MarkDown5']:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    return df

FINAL_FEATURES = ['Lag_1', 'Roll_mean_4', 'Lag_52', 'Roll_mean_12', 'Lag_4', 'Lag_2', 'Lag_8', 'Roll_std_4', 'Roll_std_12', 'Roll_mean_26', 'Roll_std_26', 'IsHoliday', 'Pre_holiday_1', 'Year_idx', 'Month', 'Week', 'Sin_week', 'Temperature', 'Fuel_Price']
ALL_FEATURES = ['Week', 'Month', 'Year_idx', 'Sin_week', 'Cos_week', 'IsHoliday', 'Pre_holiday_1', 'Pre_holiday_2', 'Post_holiday', 'Lag_1', 'Lag_2', 'Lag_4', 'Lag_8', 'Lag_52', 'Roll_mean_4', 'Roll_std_4', 'Roll_mean_12', 'Roll_std_12', 'Roll_mean_26', 'Roll_std_26', 'Temperature', 'Fuel_Price', 'MarkDown1', 'CPI', 'Unemployment', 'Size_norm', 'Type_A', 'Type_B']
