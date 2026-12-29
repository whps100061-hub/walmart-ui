"""Published Colab archive output, kept separate from locally trained alpha runs."""
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'public_app' / 'data'
ARCHIVE = DATA / 'archive_20261229'
TABLES = ('代表序列.csv', '三模型共同樣本評估.csv', '三模型共同樣本預測.csv',
          'xyz_segmentation.csv', 'feature_importance.csv')
FIGURES = {
    '三模型分位數與覆蓋率.png': 'quantiles_coverage.png',
    '三模型點預測指標對照.png': 'point_metrics.png',
    '三模型逐週P10_P50_P90對照.png': 'weekly_intervals.png',
}
PREDICTION_COLUMNS = ['Store', 'Dept', 'Date', 'Weekly_Sales', 'IsHoliday', 'XYZ',
                      'P10_HW', 'P50_HW', 'P90_HW', 'P10_LGBM', 'P50_LGBM',
                      'P90_LGBM', 'LSTM_actual', 'P10_LSTM', 'P50_LSTM', 'P90_LSTM']


def _entries(path):
    with zipfile.ZipFile(path) as archive:
        return {Path(item.filename).name: archive.read(item) for item in archive.infolist()
                if not item.is_dir()}


def import_archives(primary, secondary, output=ARCHIVE):
    """Validate both user archives and export only derived presentation artifacts."""
    first, second = _entries(primary), _entries(secondary)
    missing = [name for name in TABLES if name not in first or name not in second]
    if missing:
        raise ValueError('壓縮檔缺少共同 CSV：' + '、'.join(missing))
    for name in TABLES:
        if hashlib.sha256(first[name]).digest() != hashlib.sha256(second[name]).digest():
            raise ValueError(f'兩個壓縮檔的 {name} 不相同。')
    if set(FIGURES) - set(first):
        raise ValueError('第一個壓縮檔缺少原始圖表。')

    from io import BytesIO
    prediction = pd.read_csv(BytesIO(first['三模型共同樣本預測.csv']))
    if list(prediction) != PREDICTION_COLUMNS or prediction.empty:
        raise ValueError('壓縮檔預測欄位或資料列不完整。')
    if prediction[['Store', 'Dept', 'Date']].isna().any().any() or prediction.duplicated(['Store', 'Dept', 'Date']).any():
        raise ValueError('壓縮檔預測鍵缺失或重複。')
    if prediction.Date.min() != '2011-11-04' or prediction.Date.max() != '2012-10-26' or prediction.Date.nunique() != 52:
        raise ValueError('壓縮檔並非預期的 52 週測試結果。')
    if not prediction.XYZ.isin(['X', 'Y', 'Z']).all():
        raise ValueError('壓縮檔含未知 XYZ 類別。')
    quantiles = [name for name in prediction if name.startswith(('P10_', 'P50_', 'P90_'))]
    if not np.isfinite(prediction[quantiles + ['Weekly_Sales']].to_numpy(dtype=float)).all():
        raise ValueError('壓縮檔預測值或實績含無效數值。')

    segment = pd.read_csv(BytesIO(first['xyz_segmentation.csv']))
    if segment.duplicated(['Store', 'Dept']).any():
        raise ValueError('XYZ 分群門市與部門重複。')
    prediction = prediction.merge(segment[['Store', 'Dept', 'XYZ', 'CV']],
                                  on=['Store', 'Dept'], how='left', validate='many_to_one',
                                  suffixes=('', '_segment'))
    missing_cv_rows = int(prediction.CV.isna().sum())
    missing_cv_series = int(prediction.loc[prediction.CV.isna(), ['Store', 'Dept']].drop_duplicates().shape[0])
    if not prediction.loc[prediction.XYZ_segment.notna(), 'XYZ'].eq(
            prediction.loc[prediction.XYZ_segment.notna(), 'XYZ_segment']).all():
        raise ValueError('預測與 XYZ 分群結果不一致。')
    prediction = prediction.drop(columns='XYZ_segment')
    prediction['IntervalAlpha'] = 0.2

    # The source archive lacks fit-period history. Verify the existing local history
    # on every held-out observation before using its preceding 91 weeks in charts.
    history = pd.read_parquet(DATA / 'history.parquet')
    overlap = prediction.merge(history[['Store', 'Dept', 'Date', 'Weekly_Sales', 'XYZ', 'IsHoliday']],
                               on=['Store', 'Dept', 'Date'], how='left', validate='one_to_one',
                               suffixes=('', '_history'))
    if (len(overlap) != len(prediction) or overlap.Weekly_Sales_history.isna().any()
            or not np.allclose(overlap.Weekly_Sales, overlap.Weekly_Sales_history, atol=1e-5)
            or not overlap.XYZ.eq(overlap.XYZ_history).all()
            or not overlap.IsHoliday.eq(overlap.IsHoliday_history).all()
            or history.loc[history.Date.lt('2011-11-01'), 'Date'].nunique() != 91):
        raise ValueError('本機歷史資料與壓縮檔測試實績不一致，不能補入圖表。')

    evaluation = pd.read_csv(BytesIO(first['三模型共同樣本評估.csv']))
    if len(evaluation) != 12 or not evaluation['樣本數'].eq(len(prediction)).any():
        raise ValueError('原始評估表缺少完整三模型／XYZ 資料。')
    coverage = ((prediction.Weekly_Sales.ge(prediction.P10_LGBM))
                & prediction.Weekly_Sales.le(prediction.P90_LGBM)).mean() * 100
    supplied = evaluation.loc[evaluation['分群'].eq('整體') & evaluation['模型'].eq('LightGBM-Q'), '區間覆蓋率（%）']
    if len(supplied) != 1 or not np.isclose(coverage, supplied.iloc[0], atol=1e-8):
        raise ValueError('原始評估表與逐筆 LightGBM 覆蓋率不一致。')

    feature = pd.read_csv(BytesIO(first['feature_importance.csv']))
    representatives = pd.read_csv(BytesIO(first['代表序列.csv']))
    crossings = {model: int(prediction[f'P10_{model}'].gt(prediction[f'P90_{model}']).sum())
                 for model in ('HW', 'LGBM', 'LSTM')}
    metadata = {
        'description': '2026-12-29 Colab 三模型共同樣本結果；僅 alpha=0.2',
        'prediction_rows': len(prediction), 'history_source': '本機既有 history.parquet，已逐筆核對測試實績與 XYZ',
        'source_archives': [Path(primary).name, Path(secondary).name],
        'csv_sha256': {name: hashlib.sha256(first[name]).hexdigest() for name in TABLES},
        'figures': [{'title': name.removesuffix('.png'), 'file': FIGURES[name]}
                    for name in FIGURES],
        'crossed_endpoints': crossings,
        'missing_cv_rows': missing_cv_rows, 'missing_cv_series': missing_cv_series,
        'evaluation': json.loads(evaluation.to_json(orient='records', force_ascii=False)),
        'feature_importance': json.loads(feature.to_json(orient='records', force_ascii=False)),
        'representatives': json.loads(representatives.to_json(orient='records', force_ascii=False)),
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    prediction.to_parquet(output / 'alpha-0.2.parquet', index=False, compression='zstd')
    for original, target in FIGURES.items():
        (output / target).write_bytes(first[original])
    (output / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    return metadata


def load():
    """Load the original archive predictions for both decision pages."""
    metadata = json.loads((ARCHIVE / 'metadata.json').read_text(encoding='utf-8'))
    prediction = pd.read_parquet(ARCHIVE / 'alpha-0.2.parquet')
    history = pd.read_parquet(DATA / 'history.parquet')
    return {
        'predictions': prediction.to_dict('records'), 'history': history.to_dict('records'),
        'importance': metadata['feature_importance'], 'published_evaluation': metadata['evaluation'],
        'representatives': metadata['representatives'], 'source_figures': metadata['figures'],
        'source_label': '2026-12-29 Colab 壓縮檔結果',
        'source_sha256': metadata['csv_sha256']['三模型共同樣本預測.csv'],
        'audit': {'source': metadata['description'], 'config': {'cutoff': '2011-11-01', 'alpha': 0.2},
                  'parameter_status': '壓縮檔未附完整模型參數與訓練紀錄',
                  'history_source': metadata['history_source'],
                  'crossings': metadata['crossed_endpoints'],
                  'missing_cv_rows': metadata['missing_cv_rows'],
                  'missing_cv_series': metadata['missing_cv_series'],
                  'csv_sha256': metadata['csv_sha256']},
        'pending_targets': [], 'prepared': True, 'archive_result': True,
    }
