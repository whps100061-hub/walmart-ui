"""Load the five published backtest levels for the full decision interface."""
import json
from pathlib import Path
import pandas as pd
from forecasting.intervals import PUBLIC_ALPHAS

DATA = Path(__file__).resolve().parents[1] / 'public_app' / 'data'


def levels():
    path = DATA / 'manifest.json'
    if not path.is_file(): return {}
    return {item['alpha']: item for item in json.loads(path.read_text(encoding='utf-8'))['levels']}


def load(alpha):
    entries = levels()
    if alpha not in PUBLIC_ALPHAS or alpha not in entries:
        raise ValueError(f'alpha={alpha:g} 尚無已發布結果。')
    entry = entries[alpha]
    frame = pd.read_parquet(DATA / entry['file'])
    history = pd.read_parquet(DATA / 'history.parquet')
    # The matrix offers at most 52 historical weeks; keep only that display range.
    first = pd.to_datetime(frame['Date']).min()
    history = history[pd.to_datetime(history['Date']) >= first - pd.Timedelta(weeks=52)]
    return {'predictions': frame.to_dict('records'), 'history': history.to_dict('records'),
            'audit': entry['audit'], 'source_sha256': entry['source_sha256'],
            'importance': [], 'pending_targets': [], 'prepared': True}
