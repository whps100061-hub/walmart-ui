"""Execute the original Walmart notebook's model cells, with filesystem adaptation only."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SOURCE = Path(__file__).with_name('notebook_cells.json')
from forecasting.preprocessing import KEYS, EXTERNAL, records, prepare


def run(tables, output, progress=lambda stage: None):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    progress('preprocess')
    train = prepare(tables)
    pending_targets = train.attrs.pop('pending_targets')
    np.random.seed(42)
    context = {'np': np, 'pd': pd, 'train': train, 'display': lambda *args: None,
               '__name__': '__main__'}
    cells = json.loads(SOURCE.read_text(encoding='utf-8'))
    for stage, numbers in [('features', [13, 14, 16]), ('xyz', [19]),
                           ('hw', [23]), ('lgbm', [26, 27]), ('lstm', [31, 32])]:
        progress(stage)
        for number in numbers:
            # Only redirect Colab output paths. No model parameters or data rules are replaced.
            code = cells[str(number)].replace('/content/', output.as_posix() + '/')
            exec(compile(code, f'original_notebook_cell_{number}', 'exec'), context)
    progress('assemble')
    hw = []
    for (store, dept), values in context['hw_results'].items():
        hw.append(pd.DataFrame({'Store': store, 'Dept': dept, 'Date': values['dates'],
                                **{f'P{q}_HW': values[f'P{q}_HW'] for q in [10, 50, 90]},
                                'HW_Method': values['method']}))
    base = context['df_fe_full'].loc[context['test_mask'], KEYS + ['Weekly_Sales', 'IsHoliday', 'XYZ', 'CV']].copy()
    for q in [10, 50, 90]:
        base[f'P{q}_LGBM'] = context['lgbm_preds'][f'P{q}']
    base = base.merge(pd.concat(hw, ignore_index=True), on=KEYS, validate='one_to_one')
    lstm = context['lstmq_result']['predictions']
    base = base.merge(lstm[KEYS + ['P10', 'P50', 'P90']].rename(
        columns={f'P{q}': f'P{q}_LSTM' for q in [10, 50, 90]}), on=KEYS, validate='one_to_one')
    crossings = {}
    for model in ['HW', 'LGBM', 'LSTM']:
        cols = [f'P{q}_{model}' for q in [10, 50, 90]]
        values = base[cols].to_numpy()
        if not np.isfinite(values).all():
            raise ValueError(f'{model} 產生非有限預測值。')
        crossings[model] = int(((values[:, 0] > values[:, 1]) | (values[:, 1] > values[:, 2])).sum())
        # Notebook export cell 46 sorts crossing quantiles before presentation.
        base[cols] = np.sort(values, axis=1)
    if base.empty:
        raise ValueError('三模型沒有共同可比較的預測樣本。')
    history = context['df_fe_full'][KEYS + ['Weekly_Sales', 'IsHoliday', 'XYZ', 'CV']].copy()
    for frame in [base, history]:
        frame['Date'] = frame.Date.dt.strftime('%Y-%m-%d')
    result = dict(predictions=records(base), history=records(history), pending_targets=pending_targets,
                  classification=records(context['cv_df']),
                  importance=records(context['fi_df']),
                  audit=dict(source='walmart_forecast曾暐翔用 (1).ipynb', cells=[13,14,16,19,23,26,27,31,32],
                             cutoff='2011-11-01', q40=float(context['Q_LOW']), q70=float(context['Q_HIGH']),
                             input_rows=len(train), prediction_rows=len(base),
                             missing_before=train.isna().sum().to_dict(), crossings=crossings,
                             lightgbm_features=context['FINAL_FEATURES'],
                             lstm_features=context['SELECTED_FEATURES'],
                             lstm_epochs=context['lstmq_result']['trained_epochs']))
    (output / 'result.json').write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    base.to_csv(output / 'predictions.csv', index=False)
    progress('done')
    return result


if __name__ == '__main__':
    folder = Path(sys.argv[1])
    def report(stage):
        target = folder / 'status.json'
        temp = folder / 'status.tmp'
        temp.write_text(json.dumps({'stage': stage}), encoding='utf-8')
        temp.replace(target)
    try:
        payload = json.loads((folder / 'input.json').read_text(encoding='utf-8'))
        run(payload['tables'], folder, report)
    except Exception as error:
        (folder / 'status.json').write_text(json.dumps({'stage':'error','error':str(error)}, ensure_ascii=False), encoding='utf-8')
        raise
