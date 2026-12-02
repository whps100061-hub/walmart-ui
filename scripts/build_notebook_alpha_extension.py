"""Build a standalone Colab extension from the user's uploaded notebook."""
import ast
import hashlib
import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / 'notebooks'


def build(source):
    source = Path(source)
    notebook = json.loads(source.read_text(encoding='utf-8'))
    cell = ''.join(notebook['cells'][27]['source'])
    node = next(n for n in ast.parse(cell).body if isinstance(n, ast.FunctionDef) and n.name == 'lstmq_fit')
    function = ast.get_source_segment(cell, node)
    changes = {
        'def lstmq_fit(data):': 'def lstmq_fit_alpha(data, interval_alpha, output_dir):',
        "out = Path('/content/lstmq_xgb_selected_results')": 'out = Path(output_dir)',
        'taus = torch.tensor([.1, .5, .9], device=device)': "qs = [interval_alpha / 2, .5, 1 - interval_alpha / 2]\n    qcols = [f'P{q * 100:g}' for q in qs]\n    taus = torch.tensor(qs, device=device)",
        "frame[['P10', 'P50', 'P90']]": 'frame[qcols]',
        "sub[['P10', 'P50', 'P90']]": 'sub[qcols]',
        "frame['Date'] = data['dates'][t]": "frame['Date'] = np.asarray(data['dates'])[t]",
        'np.array([.1,.5,.9])': 'np.array(qs)',
        'Pinball10=pb[0], Pinball50=pb[1], Pinball90=pb[2]': 'PinballLower=pb[0], PinballMedian=pb[1], PinballUpper=pb[2]',
        'Coverage80=': 'Coverage=',
        'Width80=': 'Width=',
        'quantiles=[.1,.5,.9]': 'interval_alpha=interval_alpha, quantiles=qs',
        'MAPE、Coverage80': 'MAPE、Coverage',
        "print('P10–P90 的名目覆蓋率為 80%，需連同區間寬度判讀，不是越高越好。')": "print(f'Alpha={interval_alpha:g}，名目覆蓋率={1-interval_alpha:.0%}；需連同區間寬度判讀。')",
    }
    for old, new in changes.items():
        if old not in function:
            raise ValueError(f'Source changed: {old}')
        function = function.replace(old, new)
    body = (Path(__file__).with_name('notebook_alpha_extension_body.py')).read_text(encoding='utf-8')
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    code = f'# Source notebook SHA256: {digest}\n' + function + '\n\n' + body
    compile(code, 'alpha_extension.py', 'exec')
    OUT.mkdir(exist_ok=True)
    (OUT / 'alpha_extension.py').write_text(code, encoding='utf-8')
    intro = '''# 原流程完成後：補齊三模型 Alpha 結果

將下方兩個程式儲存格複製到原 Notebook 最後，在**同一個執行階段**執行。
先完成原流程的三模型訓練，再執行本擴充；不可只開啟此檔就執行。
若缺少 final_df，會從 predictions_df 與 lstmq_result 合併；若前者也不存在，則從 hw_results 與既有 LightGBM 模型推論結果建立，不重訓原 alpha=0.2。

沿用本次上傳版本：LSTM 512 hidden units、2 layers、Adam 0.003、20 epochs、batch 1024。
LightGBM 沿用執行階段的 LGBM_BASE / CONV_SETTINGS（原檔樹數 261/617/103、停用 early stopping）。
不更改原始 alpha=0.2 結果；新結果寫到獨立目錄。
HW 換算常態區間；LightGBM 重訓上下分位數、共用原中位數；LSTM 每個 alpha 重訓。
這是原流程的 rolling one-step 測試集預測，不是額外往未來新增日期的多步預測。

Alpha 0.1/0.2/0.3/0.4/0.5 對應名目覆蓋率 90%/80%/70%/60%/50%。
評估輸出含整體及 XYZ 的實際覆蓋率、平均寬度、MIS、有效樣本數與缺失筆數。
各模型原始分位數另存；UI 匯出沿用原檔以中位數修正上下界交叉的做法。
'''
    cells = [
        {'cell_type': 'markdown', 'metadata': {}, 'source': intro.splitlines(True)},
        {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': code.splitlines(True)},
        {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': [
            "# 建議先掛載 Drive，再指定未使用過的輸出目錄，以免 Colab 中斷後遺失檔案。\n",
            "ALPHA_OUTPUT = '/content/alpha_results_v1'\n",
            "alpha_result_paths = export_alpha_levels(globals(), ALPHA_OUTPUT, alphas=(0.1, 0.3, 0.4, 0.5))\n",
        ]},
    ]
    payload = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}}, 'nbformat': 4, 'nbformat_minor': 5}
    (OUT / '原流程後執行_五種Alpha擴充.ipynb').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True, help='Original workflow notebook')
    build(parser.parse_args().source)
