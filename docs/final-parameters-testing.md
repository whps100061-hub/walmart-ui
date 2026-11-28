# 最終 Notebook 參數與完整運行測試

參數來源：使用者提供的「專題之參數最佳後全流程_ipynb」的副本.ipynb」，2026-11-28 比對。
SHA256：`278DF19A5FC169643CEF056399A069BD1F7AEADD09A82A6189ECFD06BE205083`。
儲存格索引以 0 起算：HW 22、LightGBM 24、LSTM 輸入 26、LSTM 訓練 27。
只將該檔的最終設定設為預設，沒有重新執行搜尋證明這些設定對所有資料皆為最佳。

## 最終預設

| 模型 | 設定 |
| --- | --- |
| STL + HW | period=52、seasonal=7（Notebook 未指定，沿用 STL 預設）、trend=79、robust=True；去季節化後 trend=None；optimized=True；區間標準差乘 2 |
| HW 備援 | ≥54 週用 STL；26～53 週使用 additive trend；不足 26 週取最近最多 12 週均值；備援區間也乘 2 |
| LightGBM | 不做網格搜尋；P10=261、P50=617、P90=103 棵樹；num_leaves=127、max_depth=6、min_child_samples=127、learning_rate=0.05 |
| LightGBM 其他 | subsample=0.8、colsample_bytree=0.8、reg_alpha=reg_lambda=0.1、seed=42；stopping_rounds=0（停用）、min_delta=0.5（停用時不生效） |
| LSTM-Q | lookback=26、hidden_size=512、num_layers=2、head=512→32→3；Adam lr=0.003；epochs=20、batch_size=1024、seed=42；梯度裁切=1；無驗證集與 early stopping |
| 共通 | 切分日 2011-11-01；分位數 0.1／0.5／0.9 |

LightGBM 為控制本機資源仍採 n_jobs=4（Notebook 為 -1）。最大深度 6 與葉數 127 均保留來源設定，即使深度會限制實際可達葉數。`best_iteration=0` 在停用 early stopping 時不代表已收斂，請查 `trained_iterations`。樹數是上限；若樣本不足或無合法分裂，即使停用 early stopping，實際樹數仍可能較少。
UI 可調上述新增參數；修改後須按「套用參數」再重新訓練。舊 session 的設定不會被強制覆寫，驗證新預設請開新瀏覽器工作階段。

## 1. 安裝環境

Windows PowerShell，在專案根目錄操作。新電腦先安裝 Python 3.11；若已有本專案 .venv，略過建立虛擬環境。

```powershell
cd C:\專題UI設計\walmart-ui
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

所有指令都使用 .venv 的 Python，不需要啟用 Activate.ps1。不要將訓練資料提交至 GitHub。

## 2. 自動回歸測試（不需要正式資料）

```powershell
.\.venv\Scripts\python.exe -m compileall -q forecasting streamlit_app.py
.\.venv\Scripts\python.exe tests/streamlit_test.py
.\.venv\Scripts\python.exe tests/final_parameters_test.py
```

預期兩個測試指令分別回報 4 tests／2 tests，最後為 OK。
第一組實際訓練小模型並驗證參數傳遞、匯入、12 圖、篩選及 Streamlit 表單。
第二組比對 HW 與最終公式，並以隔離的小型測試資料執行完整最終預設：LightGBM 三組樹數、512 單元雙層 LSTM 共 20 epochs，檢查實際權重形狀與輸出。
測試資料不會自動載入正式 UI，也不能取代正式全量資料的準確率驗證。
輸出分別在 `.runs/streamlit-test`、`.runs/final-parameters-test`；訓練細節在各自 `run.log`。

## 3. 準備正式資料

必需檔案及欄位：

- train.csv：Store、Dept、Date、Weekly_Sales、IsHoliday。
- stores.csv：Store、Type、Size。
- features.csv：Store、Date、Temperature、Fuel_Price、MarkDown1～5、CPI、Unemployment。
- test.csv 可選：Store、Dept、Date、IsHoliday；只保留待預測資料，尚未支援未知未來遞迴預測。

同一檔案鍵不可重複；日期須落在一致每週格點；預設切分日前需超過 26 週，之後需有實績供回測。不要把沒有 Weekly_Sales 的 test.csv 當作 train.csv。

## 4. 從命令列跑完整正式資料

將三個輸入路徑改成實際檔案位置。這個入口和 Streamlit 呼叫相同 service，採用上述最終預設，不載入測試資料。

```powershell
.\.venv\Scripts\python.exe -m forecasting.cli `
  --train "C:\資料\train.csv" `
  --stores "C:\資料\stores.csv" `
  --features "C:\資料\features.csv" `
  --output ".runs\final-full"
```

若要保留 test.csv，可另加 `--test "C:\資料\test.csv"`。改變切分日可加 `--cutoff 2011-11-01`。
執行中依序顯示前處理、特徵分析、XYZ、HW、LightGBM、LSTM，LSTM 最後為 Epoch 20。完成後：

- `.runs/final-full/result.json`：完整 UI 結果、歷史、分類、重要性及參數稽核。
- `.runs/final-full/predictions.csv`：三模型共同鍵預測。
- `.runs/final-full/lstm/`：權重、前處理參數、config.json、training_history.csv、metrics.csv、test_predictions.csv。

本版沒有輸出可直接重用的 HW／LightGBM 模型權重，result.json 是結果套件。全量資料的 512×2 LSTM 比舊版更耗資源，CPU 可執行但可能耗時；更改較小參數適合排錯，不能稱為最終參數重現。

## 5. 啟動與驗收 UI

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py --server.address=127.0.0.1 --server.port=8501
```

保留 PowerShell 視窗，開啟 http://127.0.0.1:8501 。若此埠被舊服務占用，先在舊服務視窗 Ctrl+C，或將埠改成 8502 並開對應網址。

1. 展開側欄，確認三模型參數與上表一致。新程式不會把已匯入的舊結果重算。
2. 快速驗收：在「匯入預測結果」選取步驟 4 的 result.json 並載入，確認 12 圖；勿將此檔放入「多檔原始資料」。
3. UI 全流程驗收：在「多檔原始資料」同時選 train/stores/features，按「確認這批資料」，確認識別成功；按「套用參數」，再「開始三模型訓練」，保持頁面開啟直至完成。
4. 「特徵與模型稽核」確認來源 SHA256、LightGBM 三組 n_estimators、實際輪數與 early_stopping_enabled=false；LSTM hidden_size=512、num_layers=2、head_size=32、learning_rate=0.003、epochs=20。
5. 總覽確認三欄模型及整體/X/Y/Z 四列、P10–P90 陰影、P50、實績與節慶節點；選門市和部門後只保留該範圍。單一部門不屬於的 XYZ 列應顯示無資料。
6. 匯出篩選 CSV 與完整 JSON；在新的工作階段匯入 JSON，確認資料可重現。圖表篩選不會觸發重訓。
7. 改動參數並套用，確認舊圖保留且提示參數不同；重新訓練後核對稽核紀錄已更新。

## 重現範圍

本次更新三模型最終參數與 LSTM 架構；未更改既有 UI 的分位數交叉排序、資料驗證、特徵篩選及全期間 XYZ 規則。Notebook 比較圖保持原分位數，本 UI 仍會排序交叉值並記錄修正筆數，所以不能宣稱匯出結果逐位元一致。
HW 是固定起點多步，LightGBM/LSTM 是逐週已知歷史；資訊條件不同。整體/分類帶狀圖加總逐序列分位數作參考，並非校準過的整體 80% 區間。
原始全量 Walmart 資料未包含在本專案；自動測試通過不代表已在使用者正式資料重跑或重現 Notebook 的評估數值。
