# Colab 壓縮檔展示來源

## 本次展示採用的內容

兩個使用者提供的 ZIP 中，`代表序列.csv`、`三模型共同樣本評估.csv`、`三模型共同樣本預測.csv`、`xyz_segmentation.csv`、`feature_importance.csv` 的 SHA-256 逐檔相同。`UI_results_20261229_155557-20261229T075626Z-1-001.zip` 另外提供三張原始圖表，於「三模型對比 → Colab 原始輸出」呈現。

alpha=0.2 的主頁及三模型對比皆讀取壓縮檔的逐筆預測 CSV，含 153,803 筆共同測試樣本、52 週日期、整體及 XYZ 分群、STL＋HW／LightGBM／LSTM 的 P10、P50、P90。MIS 依原始上下界與實績逐筆重算；依門市、部門查詢時同步重算。原始評估表與圖表另列，不把整體評估數字錯用於篩選後範圍。`LSTM_actual` 有 168 筆與 `Weekly_Sales` 相差超過 1 美分，最大差額 2 美分；三模型共同比較統一使用 `Weekly_Sales`。

## 缺漏與補用

| 壓縮檔缺漏或差異 | 展示處理 |
| --- | --- |
| 只提供 alpha=0.2（P10–P90）；沒有 0.1、0.3、0.4 | 這三個水準讀取本機既有訓練結果，畫面標示來源。兩批預測輸出不同，不作為同批跨 alpha 模型比較。 |
| 沒有訓練期 91 週歷史實績 | 從本機 `history.parquet` 補入；已逐筆驗證 153,803 筆重疊測試實績、XYZ、節慶標籤一致。 |
| 評估 CSV 無 MIS | 由預測 CSV 的三模型上下界與 `Weekly_Sales` 計算，不模擬或猜測。 |
| 無完整模型參數與訓練紀錄 | 稽核頁明示缺漏，不沿用本機模型參數。 |
| `xyz_segmentation.csv` 未涵蓋 321 個預測序列（7,633 筆測試列） | 沿用預測 CSV 的 XYZ 標籤，CV 保留缺值，不以其他資料推造。 |
| LightGBM 有 297 筆 P10 高於 P90 | 保留來源端點及交叉筆數；MIS 按原始區間計分，不悄悄修正。 |

本機 alpha=0.2 與壓縮檔有相同測試鍵、實績與 XYZ，但 LightGBM 預測輸出不同（P50 平均絕對差約 424 美元）；壓縮檔 LightGBM 整體覆蓋率 74.43%，本機結果為 83.48%。因此壓縮檔 alpha=0.2 與本機其他 alpha 只供各自展示，不能宣稱模型參數一致。

## 重新產生展示套件

在 `walmart-ui` 專案根目錄執行：

```powershell
python scripts/import_colab_archives.py "C:\Users\Whps1\Downloads\UI_results_20261229_155557-20261229T075626Z-1-001.zip" "C:\Users\Whps1\Downloads\Colab_UI_results.zip"
python tests/archive_results_test.py
python tests/public_app_test.py
```

腳本驗證兩個 ZIP 共同 CSV 相同、逐筆測試實績與本機歷史資料一致，並輸出處理後的 Parquet、來源摘要和三張圖到 `public_app/data/archive_20261229`。原始 ZIP 不放進 GitHub。
