# Walmart 需求預測介面初版

依據 `walmart_forecast曾暐翔用 (1).zip` 內 Notebook 製作。原始壓縮檔未更動。

## 開啟

直接以瀏覽器開啟 `dist/index.html`，或在此資料夾執行 `node server.cjs` 並開啟 http://127.0.0.1:4173 。不需安裝套件。

## 功能

- 繁體中文響應式儀表板；分店、部門、XYZ 與模型篩選。
- 以測試期週序回看：預設前 8 週實績與後 4 週預測，可調整起始週及期數；同步比較週均銷售、變化率與預測最高週。
- XYZ 時序分布、模型比較（MAE、Pinball P50、Coverage、MIS80）、CSV 下載。
- 匯入 Notebook 的 predictions.csv。基本 HW/LGBM 欄位必填，完整 LSTM 分位數欄位為選填。
- 匯入驗證欄位、有限數值、日期、分位數順序、重複鍵與分群一致性。

內建 3 店 × 3 部門 × 24 週示範資料，非真實模型結果。資料只存在頁面記憶體，重新整理後重設。CSV 不上傳至伺服器。

## 與 Notebook 的關係

這是獨立 HTML/CSS/JavaScript 互動原型，不是 Streamlit，也不執行 Python 訓練。Notebook 提及的 Streamlit 與 inventory.py 補貨邏輯尚未整合。多時序圖表中的分位數加總不等於合計需求的分位數；覆蓋率與 MIS 按逐筆觀測計算。原始 Notebook 的 HW 與 LightGBM/LSTM 資訊條件不同，模型比較需考慮此差異。

總覽表列出所選預測週的合計金額，並可展開原 Notebook 的 XYZ 代表時序預測圖；下載保留完整篩選結果。

