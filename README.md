# Walmart 決策分析工作台 V2.0

正式版不附帶示範資料。開啟後請匯入實際模型輸出；資料只保留在瀏覽器記憶體，重新整理後需重新匯入，不會上傳至伺服器。

## 開啟

公開網址：https://whps100061-hub.github.io/walmart-ui-demo/

也可直接開啟 dist/index.html，或執行 node server.cjs 後開啟 http://127.0.0.1:4173 。不需安裝套件。

## 預測與查詢

- 同時呈現整體、X、Y、Z 四組預測，依所選門市及部門彙總，可分別下載各組逐週 CSV。
- 可篩選單一門市、部門、XYZ 與 HW、LightGBM、LSTM 模型；部門選項隨門市更新。
- 查詢明細可翻頁，下載此查詢 CSV 包含該範圍全部預測列。
- 預設顯示前 8 週歷史與後 4 週預測，可調整預測起始週和期數。
- 未來 Weekly_Sales 可留空；預設從第一個實績不完整週開始顯示預測。全有實績時以最後幾週回測。MAE、Pinball、Coverage、MIS80 僅計算已有實績的列。
- P10/P90 跨序列加總為參考範圍，不等於經校準的整體需求分位數。

## 預測欄位

必填欄位：Store、Dept、Date、XYZ、Weekly_Sales、IsHoliday、P10_HW、P50_HW、P90_HW、P10_LGBM、P50_LGBM、P90_LGBM。

LSTM 欄位需成組提供：P10_LSTM、P50_LSTM、P90_LSTM。缺少模型時介面會停用該模型，並明確提示。

日期使用 YYYY-MM-DD；XYZ 使用 X、Y 或 Z；Store + Dept + Date 不得重複；同一門市部門的 XYZ 必須一致。預測數值須有限且 P10 ≤ P50 ≤ P90。未來實績留空，請勿填零代替未知實績。

本介面呈現匯入的模型預測，不執行 Python 訓練。預測由外部 Notebook 或模型流程產生。各模型的資料可用時間與回測條件需一致，才能公平比較。

## 匯入與匯出

1. 點「匯入資料」，選擇不超過 80 MB 的 XLSX、XLS、CSV、TSV 或 JSON。文字表格第一列須為唯一欄名；JSON 使用平面物件陣列。
2. Excel 可選工作表；文字可選 UTF-8、Big5 或 UTF-16。預覽後確認匯入。
3. 符合預測欄位的資料進入預測總覽；一般表格可進入自訂分析，選擇分組、指標及比較基準。
4. 可匯出 CSV、TSV 或 JSON；預測總覽另提供群組週彙總及門市部門查詢 CSV。

## 維護與驗證

執行 node check.cjs，驗證匯入、三模型、時間窗、XYZ 加總及獨立查詢匯出。tests/fixture.js 僅供測試使用，不包含於網站 dist 發布內容。

原始碼儲存於私人 walmart-ui repository；公開 walmart-ui-demo repository 的根目錄對應 dist 發布內容。
