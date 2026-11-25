---
title: Walmart Decision Workspace
emoji: 📊
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
---

# Walmart 決策工作台 V3.0

完整操作：多檔原始資料匯入 → 原專題預處理 → 特徵工程／XGBoost 分析 → XYZ → STL+HW → LightGBM-Q → LSTM-Q → 帶狀圖與單店部門查詢。

不內建展示資料，不以 JavaScript 模擬預測。正式運算執行 Python 原模型。測試資料只在 tests，運算輸入及輸出只存 .runs，不提交 Git。

## 開啟與操作

本機以 PowerShell 執行 `./start.ps1`（新環境需 Python 3.11），然後開啟 http://127.0.0.1:4175 。保留服務運作。已安裝環境可直接執行 `.venv/Scripts/python.exe backend/server.py`。

1. 選「匯入資料」，一次選取銷售、門市、外部特徵檔案。支援 CSV、TSV、JSON、XLSX、XLS，多檔最多 30 份／80 MB。
2. 同類分批檔案可合併；跨檔重複鍵會阻擋。Excel 可逐檔選工作表；確認後才載入這批。
3. 三類資料齊備且服務連線後，按「執行原專題流程」。按下後資料才傳至服務。
4. 顯示階段進度；完成後顯示三模型 P10–P90 帶狀圖、實績、P50、節慶節點及預測起點。
5. 選門市／部門，顯示該時序 XYZ、CV 門檻與位置節點。跨門市同部門可包含多種 XYZ，介面不會強行合併成一類。
6. 下方整體／X／Y／Z 四圖依門市部門範圍呈現；單店部門查詢可獨立下載 CSV。明細預設收合，以圖為主。
7. 「研究流程」顯示實際特徵重要性及本次稽核資料。也保留匯入既有預測結果及一般表格的入口。

GitHub Pages 網址 https://whps100061-hub.github.io/walmart-ui-demo/ 只有靜態介面，不能執行 Python；需開啟本機或雲端完整服務網址才能訓練。未連線時執行按鈕停用，不會顯示虛構成功。

## 原始資料欄位

- 銷售：Store, Dept, Date, Weekly_Sales, IsHoliday。
- 門市：Store, Type, Size。
- 外部特徵：Store, Date, Temperature, Fuel_Price, MarkDown1, MarkDown2, MarkDown3, MarkDown4, MarkDown5, CPI, Unemployment。

日期 YYYY-MM-DD，資料落在一致的每週格點；門市及部門為正整數；假日為 true/false 或 1/0。訓練需要實際銷售，不能以缺失目標執行此回測流程。外部特徵允許原程式所處理的空白；重複鍵、無限值、缺少門市屬性會阻擋。

## 對照原專題

來源：`walmart_forecast曾暐翔用 (1).zip` 中同名 Notebook。來源 ZIP SHA256：
`6DF8C34613B9D749D4596A1A36119A25C6C37AC2F246903DA56B15C8D2777872`

`backend/notebook_cells.json` 保留原始第 13、14、16、19、23、26、27、31、32 格程式。執行時僅將 Colab `/content/` 輸出位置改為任務目錄；移除繪圖／Colab 登入等非模型環節。資料合併依第 8 格；三模型按 Store/Dept/Date 共同鍵連接；分位交叉依第 46 格排序後呈現，稽核保留修正筆數。新增的欄位、鍵、日期驗證位於運算入口。

- 時間切分固定 2011-11-01。此版忠實復現原專題回測，未改成未知未來的遞迴預測。任意新期間資料不會自動改動這個切分。
- XYZ 沿用全期間 CV 的 40/70 百分位；平均銷售小於 100 的時序依原碼回填 X、CV=0，介面明示其回退性質。
- LightGBM 使用固定 19 個 FINAL_FEATURES，24 組網格 × 3 分位數；網格驗證按日期，正式訓練沿用按列最後 20% 的驗證切分，未宣稱已修正此原始設計。
- LSTM 使用 XGBoost SELECTED_FEATURES、26 週視窗、32 隱藏單元、20 epochs、無驗證集；與 LightGBM 特徵清單並不必然相同。
- HW 為固定起點多步；LightGBM/LSTM 為逐週已知歷史。當週外生特徵在真實部署是否可知需另行確認與重訓，不能將本回測數字當成未知未來預測成效。
- 多時序的 P10/P90 直接加總只是參考範圍，不等於校準的總需求分位數。

## 雲端部署：建議 Hugging Face Docker Spaces

已提供 Dockerfile 與本 README 的 Space metadata。介面和 API 在同一網址，避免跨站請求及本機網址外部無法連線。

1. 在 Hugging Face 建立 Docker Space；帳號需符合其目前運算型 Spaces 訂閱／計費條件，先確認帳單再開通。
2. 推送本 repository 的 Dockerfile、backend、dist 及 README.md。不要上傳 .runs、.venv、CSV 或測試資料。
3. 在 Space Settings 的 Secrets 設定 TRAINING_TOKEN。此為使用者自行設定的運算密碼，不要提交到程式碼或貼入聊天。
4. 預設 PORT=7860，HOST=0.0.0.0。啟動後進入 Space app 網址，介面會要求運算密碼。
5. 每次僅允許一個訓練任務；全資料的記憶體與耗時尚未量測。先以 CPU 環境測量，再依實際負載決定是否升級。

官方文件：https://huggingface.co/docs/hub/en/spaces-overview 、 https://huggingface.co/docs/hub/en/spaces-sdks-docker 。2026-11-23 查核：CPU Basic 無按時計算費，但運算型 Space 建立條件涉及訂閱；閒置可能休眠。價格／資格以帳號畫面為準。

資料保留：服務把每個任務的輸入、模型權重、結果及日誌存 .runs。頁面重整不自動恢復結果；服務重啟後記憶體任務索引消失，雲端暫存磁碟也可能重設。此版未實作多使用者帳號、永久資料庫或自動清理；管理者須管理儲存容量。公開網址的模型提交及結果 API 以 TRAINING_TOKEN 保護。

Docker 引擎在本工作站未安裝，映像建置尚未實測；Python 本機流程已測試。雲端尚未部署，不能將 GitHub Pages 當成已上線的模型服務。

## 驗證

- `node check.cjs`：既有匯入、三模型、篩選、匯出。
- `node tests/pipeline-check.cjs`：空白啟動、七張帶狀圖、門市部門匯出與多檔重複鍵。
- `.venv/Scripts/python.exe tests/pipeline_test.py`：實際執行原始模型儲存格，含 72 次網格搜尋及 LSTM 20 epochs；隔離測試資料，不代表真實 Walmart 預測成效。
- `.venv/Scripts/python.exe tests/service_test.py`：啟動本機服務後驗證 HTTP 上傳、非同步狀態及結果查詢。

`backend/requirements-lock-windows.txt` 記錄本機新安裝套件；基底環境另含 numpy 2.3.5。跨平台部署使用 requirements.txt。

### V3.0.1：test.csv 匯入

支援選填的 test.csv：Store、Dept、Date、IsHoliday，不要求 Weekly_Sales。可和 train、stores、features 一起匯入；依完整門市／部門／日期鍵驗證，不會將不同部門的同週資料誤判重複。原程式仍以 train 內回測，test 列另存為結果的 pending_targets，不填零、不納入特徵訓練、分群或指標。此修正不宣稱已產出 test 未來預測。
