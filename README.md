# Walmart Streamlit 決策面板 V4.0

統一決策者介面：https://walmart-ui-h9iyjw99w8sehsgzul8cqe.streamlit.app/ 。既有完整介面網址 https://walmart-ui-mmix3yxxbpvdvgg5qrktpc.streamlit.app/ 也執行同一份主程式，供舊連結繼續使用。

唯一維護與部署 repository 為 `whps100061-hub/walmart-ui`。兩個既有 Streamlit 入口現在共用根目錄 `streamlit_app.py`；公開入口檔 `public_app/streamlit_app.py` 僅轉入同一主程式。主畫面「資料來源」可切換正式已訓練結果與「自行匯入／訓練」；匯入控件、模型參數與訓練按鈕只在後者出現，保留多檔匯入、切分日、三模型訓練及匯出。主畫面 alpha 固定 0.1、0.2、0.3、0.4，尚未備妥的自行訓練水準不顯示其他水準的曲線。

GPU 執行：獨立 `.venv-gpu` 執行 `python run_ui.py --gpu --port 8502`（8502 埠）；側欄可選 LSTM auto／CUDA／CPU。4 GB 顯存支援小批次梯度累積，保留原 Batch size 的更新次數。安裝、驗證與換電腦展示方式見 [GPU 說明](docs/gpu.md)。

主畫面 alpha 滑桿可即時切換已備妥的區間圖及覆蓋率，無須按套用或重訓。正式資料於 2011-11-01 切分：訓練期 91 週、測試期 52 週；兩種介面都可顯示完整 91 週訓練實績與 52 週測試結果，並標出測試起點。自行匯入模式可透過「準備即時演示所需的水準」一次訓練多個 alpha，或依序匯入各水準完整 JSON。未備妥水準明確留白；不以縮放舊區間冒充新模型。結果上傳上限調整為 200 MB，以容納完整歷史與稽核 JSON；原始資料仍限制整批 80 MB。

2026-11-30：訓練頁新增 HW 時序數、LightGBM 迭代、LSTM 輪數／批次／訓練剩餘時間估計與後續推論進度。完整 512×2、20 輪 LSTM 在 CPU 上可能需數小時；可明確選擇「套用快速試跑參數」（LSTM 32×1、3 輪及 LightGBM 各 100 棵），這不是最終專題設定。使用「恢復最終模型參數」恢復正式模型，切分日與 alpha 保留。

每次執行的 `.runs/streamlit-*` 目錄包含 `progress.json`（最新進度）、`progress.jsonl`（歷程），LSTM 每輪寫入 `lstm/training_history.csv`。HW 與 LightGBM 完成後會先寫入 `partial_predictions.csv`，即使後續 LSTM 失敗，也可透過結果匯入檢視已完成模型；未完成的 LSTM 格保留空白。此檔不是可續訓的 checkpoint。進度改善不會加速正式模型運算，時間估計只包含 LSTM 訓練，不含後續訓練集／測試集推論。正在執行的舊版工作請等待完成再更新及重啟，避免丟失記憶體內的模型。

2026-11-29：原始資料確認後即可指定門市／部門；新增可調 alpha、動態預測區間與共同樣本覆蓋率比較。操作及計算定義見 [alpha 與覆蓋率](docs/alpha-coverage.md)。

2026-11-28：已套用使用者最終 Notebook 的三模型參數與雙層 512 單元 LSTM。參數對照、安裝、回歸測試、正式資料完整訓練及 UI 驗收請見 [完整測試步驟](docs/final-parameters-testing.md)。

專案主入口為 Python + Streamlit，面板名稱為「零售管理決策支援面板」。預設「LightGBM 決策主頁」顯示整體與 X／Y／Z 的 LightGBM 區間圖，以及真實回測計算的覆蓋率與 MIS；主頁績效卡僅呈現 MIS。頂端「三模型對比」是獨立頁面，保留 STL + HW、LightGBM、LSTM 的 4 × 3 帶狀圖與模型績效、選擇功能。兩頁共用資料來源、alpha、門市與部門篩選；同時指定門市和部門時，只顯示該序列所屬 XYZ 類別的圖。每圖保留 MIS、共同樣本數與實際值／預測值／區間圖例。

視覺樣式集中於 `forecasting/theme.py`，參考 [shadcn/ui](https://github.com/shadcn-ui/ui) 的卡片、邊界與控制項層次，以及 [React Bits](https://github.com/DavidHDev/react-bits) 的輕量動態呈現。為維持現有 Python／Streamlit 專案與部署方式，這一版以原生 CSS 實作相應視覺效果，沒有直接載入 React 元件或另設 Node 服務；動畫支援系統「減少動態效果」設定。

決策導覽增加 XYZ 需求分析、模型績效、模型選擇與庫存決策延伸。XYZ 占比按不同門市／部門序列計算，沿用正式分類；未附 CV 時不重新分群。MAE 與 MAPE 依目前篩選的真實回測實績與三模型 P50 計算，三模型共用有效逐筆樣本；MAPE 排除實績為零的列並顯示分母樣本數。模型選擇依使用者指定的 MAE、MAPE、名目覆蓋率差距或 MIS 排序，僅稱「較具優勢」，不宣稱庫存成本最適。現有預測單位為週銷售金額，庫存頁不輸出虛構補貨件數；需另有 SKU 銷量、價格、庫存與前置時間資料。

正式展示在 alpha=0.2 使用使用者提供的兩份 Colab 壓縮檔逐筆三模型結果；主頁、三模型對比與 MIS 都以該預測 CSV 為準。壓縮檔缺少的 alpha=0.1、0.3、0.4 才使用本機既有結果，畫面標示來源，不把兩批模型輸出視為同批跨 alpha 比較。訓練期 91 週歷史實績由本機資料補入，已核對壓縮檔 153,803 筆測試實績與 XYZ。詳見 [Colab 壓縮檔展示來源](docs/colab-archive-demo.md)。自行匯入模式尚未匯入結果時，圖表保留等待資料提示，不補造曲線。

## 啟動

在專案根目錄執行：

```powershell
python -m pip install -r requirements.txt
python run_ui.py
```

Windows 請使用已安裝依賴的 Python 環境執行 `python run_ui.py`。公開展示使用 `python run_ui.py --mode public`。本機預設網址 http://127.0.0.1:8501，服務須持續運作。

## 操作

1. 開啟統一介面即可查看四組正式結果；展示時調整主畫面 alpha、門市與部門。要使用自己的資料，在主畫面「資料來源」選擇「自行匯入／訓練」，再於側欄匯入預測 CSV 或包含 history/audit 的完整 result.json；CSV 不包含的歷史與參數不會被假設已知。
2. 若要訓練，在「多檔原始資料」同時選取 train、stores、features；test 可選填。支援 CSV、TSV、JSON、XLSX、XLS，30 檔／80 MB；Excel 可逐檔選工作表。
3. 設定切分日期及模型參數，按「套用參數」，再按「開始三模型訓練」。更改表單不會自動重新訓練。舊結果保留原參數，介面提示目前圖表尚未套用新設定。
4. 兩頁共用門市、部門和 alpha；自行匯入模式另可選顯示起始週及週數。預設頁先看 LightGBM，按頂端「三模型對比」再看 12 圖與績效。陰影是預測區間，彩線是 P50，深色線是實績，菱形是節慶，虛直線為測試起點。
5. 「資料與匯出」下載目前門市／部門與顯示週的 CSV，或完整結果 JSON。完整 JSON 可在下次開啟重新匯入。
6. 「特徵與模型稽核」查看特徵重要性、XYZ 門檻、實際生效參數、訓練輪數及分位交叉修正筆數。

## 模組結構

| 檔案 | 責任／後續修改位置 |
| --- | --- |
| streamlit_app.py | 主畫面、工作階段與操作流程 |
| forecasting/controls.py | 參數表單與套用操作 |
| forecasting/config.py | 型別化預設參數、範圍驗證 |
| forecasting/data_io.py | 多格式檔案讀取、預測結果驗證 |
| forecasting/preprocessing.py | 多檔合併、鍵／日期驗證、原始資料前處理 |
| forecasting/features.py | 原 Notebook 特徵工程與 XGBoost 特徵篩選 |
| forecasting/segmentation.py | CV、XYZ 百分位與低均值回退標籤 |
| forecasting/models/hw.py | STL + HW 與短時序回退 |
| forecasting/models/lightgbm.py | 原網格搜尋、手動參數、分位數訓練 |
| forecasting/models/lstm.py | 原 LSTM 準備與模型，視窗／隱藏層／epochs 可調 |
| forecasting/service.py | 模組協調、三模型共同樣本與結果套件 |
| forecasting/charts.py | LightGBM 單欄與三模型 4×3 帶狀圖、門市部門範圍與週彙總 |
| forecasting/archive_results.py | 核對兩份 Colab 壓縮檔、產生展示套件及保留來源資訊 |
| scripts/import_colab_archives.py | 重新匯入兩份壓縮檔，生成 alpha=0.2 的展示套件 |
| tests/streamlit_test.py | 真實模型參數串接、12 格、匯入及 Streamlit 操作測試 |

模型和圖表不依賴 Streamlit，UI 可獨立修改。新的訓練路徑直接呼叫 Python 函式，不再動態 exec Notebook 儲存格。

舊版 JavaScript 前端、Node 啟動器與 JavaScript 測試已從目前版本移除；歷史版本可從 Git 提交查閱。backend 的 Python 流程保留供歷史回歸測試，不作為網站入口。

## 可調參數與原流程關係

- 共通：訓練／回測切分日（預設原 2011-11-01），不再把日期固定在各模型程式內。
- STL + HW：季節週期、STL 奇數平滑視窗、阻尼趨勢、短時序移動均值視窗。
- LightGBM：網格搜尋開關、最大樹數、學習率、early stopping 輪數與改善幅度；關閉搜尋後，葉數、深度及最小葉樣本採表單值。開啟搜尋時，這三項由原網格覆寫，UI 明示此優先順序。
- LSTM：歷史視窗、隱藏單元、epochs、batch size、學習率。
- 原流程保留：退後一週的 rolling、早期 lag/rolling 與促銷缺值補零、全期間 CV 40/70 百分位 XYZ、LightGBM 固定 19 特徵、LSTM 的 XGBoost 篩選特徵與訓練期標準化。
- 網格搜尋仍有 24 組 × 3 分位數；原正式 LightGBM 訓練按列最後 20% 作驗證，未暗中改為時間切分。為控制同機資源，XGBoost/LightGBM 設為 4 threads。
- 跨模型按 Store/Dept/Date 共同鍵比較，分位交叉排序後呈現；完整結果保存實際參數。

## 資料契約與限制

銷售：Store、Dept、Date、Weekly_Sales、IsHoliday。門市：Store、Type、Size。外部特徵：Store、Date、Temperature、Fuel_Price、MarkDown1–5、CPI、Unemployment。日期落在一致週格點；切分前需超過 LSTM 視窗週數，切分後需有實績。

這仍是原專題的回測流程。test.csv（Store、Dept、Date、IsHoliday）可匯入與保留，但尚未實作未知未來的遞迴預測。任意新欄名／任意領域資料尚無自動欄位對應。

HW 為固定起點多步；LightGBM／LSTM 為逐週已知歷史。XYZ 依全期間資料，當週外生特徵沿用原資訊條件。多時序 P10/P90 加總為參考範圍，不是校準後的整體分位數。低均值時序回填 X 不代表已驗證需求穩定。

初版一次只允許一個程序內訓練工作，不是多使用者背景工作佇列；訓練時請保留頁面。資料與結果保留在 session 及 .runs，沒有永久資料庫或自動清理。正式多人部署需補上工作佇列、儲存與帳號管理。

## Streamlit Community Cloud

選擇 GitHub repository `whps100061-hub/walmart-ui`、branch `main`、入口 `public_app/streamlit_app.py`，平台會透過轉接檔執行根目錄 `streamlit_app.py`，並由 `public_app/requirements.txt` 安裝同一份完整依賴。既有根目錄入口仍可使用。不需要 GitHub Pages 或 Dockerfile。

若要限制運算，在平台 Secrets 設定 `TRAINING_TOKEN = "你自行設定的密碼"`；本機可用環境變數或 .streamlit/secrets.toml（已排除 Git）。密碼只限制訓練按鈕；結果由各使用者自行匯入，不提供共用結果目錄瀏覽。

完整介面已部署至上方網址；免費平台完整資料訓練的記憶體與耗時尚未驗證。Dockerfile 是自行架設的替代方案，啟動 Streamlit 8501，已更新但本機無 Docker 引擎可驗證映像。

## 驗證

```powershell
python tests/streamlit_test.py
```

測試實際訓練三模型（隔離的小型測試資料），驗證非預設參數、12 張帶狀圖、篩選、結果匯入、空白啟動及參數變更後舊結果不被冒用。測試資料不載入正式 UI。GitHub Actions 已改為 Python/Streamlit 測試流程。


## Python 維護與發布

每圖 MIS 以三模型共同有效樣本逐筆計算，依門市、部門、日期與 alpha 更新。四組結果存於 public_app/data，公開展示切換不訓練。

```bash
python scripts/publish_prepared_levels.py --dry-run
python scripts/publish_prepared_levels.py --push
```

發布工具只接受此專案的 main 分支；沒有跨 repository 複製流程。提交 UI 修改前請執行 Python 測試，推送到此專案。
