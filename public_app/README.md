# 統一決策面板公開入口

公開網址：https://walmart-ui-h9iyjw99w8sehsgzul8cqe.streamlit.app/

部署設定：Repository `whps100061-hub/walmart-ui`、Branch `main`、Main file path `public_app/streamlit_app.py`，Python 3.12。

本入口透過 `runpy` 執行根目錄的 `streamlit_app.py`。面板可切換「專題已訓練結果」與「自行匯入／訓練」；兩個既有網址顯示同一套 Python UI。正式 alpha 固定 0.1、0.2、0.3、0.4，結果位於 `data/manifest.json`，不補造曲線。

入口所在目錄的 `requirements.txt` 引用根目錄完整依賴，以保留多檔匯入、三模型訓練與參數調整。公開雲端執行訓練仍受平台 CPU、記憶體與執行時間限制。

只發布既有真實水準，不將快速試跑的參數混入正式結果。未來可用 `scripts/export_public.py` 匯出相同資料與其他模型參數的新增水準，再更新此目錄。
