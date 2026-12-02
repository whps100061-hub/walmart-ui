# 公開唯讀展示版

公開網址：https://walmart-ui-h9iyjw99w8sehsgzul8cqe.streamlit.app/

部署設定：Repository `whps100061-hub/walmart-ui`、Branch `main`、Main file path `public_app/streamlit_app.py`，Python 3.12。

alpha 選項固定 0.1、0.2、0.3、0.4、0.5；已完成結果列於 `data/manifest.json`，未發布的水準會明確提示，不補造曲線。每個已發布水準含真實正式模型的共同樣本，來源校驗與參數亦保存在 manifest。沒有訓練按鈕、原始資料上傳、模型權重或 GPU 依賴。

入口所在目錄的 requirements.txt 為 Streamlit Cloud 使用的輕量依賴；僅需 Streamlit、pandas、numpy、Plotly、PyArrow。共用 `forecasting/charts.py`、`data_io.py`、`intervals.py`，不載入訓練模組。

只發布既有真實水準，不將快速試跑的參數混入正式結果。未來可用 `scripts/export_public.py` 匯出相同資料與其他模型參數的新增水準，再更新此目錄。
