# Streamlit GPU 執行方式

Streamlit 的運算發生在啟動 Python 的主機，不是在訪客瀏覽器。本專案 GPU 加速的是 PyTorch LSTM；HW、XGBoost 特徵篩選與 LightGBM 仍採 CPU。網站換到另一台主機，需重新確認該主機的 GPU、驅動及 CUDA 版 PyTorch。

## 本機啟動

本機使用獨立 `.venv-gpu`，保留 `.venv` 的 CPU 套件。安裝完成後執行：

```powershell
cd C:\專題UI設計\walmart-ui
.\.venv-gpu\Scripts\python.exe run_ui.py --gpu --port 8502
```

開啟 http://127.0.0.1:8502 。側欄應顯示 NVIDIA 裝置名稱與 CUDA 版 PyTorch。LSTM 運算裝置可選 auto、cuda、cpu；選 cuda 但環境不支援時，會在訓練開始前報錯，避免等到最後才發現未使用 GPU。

RTX 3050 4 GB 建議先使用「GPU 每次運算樣本數」64，若記憶體不足降至 32／16。模型原 Batch size=1024 保留，透過小批次加權累積梯度後才更新一次權重；512 隱藏單元、2 層、20 epochs 不因 GPU 設定而縮小。CPU/GPU 浮點計算仍可能產生差異，不能保證結果逐位元相同。
這不會自動把先前 CPU 訓練移到 GPU；新環境啟動後須重新匯入原始資料再訓練，或直接匯入既有結果展示。

## 另一台 NVIDIA 電腦安裝

先確認 `nvidia-smi` 可正常執行。依 [PyTorch 官方安裝選擇器](https://pytorch.org/get-started/locally/) 選擇適合當地驅動及 Python 的 CUDA 套件。以下是本次主機使用的 CUDA 12.8 版本範例，不應忽略其他電腦的相容性：

```powershell
py -3.11 -m venv .venv-gpu
.\.venv-gpu\Scripts\python.exe -m pip install 'torch==2.11.0+cu128' --index-url https://download.pytorch.org/whl/cu128
.\.venv-gpu\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-gpu\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
.\.venv-gpu\Scripts\python.exe tests/gpu_runtime_test.py
```

第二個測試需要真實 GPU，使用隔離小資料及正式 512×2 架構訓練 1 輪，驗證 CUDA、實際顯存配置與輸出；不是正式全量效能測試。沒有 CUDA 的環境會跳過這項測試。

## 網站展示

- 訪客在另一台電腦開啟同一網站：訓練仍由網站主機執行，訪客不必安裝 CUDA。
- 在另一台電腦啟動專案：須於該電腦重新建立 GPU 環境；auto 無 GPU 時改用 CPU。
- 公開部署：需要有 GPU 的運算主機。現有 Dockerfile 明確安裝 CPU 版 Torch，不能直接當成 GPU 映像。
- 現場展示：先訓練各 alpha，UI 只讀取已保存結果，即使展示主機沒有 GPU，也不必重新等待模型訓練。

GPU 加速程度取決於硬體、批次、資料量與主機負載；目前不承諾全量訓練秒數或倍數。
