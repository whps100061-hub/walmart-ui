$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (!(Test-Path '.venv-gpu\Scripts\python.exe')) {
    throw '尚未建立 .venv-gpu，請依 docs/gpu.md 安裝。'
}
& .\.venv-gpu\Scripts\python.exe -c "import torch; assert torch.cuda.is_available(), 'CUDA unavailable'; print(torch.__version__, torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) { throw 'GPU 檢查失敗，未啟動服務。' }
Write-Host 'GPU 版 Streamlit：http://127.0.0.1:8502（保留原 CPU 服務的 8501）'
& .\.venv-gpu\Scripts\python.exe -m streamlit run streamlit_app.py --server.address=127.0.0.1 --server.port=8502
