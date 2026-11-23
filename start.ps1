$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (!(Test-Path '.venv\Scripts\python.exe')) {
    py -3.11 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw '請先安裝 Python 3.11。' }
}
& .\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
if ($LASTEXITCODE -ne 0) { throw '套件安裝失敗。' }
Write-Host '請在瀏覽器開啟 http://127.0.0.1:4175，保留此視窗運作。'
& .\.venv\Scripts\python.exe backend/server.py
