@echo off
setlocal
cd /d "%~dp0"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
set "OLLAMA_NO_CLOUD=1"

where python >nul 2>nul || (
  echo Python is not available on PATH.
  exit /b 1
)

python check_local.py || exit /b 1
echo Starting STEELY AI at http://127.0.0.1:8000
python main.py
