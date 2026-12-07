@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONPATH=%CD%\src
echo Starting econlab workbench at http://127.0.0.1:8765/
echo Press Ctrl+C to stop.
"%~dp0.venv\Scripts\python.exe" "%~dp0scripts\serve.py" --port 8765
if errorlevel 1 (
  echo.
  echo [ERROR] Failed to start. Check that .venv exists and dependencies are installed.
  echo   .venv\Scripts\python.exe -m pip install -r requirements.lock.txt
  pause
)
