@echo off
setlocal
cd /d %~dp0
if not exist .venv\Scripts\python.exe (
  echo Run setup_windows.bat first.
  exit /b 1
)
set HOST=127.0.0.1
.venv\Scripts\python.exe backend\server.py
