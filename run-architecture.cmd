@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "OPENBLAS_NUM_THREADS=1"
".venv\Scripts\python.exe" -u architecture_repair.py %*
exit /b %errorlevel%
