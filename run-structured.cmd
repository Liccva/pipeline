@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "OPENCV_IO_ENABLE_OPENEXR=1"

if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 exit /b 1
)

".venv\Scripts\python.exe" -m pip install --quiet --disable-pip-version-check -r requirements.txt -r requirements-structured.txt
if errorlevel 1 exit /b 1

".venv\Scripts\python.exe" -u structured_pipeline.py %*
exit /b %errorlevel%
