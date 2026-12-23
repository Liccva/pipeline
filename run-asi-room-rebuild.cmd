@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "OPENBLAS_NUM_THREADS=1"
set "PYTHONUTF8=1"
set "OPENCV_IO_ENABLE_OPENEXR=1"
if not exist ".venv\Scripts\python.exe" (
    echo The project Python environment is missing.
    exit /b 1
)
".venv\Scripts\python.exe" -u asi_room_rebuild.py %*
exit /b %errorlevel%
