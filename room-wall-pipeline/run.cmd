@echo off
setlocal
set "WALL_PYTHON=%~dp0.venv\Scripts\python.exe"
if not exist "%WALL_PYTHON%" set "WALL_PYTHON=%~dp0..\.venv\Scripts\python.exe"
if not exist "%WALL_PYTHON%" set "WALL_PYTHON=python"
set "OPENBLAS_NUM_THREADS=1"
set "PYTHONUTF8=1"
set "OPENCV_IO_ENABLE_OPENEXR=1"
"%WALL_PYTHON%" -u "%~dp0rebuild_walls.py" %*
exit /b %errorlevel%
