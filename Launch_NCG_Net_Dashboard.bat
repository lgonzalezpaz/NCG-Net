@echo off
setlocal
set "ROOT=%~dp0"
set "PY_EXE="

if exist "%ROOT%.venv\Scripts\python.exe" (
    set "PY_EXE=%ROOT%.venv\Scripts\python.exe"
) else if exist "%ROOT%..\ncg-net-v1.0.0\.venv\Scripts\python.exe" (
    set "PY_EXE=%ROOT%..\ncg-net-v1.0.0\.venv\Scripts\python.exe"
) else (
    for /f "delims=" %%I in ('where python 2^>nul') do (
        set "PY_EXE=%%I"
        goto :found_py
    )
)

:found_py
if "%PY_EXE%"=="" (
    echo [NCG-Net] Python 3.10+ not found on PATH and no .venv detected.
    echo Install Python and run: pip install -r "%ROOT%requirements.txt"
    pause
    exit /b 1
)

echo Starting NCG-Net Interactive Web Dashboard (http://localhost:8501)...
"%PY_EXE%" -m streamlit run "%ROOT%streamlit_app.py" --server.headless false
if errorlevel 1 (
    echo.
    echo [NCG-Net] Web Dashboard exited with an error. If packages are missing, run:
    echo   "%PY_EXE%" -m pip install -r "%ROOT%requirements.txt"
    pause
)
