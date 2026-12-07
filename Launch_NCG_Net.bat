@echo off
setlocal
set "ROOT=%~dp0"
cd /d "%ROOT%"

if exist "NCG_Net_PC_Desktop.exe" (
    start "" "NCG_Net_PC_Desktop.exe"
    exit /b 0
)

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
    echo [NCG-Net] Python 3.10+ not found. Create a virtual environment and run: pip install -r requirements.txt
    pause
    exit /b 1
)

if exist "%ROOT%scripts\build_desktop_launcher.py" (
    echo Building NCG_Net_PC_Desktop.exe on first launch...
    "%PY_EXE%" "%ROOT%scripts\build_desktop_launcher.py" >nul 2>&1
    if exist "NCG_Net_PC_Desktop.exe" (
        start "" "NCG_Net_PC_Desktop.exe"
        exit /b 0
    )
)

echo Starting NCG-Net v1.1.0 local server at http://127.0.0.1:8770 ...
start "" "http://127.0.0.1:8770"
"%PY_EXE%" "%ROOT%scripts\run_ncgnet_server.py" --host 127.0.0.1 --port 8770
