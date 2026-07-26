@echo off
setlocal EnableDelayedExpansion

:: Pixel Art Studio - Installer
:: Works from any installation folder

:: Get the directory where this script lives
set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"

echo ============================================
echo   Pixel Art Studio - Installation
echo ============================================
echo.
echo  Project root: %SCRIPT_DIR%
echo.

:: Check Python
where python >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python not found in PATH.
    echo Please install Python 3.10+ from https://www.python.org
    pause
    exit /b 1
)

:: Check Python version
for /f "tokens=2 delims= " %%v in ('python --version 2^>^&1') do set "PY_VER=%%v"
echo  Found Python %PY_VER%

:: Create venv
if not exist ".venv" (
    echo.
    echo [1/3] Creating virtual environment...
    python -m venv .venv
    if %ERRORLEVEL% NEQ 0 (
        echo [ERROR] Failed to create virtual environment
        pause
        exit /b 1
    )
    echo       Done.
) else (
    echo.
    echo [1/3] Virtual environment already exists, skipping.
)

:: Activate venv
echo.
echo [2/3] Activating virtual environment...
call .venv\Scripts\activate.bat

:: Upgrade pip
echo.
echo [3/3] Installing dependencies...
python -m pip install --upgrade pip --quiet
pip install -r requirements.txt
pip install -e .

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Failed to install dependencies
    pause
    exit /b 1
)

echo.
echo ============================================
echo   Installation complete!
echo ============================================
echo.
echo  To run: double-click run.bat
echo.
pause
