@echo off
setlocal EnableDelayedExpansion

:: Pixel Art Studio - Launcher
:: Works from any installation folder

:: Get the directory where this script lives
set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"

:: Check venv exists
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found.
    echo Please run install.bat first.
    pause
    exit /b 1
)

:: Set PYTHONPATH so the src package is found
set "PYTHONPATH=%SCRIPT_DIR%src"

:: Launch
".venv\Scripts\python.exe" -m pixel_studio.main

:: If it crashed, keep window open
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Pixel Art Studio exited with error code %ERRORLEVEL%
    pause
)
