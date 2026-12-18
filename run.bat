@echo off
title Cyber Threat Detection System
cd /d "%~dp0"

echo ========================================================
echo       Starting Cyber Threat Detection System...
echo ========================================================
echo.

:: Detect Python executable
where python >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    set "PY_CMD=python"
) else (
    where py >nul 2>&1
    if %ERRORLEVEL% EQU 0 (
        set "PY_CMD=py"
    ) else (
        echo [ERROR] Python was not found in your system PATH.
        echo Please ensure Python is installed and added to PATH.
        echo.
        pause
        exit /b 1
    )
)

echo [INFO] Using Python: %PY_CMD%
echo [INFO] Launching browser at http://127.0.0.1:5000 ...
echo.

:: Wait 2 seconds in background to allow server initialization, then open default browser
start "" cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:5000"

echo [INFO] Starting Flask server on http://127.0.0.1:5000
echo [INFO] Keep this window open while using the application.
echo [INFO] Press Ctrl+C in this console to terminate the server.
echo ========================================================
echo.

%PY_CMD% app.py

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] Application terminated with an error.
    pause
)
