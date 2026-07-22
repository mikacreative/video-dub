@echo off
REM video-dub one-click install script
REM Purpose: Install dependencies before first use (core + ASR + translation + GUI)
REM Run: install.bat

setlocal
cd /d "%~dp0"

echo ========================================
echo   video-dub install
echo ========================================
echo.

powershell -NoProfile -ExecutionPolicy ByPass -File "%~dp0install.ps1"
if errorlevel 1 (
    echo.
    echo ****************************************
    echo   Installation failed!
    echo   Please check the error messages above.
    echo ****************************************
    pause
    exit /b 1
)

echo.
echo ========================================
echo   Installation completed!
echo ========================================
echo.
pause
