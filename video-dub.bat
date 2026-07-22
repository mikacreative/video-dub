@echo off
REM video-dub GUI launcher
REM Double-click to start GUI

setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\pythonw.exe" (
    echo.
    echo [ERROR] .venv not found. Please run install.bat first.
    pause
    exit /b 1
)

echo ========================================
echo   video-dub GUI starting...
echo ========================================
echo.

.venv\Scripts\python.exe -c "import video_dub.gui; print('OK')" >nul 2>&1
if errorlevel 1 (
    echo.
    echo [ERROR] Environment check failed. Please run install.bat.
    echo.
    echo Details:
    .venv\Scripts\python.exe -c "import video_dub.gui"
    echo.
    pause
    exit /b 1
)

echo Environment OK, starting GUI...
echo.
start "" ".venv\Scripts\pythonw.exe" -m video_dub.gui %*

if errorlevel 1 (
    echo.
    echo [ERROR] GUI startup failed
    pause
)

echo.
echo Started successfully!
pause
