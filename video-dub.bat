@echo off
chcp 65001 >nul
REM video-dub GUI 启动器
REM 双击此文件启动 GUI 窗口

setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\pythonw.exe" (
    echo [ERROR] .venv 不存在。请先双击 install.bat 安装依赖。
    pause
    exit /b 1
)

start "" ".venv\Scripts\pythonw.exe" -m video_dub.gui %*
